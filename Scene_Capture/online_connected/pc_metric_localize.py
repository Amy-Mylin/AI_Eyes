"""用多张实拍参考图的米制深度共同定位。电脑只读已存录像，留出机位独立评分。"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def camera_difference(a,b):
    d=np.linalg.norm(a[:3,3]-b[:3,3])
    r=a[:3,:3].T@b[:3,:3]
    return float(d),math.degrees(math.acos(float(np.clip((np.trace(r)-1)/2,-1,1))))


def z_at(raw,xy):
    """在同一原深度邻域验证前后景，不使用模型预测的深度。"""
    u,v=xy[:,0],xy[:,1];h,w=raw.shape
    vals=np.stack([raw[np.clip(v+j,0,h-1),np.clip(u+i,0,w-1)] for j in (-1,0,1) for i in (-1,0,1)]).astype(np.float32)/1000.
    count=((vals>=.25)&(vals<=6)).sum(0);z=vals[4].copy()
    lo=np.min(np.where(vals>=.25,vals,np.inf),axis=0);hi=np.max(np.where(vals<=6,vals,0),axis=0)
    z[(count<4)|(z<.25)|(z>6)|(hi-lo>.05+.012*z)]=np.nan
    return z


class Gallery:
    def __init__(self,source,features,out):
        self.source=source;self.meta=json.loads((source/'views.json').read_text(encoding='utf8'))
        self.rows={r['frame']:r for r in self.meta['rows']};self.ids=list(self.rows)
        self.k=self.meta['native'];self.zcal=self.meta['registered']
        self.camera=np.float64([[self.k['fx'],0,self.k['ppx']],[0,self.k['fy'],self.k['ppy']],[0,0,1]])
        self.times={n:r['stamp_s'] for n,r in self.rows.items()}
        self.world={n:np.asarray(r['pose']).reshape(4,4) for n,r in self.rows.items() if r['pose'] is not None}
        self.device='cuda' if torch.cuda.is_available() else 'cpu';self.dtype=torch.float16 if self.device=='cuda' else torch.float32
        self.xy={};self.xyz={};self.desc={};self.thumb={};self.bow={};self.lookup={}
        for n in self.ids:
            with np.load(features/(str(n)+'.npz')) as f:
                self.xy[n]=f['xy'];grey=f['thumb'].astype(np.float32).ravel()
                self.thumb[n]=(grey-grey.mean())/max(1.,grey.std())
                self.desc[n]=F.normalize(torch.from_numpy(f['desc']).to(self.device,torch.float32),dim=1).to(self.dtype)
            xy=self.xy[n]
            pix=np.floor((xy+.5)*np.float32([self.zcal['width']/self.k['width'],self.zcal['height']/self.k['height']])).astype(int)
            z=z_at(self.depth(n),pix)
            self.xyz[n]=np.column_stack(((xy[:,0]-self.k['ppx'])*z/self.k['fx'],(xy[:,1]-self.k['ppy'])*z/self.k['fy'],z))
        self.build_index()
        self.db=sqlite3.connect(out/'image-correspondences.db')
        self.db.execute('create table if not exists matches (a integer,b integer,rows integer,data blob,primary key(a,b))')

    @lru_cache(maxsize=20)
    def depth(self,n):
        raw=cv2.imread(str(self.source/'depth'/self.rows[n]['depth']),cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype!=np.uint16:raise ValueError('缺少原始配准深度')
        return raw

    def build_index(self):
        # 词典只使用照片描述子。预先隐藏的机位坐标不会进入检索。
        samples=torch.cat([d[::max(1,len(d)//48)][:48] for d in self.desc.values() if len(d)])
        g=torch.Generator().manual_seed(15754)
        centers=samples[torch.randperm(len(samples),generator=g)[:384].to(self.device)].float()
        for _ in range(7):
            total=torch.zeros_like(centers);counts=torch.zeros(len(centers),device=self.device)
            for x in samples.split(4096):
                idx=(x@centers.to(self.dtype).T).argmax(1);total.index_add_(0,idx,x.float())
                counts.index_add_(0,idx,torch.ones_like(idx,dtype=torch.float))
            centers=F.normalize(torch.where(counts[:,None]>0,total,centers),dim=1)
        centers=centers.to(self.dtype);hist=[]
        for n in self.ids:
            idx=(self.desc[n]@centers.T).argmax(1)
            hist.append(torch.bincount(idx,minlength=len(centers)).float().cpu().numpy())
        hist=np.asarray(hist);weight=np.log((len(hist)+1)/(1+(hist>0).sum(0)))+1
        hist=np.sqrt(hist)*weight;hist/=np.maximum(np.linalg.norm(hist,axis=1,keepdims=True),1e-8)
        self.bow=dict(zip(self.ids,hist))

    def candidates(self,n,refs):
        a=sorted(refs,key=lambda r:-float(self.bow[n]@self.bow[r]))
        b=sorted(refs,key=lambda r:float(np.mean((self.thumb[n]-self.thumb[r])**2)))
        c=sorted(refs,key=lambda r:abs(self.times[r]-self.times[n]))
        result=[]
        for pool,limit in ((c,6),(a,28),(b,10)):
            added=0
            for r in pool:
                if r in result:continue
                result.append(r);added+=1
                if added>=limit:break
        return result

    def matches(self,n,r):
        old=self.db.execute('select rows,data from matches where a=? and b=?',(n,r)).fetchone()
        if old:return np.frombuffer(old[1],dtype=np.float32).reshape(old[0],3)
        a=self.desc[n];b=self.desc[r];pairs=np.empty((0,3),np.float32)
        if len(a)>=2 and len(b)>=2:
            sim=a@b.T
            val,idx=torch.topk(sim,2,dim=1);rv,ri=torch.topk(sim,2,dim=0)
            ii=torch.arange(len(a),device=self.device);jj=idx[:,0]
            valid=(ri[0,jj]==ii)&((1-val[:,0])<.83**2*(1-val[:,1]))&((1-rv[0,jj])<.88**2*(1-rv[1,jj]))
            pairs=torch.stack((ii[valid].float(),jj[valid].float(),val[valid,0].float()),dim=1).cpu().numpy()
        self.db.execute('insert into matches values(?,?,?,?)',(n,r,len(pairs),pairs.tobytes()))
        return pairs

    def cloud_overlap(self,a,b,a_to_b):
        k=self.zcal;depth=self.depth(a)[::8,::8].astype(float)/1000.
        y,x=np.nonzero((depth>.25)&(depth<6));d=depth[y,x];x=x*8;y=y*8
        if len(x)<100:return False
        xyz=np.column_stack(((x-k['ppx'])*d/k['fx'],(y-k['ppy'])*d/k['fy'],d))
        p=xyz@a_to_b[:3,:3].T+a_to_b[:3,3];z=p[:,2]
        u=np.rint(p[:,0]*k['fx']/np.maximum(z,.01)+k['ppx']).astype(int)
        v=np.rint(p[:,1]*k['fy']/np.maximum(z,.01)+k['ppy']).astype(int)
        inside=(z>.25)&(u>=0)&(v>=0)&(u<k['width'])&(v<k['height'])
        measured=self.depth(b)[v[inside],u[inside]].astype(float)/1000.
        ok=(measured>.25)&(measured<6)
        if ok.sum()<max(100,len(x)*.16):return False
        projected=z[inside][ok]
        return np.mean(abs(measured[ok]-projected)<.055+.027*projected)>=.65


def solve(objects,xy,K):
    if len(xy)<8:return None
    ok,r,t,ins=cv2.solvePnPRansac(objects,xy,K,None,iterationsCount=500,reprojectionError=3.8,
                                   confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ins is None or len(ins)<8:return None
    ids=ins.ravel()
    r,t=cv2.solvePnPRefineLM(objects[ids],xy[ids],K,None,r,t)
    pose=np.eye(4);pose[:3,:3]=cv2.Rodrigues(r)[0];pose[:3,3]=t.ravel()
    return np.linalg.inv(pose)


def unique_ids(qi,confidence,indexes):
    ranked=indexes[np.argsort(-confidence[indexes],kind='stable')]
    return ranked[np.unique(qi[ranked],return_index=True)[1]]


def localize(g,n,refs):
    qids=[];sources=[];objects=[];weights=[]
    for r in g.candidates(n,refs):
        pair=g.matches(n,r)
        if len(pair)<5:continue
        q,idx=pair[:,:2].astype(int).T
        xyz=g.xyz[r][idx];ok=np.isfinite(xyz[:,2])&np.isfinite(g.xyz[n][q,2])
        if ok.sum()<5:continue
        xyz=xyz[ok];world=g.world[r]
        qids.append(q[ok]);sources.append(np.full(ok.sum(),r,int));weights.append(pair[ok,2])
        objects.append(xyz@world[:3,:3].T+world[:3,3])
    if len(qids)<2:return None
    qi=np.concatenate(qids);source=np.concatenate(sources);W=np.concatenate(objects);weight=np.concatenate(weights)
    xy=g.xy[n][qi].astype(float);z=g.xyz[n][qi,2]
    train=qi%5!=0;K=g.camera
    choices=Counter(source[train]);candidates={}
    def estimate(indices):
        ids=unique_ids(qi,weight,indices)
        return solve(W[ids],xy[ids],K)
    general=estimate(np.flatnonzero(train))
    if general is not None:candidates[0]=general
    for r,_ in choices.most_common(12):
        pose=estimate(np.flatnonzero(train&(source==r)))
        if pose is not None:candidates[r]=pose
    if len(candidates)<2:return None
    def support(pose):
        pts=(W-pose[:3,3])@pose[:3,:3];d=pts[:,2]
        pixels=pts[:,:2]/np.maximum(d[:,None],.01)*np.array([K[0,0],K[1,1]])+K[:2,2]
        error=np.linalg.norm(pixels-xy,axis=1);de=abs(d-z)
        return (d>.25)&(error<=3.8)&(de<.055+.024*d),error,de
    scored=[]
    for pose in candidates.values():
        ok,_,_=support(pose);scored.append((len(np.unique(qi[ok&train])),pose))
    scored.sort(key=lambda v:-v[0]);count,best=scored[0]
    if count<22:return None
    for other_count,p in scored[1:]:
        if other_count<.78*count:break
        d,ang=camera_difference(p,best)
        if d>.2 or ang>8:return None
    ok,err,de=support(best)
    ids=unique_ids(qi,weight,np.flatnonzero(train&ok))
    refined=solve(W[ids],xy[ids],K)
    if refined is None:return None
    ok,err,de=support(refined);held=unique_ids(qi,weight,np.flatnonzero(~train&ok))
    distinct=unique_ids(qi,weight,np.flatnonzero(ok))
    if len(held)<6 or len(distinct)<30:return None
    norm=xy[distinct]/[g.k['width'],g.k['height']]
    if np.linalg.eigvalsh(np.cov(norm.T))[0]<.001:return None
    reliable=[]
    for r,p in candidates.items():
        if r==0:continue
        matches=np.flatnonzero((source==r)&ok)
        if len(matches)<11 or sum(~train[matches])<2:continue
        d,ang=camera_difference(refined,p)
        if d>.09 or ang>4:continue
        relative=np.linalg.inv(g.world[r])@refined
        if g.cloud_overlap(n,r,relative) and g.cloud_overlap(r,n,np.linalg.inv(relative)):
            reliable.append((r,p,len(matches)))
    pair=None
    for i,(r,p,k) in enumerate(reliable):
        for s,q,l in reliable[i+1:]:
            if abs(g.times[r]-g.times[s])<.75:continue
            baseline,turn=camera_difference(g.world[r],g.world[s])
            if baseline<.07 and turn<5:continue
            d,angle=camera_difference(p,q)
            if d>.11 or angle>4.5:continue
            score=min(k,l)/(1+8*d+.2*angle)
            if pair is None or score>pair[0]:pair=(score,r,s,d,angle,k,l)
    if pair is None:return None
    _,r,s,d,angle,k,l=pair
    return dict(frame=n,stamp_s=g.times[n],pose=refined.ravel().tolist(),anchors=[int(r),int(s)],hops=0,
                anchor_difference_m=d,anchor_difference_deg=angle,inliers=[k,l],features=len(distinct),
                held_points=len(held),held_px=float(np.median(err[held])),held_depth_m=float(np.median(de[held])),
                method='native_RGB_multi_reference_metric_PnP')


def run(source,features,out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1);cv2.setRNGSeed(397);torch.set_num_threads(3)
    g=Gallery(source,features,out);anchors=set(g.world)
    # 整段隐藏，防止测试图本身或同一时刻的地图机位进入参考库。
    origin=g.meta['first_original_s'];held={n for n in anchors if int((g.times[n]-origin)//2)%5==2}
    results={};all_ids=sorted(set(g.ids)-anchors)
    state_file=out/'progress.json'
    print('gallery ready',len(anchors),'withheld',len(held),'candidate',len(all_ids),g.device,flush=True)
    for title,targets,refs in [('withheld',sorted(held),anchors-held),('candidates',all_ids,anchors)]:
        path=out/(title+'.jsonl')
        done={r['frame']:r['estimate'] for r in map(json.loads,path.read_text().splitlines())} if path.is_file() else {}
        with path.open('a',encoding='utf8') as log:
            for i,n in enumerate(targets):
                if n in done:continue
                solution=localize(g,n,refs)
                log.write(json.dumps({'frame':n,'estimate':solution})+'\n');log.flush();done[n]=solution
                if (i+1)%12==0:
                    g.db.commit()
                    state_file.write_text(json.dumps({'stage':title,'done':len(done),'total':len(targets),'accepted':sum(bool(v) for v in done.values())}))
                if (i+1)%100==0:print(title,i+1,'accepted',sum(bool(v) for v in done.values()),flush=True)
        g.db.commit();results[title]=[r for r in done.values() if r]
    check=[{'frame':r['frame'],'error_m':e,'error_deg':angle} for r in results['withheld']
        for e,angle in [camera_difference(g.world[r['frame']],np.asarray(r['pose']).reshape(4,4))]]
    gaps=g.meta['gaps']
    eligible={n for n in all_ids if any(a<=g.times[n]-origin<=b for a,b in gaps)}
    accepted=[r for r in results['candidates'] if r['frame'] in eligible]
    report={'source':g.meta['capture'],'run':g.meta['run'],'map_version':g.meta['map_version'],'sampled':len(g.ids),
            'target_frames':len(eligible),'accepted':accepted,'all_extra_registered':len(results['candidates']),
            'withheld_blocks':'2 seconds out of each 10; all their source anchors excluded',
            'withheld_count':len(held),'checked':check,'path_source':'recorded images and saved aligned depth',
            'seconds':time.monotonic()-start,'device':g.device,'camera_calls':0}
    (out/'result.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    g.db.close();print('finished',len(accepted),len(eligible),'held',len(check),len(held),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','features','out'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.source,a.features,a.out)

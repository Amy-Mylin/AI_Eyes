"""离线补查失跟原帧：用多个已定位的实拍视角分别做SIFT、双向PnP和深度检验。"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import math
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scan_session import registered_frame, atomic_json
from box_recorded_frames import recorded_frames,recording_index
from repair_intervals import inverse,disagreement


@dataclass
class View:
    number:int
    stamp:float
    xy:np.ndarray
    xyz:np.ndarray
    desc:np.ndarray
    kd:object
    thumb:np.ndarray
    depth:np.ndarray


def depth_sample(depth,x,y):
    u,v=int(round(x)),int(round(y))
    if not (2<=u<depth.shape[1]-2 and 2<=v<depth.shape[0]-2):return np.nan
    patch=depth[v-1:v+2,u-1:u+2]
    valid=np.sort(patch[(patch>.25)&(patch<6)])
    if len(valid)<3 or valid[-1]-valid[0]>.05+.015*valid[len(valid)//2]:return np.nan
    return float(valid[len(valid)//2])


class KeyViews:
    def __init__(self,width,feature_limit,feature_model=None):
        self.width=width
        self.sift=cv2.SIFT_create(nfeatures=feature_limit,contrastThreshold=.014,edgeThreshold=12,sigma=1.3)
        self.clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(6,4))
        self.k=None
        self.camera=None
        self.learned=None
        if feature_model:
            from learned_features import LearnedFeatures
            self.learned=LearnedFeatures(feature_model,feature_limit)

    def extract(self,frame):
        color,depth,k=registered_frame(frame,self.width)
        if self.k is None:
            self.k=k
            self.camera=np.float64([[k['fx'],0,k['ppx']],[0,k['fy'],k['ppy']],[0,0,1]])
        gray=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)
        small=cv2.resize(gray,(32,24),interpolation=cv2.INTER_AREA).astype(np.float32)
        small=(small-small.mean())/max(5.,float(small.std()))
        if self.learned:
            xy,desc=self.learned.detect(color)
        else:
            points,desc=self.sift.detectAndCompute(self.clahe.apply(gray),None)
            if desc is None:desc=np.empty((0,128),np.float32)
            xy=np.float32([p.pt for p in points]).reshape(-1,2)
            desc=np.ascontiguousarray(np.sqrt(desc/np.maximum(1e-9,desc.sum(axis=1,keepdims=True))))
        z=np.float32([depth_sample(depth,x,y) for x,y in xy])
        xyz=np.column_stack(((xy[:,0]-k['ppx'])*z/k['fx'],(xy[:,1]-k['ppy'])*z/k['fy'],z))
        kd=None
        if len(desc)>=32:
            kd=cv2.FlannBasedMatcher(dict(algorithm=1,trees=3),dict(checks=48));kd.add([desc]);kd.train()
        # 保存半分辨率原始深度，仅作独立于特征匹配的表面核对。
        return View(int(frame.frame_id),frame.rgb_timestamp_ms/1000,xy,xyz,desc,kd,small.ravel(),depth[::2,::2].copy())

    def correspondences(self,a,b):
        if a.kd is None or b.kd is None:return None
        pairs=b.kd.knnMatch(a.desc,k=2)
        ab={m.queryIdx:m.trainIdx for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.79*n.distance}
        if len(ab)<21:return None
        reverse=a.kd.knnMatch(b.desc,k=2)
        ba={m.queryIdx:m.trainIdx for pair in reverse if len(pair)==2 for m,n in [pair] if m.distance<.82*n.distance}
        ids=np.array([(i,j) for i,j in ab.items() if ba.get(j)==i],dtype=int)
        return ids if len(ids)>=20 else None

    def solve(self,a,b,ia,ib):
        valid=np.isfinite(a.xyz[ia,2]) & np.isfinite(b.xyz[ib,2])
        ia,ib=ia[valid],ib[valid]
        if len(ia)<18:return None
        # 每五对留一对；留出像素和深度均不参与PnP估计。
        held=np.arange(len(ia))%5==0
        obj=a.xyz[ia];pix=b.xy[ib]
        ok,r,t,inliers=cv2.solvePnPRansac(obj[~held],pix[~held],self.camera,None,
            iterationsCount=120,reprojectionError=2.3,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers)<14 or len(inliers)<.55*np.count_nonzero(~held):return None
        indices=np.flatnonzero(~held)[inliers.ravel()]
        if len(indices)>=6:r,t=cv2.solvePnPRefineLM(obj[indices],pix[indices],self.camera,None,r,t)
        rot=cv2.Rodrigues(r)[0];camera=obj@rot.T+t.ravel()
        projected=camera[:,:2]/np.maximum(camera[:,2:],.01)*np.array([self.k['fx'],self.k['fy']])+np.array([self.k['ppx'],self.k['ppy']])
        pixel_error=np.linalg.norm(projected-pix,axis=1)
        depth_error=np.abs(camera[:,2]-b.xyz[ib,2])
        good=(camera[:,2]>.2)&(pixel_error<=3)&(depth_error<.045+.025*camera[:,2])
        if good.sum()<18 or (good&held).sum()<max(3,.55*held.sum()):return None
        normalized=(pix[good]-np.array([self.k['ppx'],self.k['ppy']]))/np.array([self.k['width'],self.k['height']])
        if np.linalg.eigvalsh(np.cov(normalized.T))[0]<.001:return None
        T=np.eye(4);T[:3,:3]=rot;T[:3,3]=t.ravel()
        return T,int(good.sum()),float(np.median(pixel_error[good&held])),float(np.median(depth_error[good&held]))

    def geometric_support(self,a,b,transform):
        k=self.k;z=a.depth[::3,::3];y,x=np.nonzero((z>.25)&(z<6))
        if len(x)<130:return False
        value=z[y,x]
        xyz=np.column_stack(((x*6-k['ppx'])*value/k['fx'],(y*6-k['ppy'])*value/k['fy'],value))
        camera=xyz@transform[:3,:3].T+transform[:3,3];d=camera[:,2]
        u=np.rint((camera[:,0]*k['fx']/np.maximum(d,.01)+k['ppx'])/2).astype(int)
        v=np.rint((camera[:,1]*k['fy']/np.maximum(d,.01)+k['ppy'])/2).astype(int)
        inside=(d>.25)&(u>=0)&(v>=0)&(u<b.depth.shape[1])&(v<b.depth.shape[0])
        target=b.depth[v[inside],u[inside]];valid=target>.25
        if valid.sum()<max(100,len(x)*.18):return False
        d=d[inside][valid]
        return np.mean(np.abs(d-target[valid])<.05+.028*d)>=.68

    def match(self,a,b,ids=None):
        ids=self.correspondences(a,b) if ids is None else ids
        if ids is None:return None
        f=self.solve(a,b,ids[:,0],ids[:,1])
        if f is None:return None
        rev=self.solve(b,a,ids[:,1],ids[:,0])
        if rev is None:return None
        distance,angle=disagreement(f[0],inverse(rev[0]))
        if distance>.07 or angle>3 or not self.geometric_support(a,b,f[0]) or not self.geometric_support(b,a,rev[0]):return None
        return {'a_to_b':f[0],'inliers':min(f[1],rev[1]),'held_px':max(f[2],rev[2]),'held_depth_m':max(f[3],rev[3])}


def shortlist(target,anchors,views,max_views):
    ranked=sorted(anchors,key=lambda i:float(np.linalg.norm(views[i].thumb-target.thumb)))
    temporal=sorted(anchors,key=lambda i:abs(views[i].stamp-target.stamp))
    chosen=[]
    for pool,limit in [(temporal,6),(ranked,max_views-6)]:
        added=0
        for i in pool:
            if i in chosen:continue
            if any(abs(views[i].stamp-views[j].stamp)<.8 for j in chosen):continue
            chosen.append(i);added+=1
            if added>=limit:break
    return chosen


def main(args):
    start=time.monotonic();cv2.setNumThreads(2);cv2.setRNGSeed(2701)
    source=args.source.resolve();run=args.run.resolve();output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    summary=json.loads((run/'summary.json').read_text())
    if run!=source and Path(summary.get('source_capture') or '_').name!=source.name:raise ValueError('来源不符')
    graph={int(n):np.asarray(m).reshape(4,4) for n,m in json.loads((run/'graph.json').read_text())['poses']}
    tracking=[json.loads(x) for x in (run/'tracking.jsonl').read_text().splitlines()]
    tracked=[r for r in tracking if r['tracking']]
    gaps=[(a['frame'],b['frame']) for a,b in zip(tracked,tracked[1:]) if b['source_stamp_s']-a['source_stamp_s']>=args.minimum_gap]
    index,_=recording_index(source)
    # 用户提前结束回放时，只查确实播放过的时间范围。原录像余下部分属于尚未播放。
    log=run/'paced-input.jsonl'
    if run!=source and log.is_file():
        limits=summary.get('source_bounds') or {}
        low=limits.get('first_original_ms');high=limits.get('last_original_ms')
        if low is None or high is None:
            scheduled=[json.loads(line)['original_ms'] for line in log.read_text().splitlines()]
            if not scheduled:raise ValueError('回放没有已释放的源帧')
            low,high=min(scheduled),max(scheduled)
        index={n:item for n,item in index.items() if low-.001<=item[0]<=high+.001}
    if tracked and index:
        first=min(index);last=max(index);lo=tracked[0]['frame'];hi=tracked[-1]['frame']
        if (index[lo][0]-index[first][0])*.001>=args.minimum_gap:gaps.insert(0,(first-1,lo))
        if (index[last][0]-index[hi][0])*.001>=args.minimum_gap:gaps.append((hi,last+1))
    targets=[]
    for left,right in gaps:
        ids=[i for i in sorted(index) if left<i<right]
        prev=-1e20
        for i in ids:
            if index[i][0]-prev>=1000/args.hz:
                targets.append(i);prev=index[i][0]
    engine=KeyViews(args.width,args.features,getattr(args,'feature_model',None))
    views={}
    for frame,_ in recorded_frames(source,full=True,frame_ids=set(graph)|set(targets)):
        if abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms)<=40:
            views[int(frame.frame_id)]=engine.extract(frame)
    anchors=sorted(set(graph)&views.keys());accepted=[];matches=0;single_votes={}
    print('extracted',len(views),'anchor',len(anchors),'target',len(targets),'seconds',time.monotonic()-start,flush=True)
    with (output/'checks.jsonl').open('w',buffering=1) as trace:
        for n in targets:
            if n not in views:continue
            target=views[n];votes=[]
            for anchor in shortlist(target,anchors,views,args.candidates):
                match=engine.match(target,views[anchor])
                if match is None:continue
                matches+=1
                world=graph[anchor]@match['a_to_b']
                votes.append((anchor,world,match))
            best=None
            for i,(a,p,ma) in enumerate(votes):
                for b,q,mb in votes[i+1:]:
                    if abs(views[a].stamp-views[b].stamp)<1.2:continue
                    baseline,turn=disagreement(graph[a],graph[b])
                    if baseline<.07 and turn<5:continue
                    d,ang=disagreement(p,q)
                    if d>.11 or ang>5:continue
                    merit=min(ma['inliers'],mb['inliers'])/(1+8*d+.2*ang)
                    if best is None or merit>best[0]:
                        best=(merit,{'frame':n,'stamp_s':target.stamp,'pose':(p if ma['inliers']>=mb['inliers'] else q).ravel().tolist(),
                            'anchors':[a,b],'inliers':[ma['inliers'],mb['inliers']],'anchor_difference_m':d,
                            'anchor_difference_deg':ang,'hops':0,'held_px':max(ma['held_px'],mb['held_px']),
                            'held_depth_m':max(ma['held_depth_m'],mb['held_depth_m'])})
            if best:accepted.append(best[1])
            else:single_votes[n]=votes
            trace.write(json.dumps({'frame':n,'votes':[vote[0] for vote in votes],'accepted':best[1] if best else None})+'\n')
    direct_count=len(accepted)
    pair_cache={}
    for hop in range(1,3):
        previous={v['frame']:v for v in accepted}
        new=[]
        for number,direct in single_votes.items():
            if number in previous:continue
            target=views[number]
            left,right=next((a,b) for a,b in gaps if a<number<b)
            nearby=sorted((v for n,v in previous.items() if left<n<right and abs(views[n].stamp-target.stamp)<1.7),
                          key=lambda v:abs(views[v['frame']].stamp-target.stamp))[:6]
            votes=[(anchor,pose,match,{anchor},True) for anchor,pose,match in direct]
            for v in nearby:
                ref=v['frame'];key=(number,ref)
                if key not in pair_cache:pair_cache[key]=engine.match(target,views[ref])
                edge=pair_cache[key]
                if edge is not None:
                    votes.append((ref,np.asarray(v['pose']).reshape(4,4)@edge['a_to_b'],edge,set(v['anchors']),False))
            best=None
            for i,(ref,p,ma,roots_a,direct_a) in enumerate(votes):
                for ref_b,q,mb,roots_b,direct_b in votes[i+1:]:
                    if direct_a and direct_b or roots_a & roots_b:continue
                    # 双间接约束须从目标两侧实拍得到，不沿一个方向向未知处外推。
                    if not direct_a and not direct_b and not min(ref,ref_b)<number<max(ref,ref_b):continue
                    d,angle=disagreement(p,q)
                    if d>.075 or angle>3.5:continue
                    strength=min(ma['inliers'],mb['inliers'])/(1+10*d+.25*angle)
                    if best is None or strength>best[0]:
                        pose=p if (direct_a or (not direct_b and ma['inliers']>=mb['inliers'])) else q
                        best=(strength,dict(frame=number,stamp_s=target.stamp,pose=pose.ravel().tolist(),
                            anchors=sorted(roots_a|roots_b),parents=[ref,ref_b],hops=hop,inliers=[ma['inliers'],mb['inliers']],
                            anchor_difference_m=d,anchor_difference_deg=angle,held_px=max(ma['held_px'],mb['held_px']),
                            held_depth_m=max(ma['held_depth_m'],mb['held_depth_m'])))
            if best:new.append(best[1])
        accepted.extend(new)
        if not new:break
    accepted.sort(key=lambda v:v['frame'])
    graph_data=json.loads((run/'graph.json').read_text())['poses']
    pose_bytes=json.dumps(sorted(graph_data),separators=(',',':'),allow_nan=False).encode()
    route_version=hashlib.sha256(pose_bytes+b'\n'+hashlib.sha256((run/'tracking.jsonl').read_bytes()).digest()).hexdigest()
    result={'source':str(source),'run':str(run),'gaps':gaps,'target_frames':len(targets),'target_frame_ids':targets,'target_hz':args.hz,'accepted':accepted,
            'map_version':route_version,'direct_count':direct_count,'bridged_count':len(accepted)-direct_count,
            'matched_pairs':matches,'width':args.width,'max_candidates':args.candidates,'seconds':time.monotonic()-start,
            'graph_sha256':hashlib.sha256((run/'graph.json').read_bytes()).hexdigest(),'feature_model':str(getattr(args,'feature_model',None) or 'RootSIFT'),
            'policy':'multi-anchor reciprocal RGB-D PnP with held-out pixels and raw depth'}
    atomic_json(output/'recovery.json',result);print('accepted',len(accepted),'of',len(targets),'seconds',result['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--width',type=int,default=640);p.add_argument('--features',type=int,default=700)
    p.add_argument('--minimum-gap',type=float,default=2.);p.add_argument('--candidates',type=int,default=26);p.add_argument('--hz',type=float,default=4.)
    p.add_argument('--feature-model',type=Path)
    main(p.parse_args())

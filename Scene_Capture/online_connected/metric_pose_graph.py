"""从原图匹配和双侧实测深度构建米制相机图，复查没有进入在线地图的画面。"""
import argparse
from collections import Counter,defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation


PAIR_BASE=2147483647


def invert(T):
    result=np.eye(4);result[:3,:3]=T[:3,:3].T;result[:3,3]=-result[:3,:3]@T[:3,3]
    return result


def delta(A,B):
    return float(np.linalg.norm(A[:3,3]-B[:3,3])),float(np.degrees(Rotation.from_matrix(A[:3,:3].T@B[:3,:3]).magnitude()))


def read_features(folder,db,meta):
    k=meta['native'];reg=meta['registered'];rows={r['image']:r for r in meta['rows']};views={};frame_ids={}
    for dbid,name,cols,blob in db.execute('select i.image_id,i.name,k.cols,k.data from images i join keypoints k on i.image_id=k.image_id'):
        r=rows[name];n=r['frame'];frame_ids[dbid]=n
        xy=np.frombuffer(blob,np.float32).reshape(-1,cols)[:,:2].copy()-.5
        raw=cv2.imread(str(folder/'depth'/r['depth']),cv2.IMREAD_UNCHANGED)
        pix=np.floor((xy+.5)*np.float32([reg['width']/k['width'],reg['height']/k['height']])).astype(int)
        u,v=pix.T;h,w=raw.shape
        zpatch=np.stack([raw[np.clip(v+j,0,h-1),np.clip(u+i,0,w-1)] for i,j in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]]).astype(np.float32)/1000.
        good=(zpatch.min(0)>.25)&(zpatch.max(0)<6)&(np.ptp(zpatch,axis=0)<.055+.014*zpatch[0])
        z=np.where(good,zpatch[0],np.nan)
        xyz=np.column_stack(((xy[:,0]-k['ppx'])*z/k['fx'],(xy[:,1]-k['ppy'])*z/k['fy'],z))
        coarse=raw[::8,::8].astype(np.float32)/1000.;y,x=np.nonzero((coarse>.25)&(coarse<6));d=coarse[y,x]
        cloud=np.column_stack(((x*8-reg['ppx'])*d/reg['fx'],(y*8-reg['ppy'])*d/reg['fy'],d))
        views[n]=(xy,xyz,cloud,raw[::2,::2].copy())
    return views,frame_ids


def solve_pnp(xyz,pixels,K):
    if len(xyz)<10:return None
    okay,r,t,indices=cv2.solvePnPRansac(xyz,pixels,K,None,iterationsCount=140,reprojectionError=3.7,
        confidence=.997,flags=cv2.SOLVEPNP_EPNP)
    if not okay or indices is None or len(indices)<9:return None
    ids=indices.ravel();r,t=cv2.solvePnPRefineLM(xyz[ids],pixels[ids],K,None,r,t)
    T=np.eye(4);T[:3,:3]=cv2.Rodrigues(r)[0];T[:3,3]=t.ravel()
    return T


def support(a,b,reg,T):
    xyz=a[2];raw=b[3]
    if len(xyz)<120:return 0.
    pts=xyz@T[:3,:3].T+T[:3,3];z=pts[:,2]
    u=np.rint((pts[:,0]*reg['fx']/np.maximum(z,.01)+reg['ppx'])/2).astype(int)
    v=np.rint((pts[:,1]*reg['fy']/np.maximum(z,.01)+reg['ppy'])/2).astype(int)
    inside=(z>.25)&(u>=0)&(u<raw.shape[1])&(v>=0)&(v<raw.shape[0])
    measured=raw[v[inside],u[inside]].astype(float)/1000.;ok=(measured>.25)&(measured<6)
    if ok.sum()<max(90,.12*len(xyz)):return 0.
    pred=z[inside][ok];return float(np.mean(abs(measured[ok]-pred)<.055+.026*pred))


def measured_edge(a,b,ids,K,k,reg):
    ia,ib=ids.T
    a3=a[1][ia];b3=b[1][ib];valid=np.isfinite(a3[:,2])&np.isfinite(b3[:,2])
    if valid.sum()<17:return None
    ia,ib=ia[valid],ib[valid];a3,b3=a3[valid],b3[valid];a2,b2=a[0][ia],b[0][ib]
    hold=np.arange(len(ia))%5==0;train=~hold
    forward=solve_pnp(a3[train],b2[train],K);reverse=solve_pnp(b3[train],a2[train],K)
    if forward is None or reverse is None:return None
    d,angle=delta(forward,invert(reverse))
    if d>.10 or angle>4.:return None
    def visibility(T,src,dst,pix):
        p=src@T[:3,:3].T+T[:3,3]
        forecast=p[:,:2]/np.maximum(p[:,2:],.01)*[k['fx'],k['fy']]+[k['ppx'],k['ppy']]
        px=np.linalg.norm(forecast-pix,axis=1);ze=abs(p[:,2]-dst[:,2])
        return (p[:,2]>.25)&(px<4.)&(ze<.055+.024*p[:,2]),px,ze
    fg,fp,fz=visibility(forward,a3,b3,b2);rg,rp,rz=visibility(reverse,b3,a3,a2)
    good=fg&rg;held=hold&good
    if good.sum()<15 or held.sum()<max(3,.49*hold.sum()) or good.mean()<.5:return None
    if min(np.linalg.eigvalsh(np.cov((p[good]/[k['width'],k['height']]).T))[0] for p in (a2,b2))<.0007:return None
    T=np.eye(4);other=invert(reverse)
    T[:3,:3]=Rotation.from_matrix([forward[:3,:3],other[:3,:3]]).mean().as_matrix()
    T[:3,3]=(forward[:3,3]+other[:3,3])*.5
    dense=min(support(a,b,reg,T),support(b,a,reg,invert(T)))
    if dense<.62:return None
    return dict(T=T.ravel().tolist(),inliers=int(good.sum()),held=int(held.sum()),
        reproj_px=float(np.median(np.maximum(fp,rp)[held])),depth_error_m=float(np.median(np.maximum(fz,rz)[held])),
        reciprocal_m=d,reciprocal_deg=angle,dense_fraction=dense)


def edges_from_db(folder,dbfile,meta,out):
    db=sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro',uri=True)
    views,frame_ids=read_features(folder,db,meta);k=meta['native'];reg=meta['registered']
    K=np.float64([[k['fx'],0,k['ppx']],[0,k['fy'],k['ppy']],[0,0,1]])
    times={r['frame']:r['stamp_s'] for r in meta['rows']}
    def pairs():
        sql=('select m.pair_id,m.rows,m.data,t.rows,t.data from matches m left join two_view_geometries t using(pair_id) '
             'where m.rows >= 17 order by m.pair_id')
        for code,count,raw,verified,filtered in db.execute(sql):
            a,b=(frame_ids[i] for i in divmod(code,PAIR_BASE))
            if verified is not None and verified>=17:blob=filtered
            elif abs(times[a]-times[b])<=1.4:blob=raw
            else:continue
            yield a,b,np.frombuffer(blob,np.uint32).reshape(-1,2)
    def check(item):
        a,b,ids=item;r=measured_edge(views[a],views[b],ids,K,k,reg)
        return dict(a=a,b=b,**r) if r else None
    edges=[];cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=5) as workers,(out/'metric-edges.jsonl').open('w') as log:
        batch=[]
        def collect():
            for e in workers.map(check,batch):
                if e:log.write(json.dumps(e)+'\n');edges.append(e)
        for item in pairs():
            batch.append(item)
            if len(batch)>=300:collect();batch.clear()
        if batch:collect()
    db.close();return edges


def select_consistent(edges):
    graph=defaultdict(dict)
    for e in edges:
        a,b=e['a'],e['b'];T=np.asarray(e['T']).reshape(4,4)
        graph[a][b]=T;graph[b][a]=invert(T)
    selected=[]
    for e in edges:
        a,b=e['a'],e['b'];T=graph[a][b]
        shared=sorted(set(graph[a])&set(graph[b]),key=lambda n:abs(n-a)+abs(n-b))[:16]
        agreements=[delta(T,graph[n][b]@graph[a][n]) for n in shared]
        votes=sum(d<=.085 and deg<=3.5 for d,deg in agreements)
        if agreements and votes<max(1,.45*len(agreements)):continue
        if not agreements and (e['inliers']<28 or e['dense_fraction']<.75 or e['reciprocal_m']>.045):continue
        selected.append(dict(e,cycle_votes=votes,tested_cycles=len(shared)))
    return selected


def components(edges):
    adj=defaultdict(set)
    for e in edges:adj[e['a']].add(e['b']);adj[e['b']].add(e['a'])
    unseen=set(adj);parts=[]
    while unseen:
        stack=[min(unseen)];seen=set()
        while stack:
            i=stack.pop()
            if i in seen:continue
            seen.add(i);stack.extend(adj[i]-seen)
        unseen-=seen;parts.append(seen)
    return sorted(parts,key=len,reverse=True)


def optimize(edges,nodes,iterations=32):
    import heapq
    poses={min(nodes):np.eye(4)};adj=defaultdict(list);heap=[];counter=0
    for e in edges:
        w=min(150,e['inliers'])*(.7+.1*min(6,e['cycle_votes']))
        a,b=e['a'],e['b'];T=np.asarray(e['T']).reshape(4,4)
        adj[a].append((-w,b,invert(T)));adj[b].append((-w,a,T))
    def extend(n):
        nonlocal counter
        for cost,other,relative in adj[n]:
            if other not in poses:
                counter+=1;heapq.heappush(heap,(cost,counter,other,n,relative))
    extend(min(nodes))
    while heap:
        _,_,n,parent,relative=heapq.heappop(heap)
        if n in poses:continue
        poses[n]=poses[parent]@relative;extend(n)
    ids=sorted(poses);index={n:i for i,n in enumerate(ids)}
    init=np.array([poses[n] for n in ids]);aa=np.array([index[e['a']] for e in edges]);bb=np.array([index[e['b']] for e in edges])
    T=np.stack([np.asarray(e['T']).reshape(4,4) for e in edges]);measured_R=T[:,:3,:3];measured_t=T[:,:3,3]
    weights=np.sqrt(np.clip(np.array([e['inliers'] for e in edges]),15,130)/45.)[:,None]
    initial=np.column_stack((init[:,:3,3],Rotation.from_matrix(init[:,:3,:3]).as_rotvec()))
    def unpack(x):
        v=np.vstack((initial[:1],x.reshape(-1,6)));return v[:,:3],Rotation.from_rotvec(v[:,3:]).as_matrix()
    def residual(x,normalized=True):
        t,R=unpack(x);bt=R[bb].transpose(0,2,1)
        RP=bt@R[aa];tp=(bt@(t[aa]-t[bb])[:,:,None])[:,:,0]
        dr=Rotation.from_matrix(measured_R.transpose(0,2,1)@RP).as_rotvec();dt=tp-measured_t
        if normalized:return np.column_stack((dt/.035,dr/.03)).__mul__(weights).ravel()
        return np.linalg.norm(dt,axis=1),np.degrees(np.linalg.norm(dr,axis=1))
    rr=[];cc=[]
    for j,(a,b) in enumerate(zip(aa,bb)):
        for i in (a,b):
            if i:
                rr.extend(np.repeat(np.arange(6*j,6*j+6),6));cc.extend(np.tile(np.arange(6*(i-1),6*i),6))
    pat=coo_matrix((np.ones(len(rr),np.uint8),(rr,cc)),shape=(6*len(edges),6*(len(ids)-1))).tocsr()
    solved=least_squares(residual,initial[1:].ravel(),jac_sparsity=pat,loss='huber',f_scale=1.,max_nfev=iterations,
                         ftol=5e-5,xtol=1e-5,gtol=1e-6)
    t,R=unpack(solved.x);result={}
    for i,n in enumerate(ids):
        mat=np.eye(4);mat[:3,:3]=R[i];mat[:3,3]=t[i];result[n]=mat
    return result,residual(solved.x,False)


def align_room(poses,meta):
    saved={r['frame']:np.asarray(r['pose']).reshape(4,4) for r in meta['rows'] if r['pose'] is not None}
    shared=sorted(saved.keys()&poses.keys());times={r['frame']:r['stamp_s'] for r in meta['rows']}
    held={n for n in shared if int((times[n]-meta['first_original_s'])//2)%5==2};train=[n for n in shared if n not in held]
    if len(train)<5 or len(held)<2:return {},None
    estimates=[saved[n][:3,:3]@poses[n][:3,:3].T for n in train]
    align=Rotation.from_matrix(estimates);mean=align.mean();err=(mean.inv()*align).magnitude()
    mean=align[err<=max(math.radians(4.),np.percentile(err,75))].mean().as_matrix()
    shifts=np.stack([saved[n][:3,3]-mean@poses[n][:3,3] for n in train]);t=np.median(shifts,axis=0)
    W=np.eye(4);W[:3,:3]=mean;W[:3,3]=t;placed={n:W@pose for n,pose in poses.items()}
    errors=[dict(frame=n,position_m=d,angle_deg=deg) for n in sorted(held) for d,deg in [delta(placed[n],saved[n])]]
    return placed,dict(transform=W.ravel().tolist(),train=len(train),hold=len(held),scale_fitted=False,holdout_map_agreement=errors)


def run(data,db,out):
    start=time.monotonic();out.mkdir(exist_ok=True,parents=True);meta=json.loads((data/'views.json').read_text(encoding='utf8'))
    done=out/'edge-source.json'
    if done.exists():
        if json.loads(done.read_text())!=meta['map_version']:raise ValueError('图像特征缓存不属于此图')
        raw=[json.loads(s) for s in (out/'metric-edges.jsonl').read_text().splitlines()]
    else:
        raw=edges_from_db(data,db,meta,out);done.write_text(json.dumps(meta['map_version']))
    selected=select_consistent(raw);parts=components(selected)
    print('raw',len(raw),'consistent',len(selected),'parts',[len(p) for p in parts[:12]],flush=True)
    reports=[];all_poses={};support={}
    for j,part in enumerate(parts):
        if len(part)<5:continue
        edges=[e for e in selected if e['a'] in part]
        estimated,(errors,angles)=optimize(edges,part)
        good=[e for e,d,r in zip(edges,errors,angles) if d<=.14 and r<=5.5]
        for component in components(good):
            if len(component)<5:continue
            refined=[e for e in good if e['a'] in component]
            poses,(es,rs)=optimize(refined,component,24)
            placed,alignment=align_room(poses,meta)
            degree=Counter(n for e in refined for n in (e['a'],e['b']))
            cycles=Counter(n for e in refined if e['cycle_votes']>=1 for n in (e['a'],e['b']))
            reports.append(dict(size=len(poses),edges=len(refined),alignment=alignment,frames=sorted(poses),
                       residual_m_p50_p95=np.percentile(es,[50,95]).tolist(),residual_deg_p50_p95=np.percentile(rs,[50,95]).tolist()))
            if not placed:continue
            group=len(reports)
            for n,T in placed.items():
                all_poses[n]=T.ravel().tolist();support[n]={'degree':degree[n],'cycle_edges':cycles[n],'component':group}
    report=dict(session=meta['capture'],original_map_version=meta['map_version'],poses=all_poses,support=support,
                components=reports,raw_edges=len(raw),cycle_checked_edges=len(selected),seconds=time.monotonic()-start,
                no_fitted_scale=True,mode='metric_RGBD_pose_graph_with_saved_camera_reference')
    (out/'metric-poses.json').write_text(json.dumps(report),encoding='utf8');print('room poses',len(all_poses),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('data','database','out'):parser.add_argument(arg,type=Path)
    args=parser.parse_args();run(args.data,args.database,args.out)

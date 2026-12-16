"""对特定缺口的每一张原片，独立计算正反密集彩深运动，用另一组稀疏像素和深度复核。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import time
os.environ.setdefault('OMP_NUM_THREADS','2')

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
from metric_pose_graph import delta,invert,support,components,optimize,select_consistent
from audit_hard_turn import fit


def run(data,known_file,original,seed_file,begin,end,out):
    out.mkdir(exist_ok=True,parents=True);start=time.monotonic();cv2.setNumThreads(1)
    meta=json.loads((data/'views.json').read_text(encoding='utf8'));rows={r['frame']:r for r in meta['rows']}
    ids=sorted(n for n in rows if begin<=n<=end);k=meta['registered'];size=(k['width'],k['height'])
    cam=o3d.camera.PinholeCameraIntrinsic(*size,k['fx'],k['fy'],k['ppx'],k['ppy'])
    od=o3d.pipelines.odometry;opt=od.OdometryOption();opt.iteration_number_per_pyramid_level=o3d.utility.IntVector([12,8,6]);opt.depth_diff_max=.11
    seed_rows=json.loads(seed_file.read_text())['alternate-fixed-detail640']
    seed={r['frame']:np.asarray(r['pose']).reshape(4,4) for r in seed_rows if r['tracking']};stamps={n:r['stamp_s'] for n,r in rows.items()}
    @lru_cache(maxsize=18)
    def view(n):
        row=rows[n];im=cv2.resize(cv2.imread(str(data/'images'/row['image'])),size,interpolation=cv2.INTER_AREA)
        raw=cv2.imread(str(data/'depth'/row['depth']),cv2.IMREAD_UNCHANGED)
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(im[:,:,::-1])),o3d.geometry.Image(raw),1000.,6.,True)
        grey=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);corners=cv2.goodFeaturesToTrack(grey,360,.008,5)
        z=raw[::8,::8].astype(float)/1000.;y,x=np.nonzero((z>.25)&(z<6));d=z[y,x]
        cloud=np.column_stack(((x*8-k['ppx'])*d/k['fx'],(y*8-k['ppy'])*d/k['fy'],d))
        return grey,corners,cloud,raw[::2,::2],raw,rgbd
    def depth_at(raw,pixels):
        u,v=np.rint(pixels).astype(int).T;u=np.clip(u,1,raw.shape[1]-2);v=np.clip(v,1,raw.shape[0]-2)
        cuts=np.stack([raw[v+j,u+i] for j,i in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]]).astype(float)/1000.
        return np.where((cuts.min(0)>.25)&(cuts.max(0)<6)&(np.ptp(cuts,axis=0)<.07+.015*cuts[0]),cuts[0],np.nan)
    def verify(a,b,T):
        x=a[1]
        if x is None or len(x)<18:return 0,999.,999.
        dest,status,_=cv2.calcOpticalFlowPyrLK(a[0],b[0],x,None,winSize=(21,21),maxLevel=3)
        back,rs,_=cv2.calcOpticalFlowPyrLK(b[0],a[0],dest,None,winSize=(21,21),maxLevel=3)
        xy=x.reshape(-1,2);y=dest.reshape(-1,2)
        good=(status.ravel()>0)&(rs.ravel()>0)&(np.linalg.norm(back.reshape(-1,2)-xy,axis=1)<.9)
        z=depth_at(a[4],xy);dz=depth_at(b[4],y);ok=good&np.isfinite(z)&np.isfinite(dz)
        if ok.sum()<18:return 0,999.,999.
        xy,y,z,dz=xy[ok],y[ok],z[ok],dz[ok]
        xyz=np.column_stack(((xy[:,0]-k['ppx'])*z/k['fx'],(xy[:,1]-k['ppy'])*z/k['fy'],z))
        pred=xyz@T[:3,:3].T+T[:3,3];d=pred[:,2];proj=pred[:,:2]/np.maximum(d[:,None],.01)*[k['fx'],k['fy']]+[k['ppx'],k['ppy']]
        err=np.linalg.norm(proj-y,axis=1);de=abs(d-dz);agree=(err<3.)&(de<.05+.02*d)&(d>.25)
        if agree.sum()<18 or agree.mean()<.6:return 0,999.,999.
        cov=np.linalg.eigvalsh(np.cov((xy[agree]/size).T))
        if cov[0]<.0007:return 0,999.,999.
        return int(agree.sum()),float(np.median(err[agree])),float(np.median(de[agree]))
    pairs=[(a,ids[i+j]) for i,a in enumerate(ids) for j in (1,2,4) if i+j<len(ids) and stamps[ids[i+j]]-stamps[a]<.39]
    def one(item):
        a,b=item;A=view(a);B=view(b)
        guess=invert(seed[b])@seed[a] if a in seed and b in seed else np.eye(4)
        win,T,_=od.compute_rgbd_odometry(A[5],B[5],cam,guess,od.RGBDOdometryJacobianFromHybridTerm(),opt)
        if not win:return None
        # 反向从单位变换开始，避免直接继承正向的初值。
        win,Q,_=od.compute_rgbd_odometry(B[5],A[5],cam,np.eye(4),od.RGBDOdometryJacobianFromHybridTerm(),opt)
        if not win:return None
        reverse=invert(Q);dist,ang=delta(T,reverse)
        if dist>.06 or ang>2.8:return None
        T[:3,:3]=Rotation.from_matrix([T[:3,:3],reverse[:3,:3]]).mean().as_matrix();T[:3,3]=(T[:3,3]+reverse[:3,3])*.5
        matches,px,depth=verify(A,B,T)
        if not matches:return None
        frac=min(support(A,B,k,T),support(B,A,k,invert(T)))
        if frac<.65:return None
        return dict(a=a,b=b,T=T.ravel().tolist(),inliers=matches,held=matches,reproj_px=px,depth_error_m=depth,
                    dense_fraction=frac,reciprocal_m=dist,reciprocal_deg=ang,method='dense_RGBD_two_directions_and_checked_flow')
    edges=[]
    with ThreadPoolExecutor(max_workers=2) as pool,(out/'edges.jsonl').open('w') as log:
        for i,e in enumerate(pool.map(one,pairs)):
            if e:edges.append(e);log.write(json.dumps(e)+'\n')
            if i%150==0:print('pairs',i,'accepted',len(edges),flush=True)
    filtered=select_consistent(edges);parts=components(filtered);rec=json.loads(known_file.read_text(encoding='utf8'))
    world={int(i):np.asarray(p).reshape(4,4) for i,p in json.loads((original/'graph.json').read_text())['poses']}
    world.update({r['frame']:np.asarray(r['pose']).reshape(4,4) for r in rec['accepted'] if r['frame'] not in rec.get('common_disagreement',[])})
    checks=[]
    for part in parts:
        group=[e for e in filtered if e['a'] in part]
        if len(part)<5:continue
        poses,(err,ang)=optimize(group,part)
        # 对这次诊断只判断已证实的硬缺口，输出坐标要另有两侧约束。
        left=sorted(n for n in part&world.keys() if 845<=n<=907);right=sorted(n for n in part&world.keys() if 1026<=n<=1090)
        A,proof_l=fit(left,poses,world);B,proof_r=fit(right,poses,world)
        mids=sorted(n for n in part if 907<n<1026)
        row=dict(size=len(part),frames=sorted(part),left=proof_l,right=proof_r,missing_area_observations=len(mids),
                 edge_error_p90_m=float(np.percentile(err,90)),edge_error_p90_deg=float(np.percentile(ang,90)))
        if A is not None and B is not None and mids:
            residuals=[delta(A@poses[n],B@poses[n]) for n in mids];mx=np.max(residuals,axis=0)
            row.update(maximum_m=float(mx[0]),maximum_deg=float(mx[1]),two_sided_consistent=bool(mx[0]<=.12 and mx[1]<=5.))
        checks.append(row)
    result=dict(range=[begin,end],raw_views=len(ids),attempted=len(pairs),validated_edges=len(edges),cycle_edges=len(filtered),
                parts=checks,seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
    print([(r['size'],r['missing_area_observations'],r.get('maximum_m')) for r in checks],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('data','known','record','seeds','output'):parser.add_argument(arg,type=Path)
    parser.add_argument('--first',type=int,required=True);parser.add_argument('--last',type=int,required=True)
    a=parser.parse_args();run(a.data,a.known,a.record,a.seeds,a.first,a.last,a.output)

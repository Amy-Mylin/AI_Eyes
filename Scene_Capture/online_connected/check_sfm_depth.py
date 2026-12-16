"""按每个视角的原始深度核验 SfM 地标及相邻实拍表面，并独立核对原地图坐标。"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'target/scan_refine_runtime'))
import pycolmap as p
from metric_pose_graph import delta,invert,support


def check(data,model_path,out):
    start=time.monotonic();meta=json.loads((data/'views.json').read_text(encoding='utf8'))
    sm=json.loads((model_path/'metric-poses.json').read_text(encoding='utf8'))
    if sm['original_map_version']!=meta['map_version']:raise ValueError('精修模型来源不符')
    model=p.Reconstruction(model_path);k=meta['native'];reg=meta['registered']
    rows={r['frame']:r for r in meta['rows']};by_name={r['image']:r['frame'] for r in rows.values()}
    raw_known={n:np.asarray(r['pose']).reshape(4,4) for n,r in rows.items() if r['pose'] is not None}
    poses={int(n):np.asarray(T).reshape(4,4) for n,T in sm['poses'].items()};sources={im.image_id:by_name[im.name] for im in model.images.values()}
    @lru_cache(maxsize=24)
    def view(n):
        raw=cv2.imread(str(data/'depth'/rows[n]['depth']),cv2.IMREAD_UNCHANGED)
        coarse=raw[::8,::8]/1000.;y,x=np.nonzero((coarse>.25)&(coarse<6));z=coarse[y,x]
        cloud=np.column_stack(((x*8-reg['ppx'])*z/reg['fx'],(y*8-reg['ppy'])*z/reg['fy'],z))
        return raw,None,cloud,raw[::2,::2]
    shares={};all_checks={}
    landmarks={pid:(point.xyz,[sources[e.image_id] for e in point.track.elements if e.image_id in sources])
               for pid,point in model.points3D.items()}
    for im in model.images.values():
        n=sources[im.image_id];T=poses[n];raw=view(n)[0]
        pairs=[(v.xy,v.point3D_id) for v in im.points2D if v.has_point3D()]
        if len(pairs)<18:continue
        xy=np.stack([xy for xy,_ in pairs]);pids=np.array([pid for _,pid in pairs]);xyz=np.stack([landmarks[pid][0] for pid in pids])
        u,v=np.floor(xy*np.asarray([reg['width']/k['width'],reg['height']/k['height']])).astype(int).T
        safe=(u>=1)&(u<raw.shape[1]-1)&(v>=1)&(v<raw.shape[0]-1);u=u[safe];v=v[safe];xy=xy[safe];pids=pids[safe];xyz=xyz[safe]
        if len(xy)<18:continue
        zbox=np.stack([raw[v+j,u+i] for j,i in [(0,0),(0,-1),(0,1),(-1,0),(1,0)]]).astype(float)/1000.
        depth=zbox[0];observed=(zbox.min(0)>.25)&(zbox.max(0)<6)&(np.ptp(zbox,axis=0)<.055+.012*depth)
        camera=(xyz-T[:3,3])@T[:3,:3];pred=camera[:,2];observed&=pred>.2
        if observed.sum()<15:continue
        err=np.abs(depth-pred);pix=camera[:,:2]/np.maximum(pred[:,None],.01)*[k['fx'],k['fy']]+[k['ppx']+.5,k['ppy']+.5]
        err_px=np.linalg.norm(pix-xy,axis=1)
        good=observed&(err<.065+.03*depth)&(err_px<3.)
        fraction=float(good.sum()/observed.sum())
        spread=np.linalg.eigvalsh(np.cov((xy[good]/[k['width'],k['height']]).T))[0] if good.sum()>=3 else 0
        passed=good.sum()>=20 and fraction>=.63 and spread>=.0009 and np.median(err[observed])<=.095
        all_checks[n]=dict(frame=n,landmark_observations=len(pairs),with_clean_depth=int(observed.sum()),depth_supported=int(good.sum()),
            fraction=fraction,median_depth_error_m=float(np.median(err[observed])),p90_depth_error_m=float(np.percentile(err[observed],90)),
            median_pixel_error=float(np.median(err_px[good])) if good.any() else None,spread=float(spread),sparse_depth_pass=bool(passed))
        if passed:
            refs=Counter()
            for pid in pids[good]:
                refs.update(j for j in landmarks[pid][1] if j!=n)
            shares[n]=refs
    allowed={};anchored=[];holdout=[]
    for n,refs in shares.items():
        row=all_checks[n];T=poses[n];supports=[]
        for j,count in refs.most_common():
            if count<9:break
            if j not in shares:continue
            relative=invert(poses[j])@T
            ratio=min(support(view(n),view(j),reg,relative),support(view(j),view(n),reg,invert(relative)))
            if ratio>=.65:supports.append((j,count,ratio,relative))
            # 保留足够不同的原始地图机位；相邻的精修帧也可核验表面。
            if len(supports)>=20 and sum(j in raw_known for j,_,_,_ in supports)>=7:break
            if len(supports)>=40:break
        if len(supports)<2:continue
        row=dict(row,dense_neighbor_checks=[{'frame':int(j),'common':int(count),'depth_agreement':float(f)} for j,count,f,_ in supports])
        allowed[n]=row
        # 验证已有稿的机位时，去掉其前后0.5秒的全部原机位，防止临近帧重复自检。
        anchors=[(j,count,frac,raw_known[j]@relative) for j,count,frac,relative in supports if j in raw_known and
                 (n not in raw_known or abs(rows[j]['stamp_s']-rows[n]['stamp_s'])>.5)]
        best=None
        for i,(j,ct,agree,a) in enumerate(anchors):
            for l,c2,agree2,b in anchors[i+1:]:
                if abs(rows[j]['stamp_s']-rows[l]['stamp_s'])<.8:continue
                base,turn=delta(raw_known[j],raw_known[l])
                if base<.07 and turn<5:continue
                d,deg=delta(a,b)
                if d>.10 or deg>4.5:continue
                merit=min(ct,c2)*min(agree,agree2)/(1+10*d+.2*deg)
                if best is None or merit>best[0]:best=(merit,j,l,a if ct>=c2 else b,d,deg,ct,c2)
        if best:
            _,j,l,place,dist,deg,c1,c2=best
            witness=dict(frame=n,pose=place.ravel().tolist(),anchors=[int(j),int(l)],stamp_s=rows[n]['stamp_s'],
                         anchor_difference_m=dist,anchor_difference_deg=deg,inliers=[int(c1),int(c2)],hops=0,
                         held_depth_m=row['median_depth_error_m'],method='global_image_BA_checked_with_original_RGBD')
            if n in raw_known:
                d,ang=delta(place,raw_known[n]);holdout.append(dict(frame=n,error_m=d,error_deg=ang))
            else:anchored.append(witness)
    gaps=meta['gaps'];first=meta['first_original_s'];targets={n for n,r in rows.items() if r['pose'] is None and
                         any(a<=r['stamp_s']-first<=b for a,b in gaps)}
    report=dict(source=meta['capture'],run=meta['run'],map_version=meta['map_version'],sampled=len(rows),registered=len(poses),
        target_frames=len(targets),sparse_checks=all_checks,geometry_verified=allowed,
        verified_in_original_gaps=sorted(targets&allowed.keys()),accepted=[w for w in anchored if w['frame'] in targets],
        anchored_checks_on_known=holdout,elapsed_s=time.monotonic()-start)
    out.write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    print('registered',len(poses),'depth+neighbors',len(allowed),'in gaps',len(targets&allowed.keys()),'original-world anchors',
          len(report['accepted']),'known comparison',len(holdout),flush=True)


if __name__=='__main__':
    p0=argparse.ArgumentParser()
    for n in ('source','model','out'):p0.add_argument(n,type=Path)
    a=p0.parse_args();check(a.source,a.model,a.out)

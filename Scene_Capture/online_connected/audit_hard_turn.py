"""同一段急转分别从断点两侧对齐，检查报告连续输出的位置是否能落回相同房间坐标。"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def fit(ids,local,world):
    if len(ids)<3:return None,dict(common=len(ids))
    transforms=[world[n]@np.linalg.inv(local[n]) for n in ids]
    def votes(A):
        accepted=[]
        for n in ids:
            trial=A@local[n];known=world[n]
            d=np.linalg.norm(trial[:3,3]-known[:3,3])
            r=np.degrees(Rotation.from_matrix(trial[:3,:3].T@known[:3,:3]).magnitude())
            if d<=.13 and r<=6:accepted.append(n)
        return accepted
    chosen=max((votes(T) for T in transforms),key=len)
    if len(chosen)<max(3,.7*len(ids)):return None,dict(common=len(ids),consistent=len(chosen))
    R=Rotation.from_matrix([world[n][:3,:3]@local[n][:3,:3].T for n in chosen]).mean().as_matrix()
    t=np.median([world[n][:3,3]-R@local[n][:3,3] for n in chosen],axis=0)
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=t
    return T,dict(common=len(ids),used=chosen)


def run(data,record,extra,raw,corrected,out):
    meta=json.loads((data/'views.json').read_text(encoding='utf8'));times={r['frame']:r['stamp_s'] for r in meta['rows']}
    graph=json.loads((record/'graph.json').read_text());rec=json.loads(extra.read_text(encoding='utf8'))
    world={int(n):np.asarray(m).reshape(4,4) for n,m in graph['poses']}
    for r in rec['accepted']:
        if r['frame'] not in rec.get('common_disagreement',[]):world[r['frame']]=np.asarray(r['pose']).reshape(4,4)
    rows=[json.loads(s) for s in (record/'tracking.jsonl').read_text().splitlines()]
    trusted={r['frame']:r['source_stamp_s'] for r in rows if r['tracking']}
    trusted.update({r['frame']:r['stamp_s'] for r in rec['accepted'] if r['frame'] not in rec.get('common_disagreement',[])})
    ordered=sorted(trusted,key=trusted.get);start,end=max(zip(ordered,ordered[1:]),key=lambda p:trusted[p[1]]-trusted[p[0]])
    t0=trusted[start];t1=trusted[end];sets={}
    for name,rs in json.loads(raw.read_text()).items():
        sets[name+'/online']={r['frame']:np.asarray(r['pose']).reshape(4,4) for r in rs if r['tracking']}
    for name,methods in json.loads(corrected.read_text()).items():
        for method,ps in methods.items():sets[name+'/'+method]={int(i):np.asarray(T).reshape(4,4) for i,T in ps.items()}
    evidence={}
    for name,poses in sets.items():
        both=poses.keys()&world.keys()&times.keys()
        left=sorted(n for n in both if t0-4<=times[n]<=t0);right=sorted(n for n in both if t1<=times[n]<=t1+4)
        A,l=fit(left,poses,world);B,r=fit(right,poses,world);middle=sorted(n for n in poses.keys()&times.keys() if t0<times[n]<t1)
        proof=dict(left=l,right=r,source_poses=len(middle))
        if A is not None and B is not None and middle:
            ds=[np.linalg.norm((A@poses[n])[:3,3]-(B@poses[n])[:3,3]) for n in middle]
            angle=float(np.degrees(Rotation.from_matrix(A[:3,:3].T@B[:3,:3]).magnitude()))
            proof.update(position_discrepancy_p50_p95_max_m=np.percentile(ds,[50,95,100]).tolist(),
                         alignment_angle_deg=angle,both_sides_within_12cm_5deg=bool(max(ds)<=.12 and angle<=5))
        evidence[name]=proof
    result=dict(source=record.name,interval_frames=[start,end],duration_s=t1-t0,methods=evidence,
        scope='同源不同地图两端的坐标一致性，无独立现场动捕')
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(start,end,[(n,[round(v,2) for v in e.get('position_discrepancy_p50_p95_max_m',[])],round(e.get('alignment_angle_deg',-1),1)) for n,e in evidence.items() if 'detail640' in n])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('data','record','extra','raw','corrected','output'):p.add_argument(key,type=Path)
    a=p.parse_args();run(a.data,a.record,a.extra,a.raw,a.corrected,a.output)

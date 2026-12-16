"""用光学动捕核验相机的位移方向和转动，统计范围限定在实际输出的轨迹帧。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from mocap_benchmark import groundtruth
from route_notebook import movement_support,observed_track
from scan_session import atomic_json


def score(data,run):
    rows=[json.loads(s) for s in (run/'frames.jsonl').read_text().splitlines()]
    graph=json.loads((run/'graph.json').read_text())
    world={int(n):np.asarray(T).reshape(4,4) for n,T in graph['poses']};nodes=[]
    stamps={r['frame']:r['original_stamp_s'] for r in rows};truth=groundtruth(data,stamps)
    segment=0;lost=False;origin=rows[0]['original_stamp_s']
    for r in rows:
        r['source_stamp_s']=r['original_stamp_s'];n=r['frame']
        if not r['tracking'] or r.get('relocalized'):lost=True
        if n not in world:continue
        if lost and nodes:segment+=1
        lost=False;t=stamps[n];T=world[n]
        nodes.append(dict(frame=n,stamp_s=t,elapsed_s=t-origin,segment=segment,xyz_m=T[:3,3].tolist(),
                          look=T[:3,2].tolist(),up=(-T[:3,1]).tolist()))
    track=[r for r in observed_track(nodes,world,rows) if r['frame'] in truth]
    reference=[]
    for r in track:
        T=truth[r['frame']]
        reference.append(dict(r,xyz_m=T[:3,3].tolist(),look=T[:3,2].tolist()))
    movement_support(reference)
    a=np.array([r['xyz_m'] for r in track]);b=np.array([r['xyz_m'] for r in reference])
    u,_,vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
    R=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
    confusion={};angles=[]
    for pred,gt in zip(track,reference):
        label=gt['movement']+' / '+pred['movement'];confusion[label]=confusion.get(label,0)+1
        if gt['travel_direction'] and pred['travel_direction']:
            cosine=np.dot(R@pred['travel_direction'],gt['travel_direction'])
            angles.append(float(np.degrees(np.arccos(np.clip(cosine,-1,1)))))
    positive=lambda p:p['movement']=='连续位移估计'
    true_positive=sum(positive(p) and positive(q) for p,q in zip(track,reference))
    return dict(dataset=data.name,method=run.name,map_nodes=len(nodes),observed_scored=len(track),
       true_motion_windows=sum(map(positive,reference)),predicted_motion_windows=sum(map(positive,track)),
       agreed_motion_windows=true_positive,forward_direction_p50_p95_deg=np.percentile(angles,[50,95]).tolist() if angles else None,
       confusion_groundtruth_prediction=confusion,scope='visible camera displacement; no human foot or torso ground truth')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();report=score(a.data,a.run);atomic_json(a.out,report);print(report,flush=True)

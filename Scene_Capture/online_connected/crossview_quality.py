"""同一批真实训练帧、同一批未融合深度帧，对照两个轨迹的跨视角几何一致性。"""
import argparse
import json
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import time
import numpy as np
from scan_session import registered_frame,atomic_json
from scan_surface import volume,integrate
from surface_metrics import raycheck
from box_recorded_frames import recorded_frames,recording_index


def world_poses(folder):
    graph={int(i):np.asarray(value).reshape(4,4) for i,value in json.loads((folder/'graph.json').read_text())['poses']}
    rows=[json.loads(line) for line in (folder/'tracking.jsonl').read_text().splitlines()]
    segments=[];part=[];last=None
    for r in rows:
        if not r['tracking'] or r.get('relocalized') or (last is not None and r['source_stamp_s']-last>.7):
            if part:segments.append(part);part=[]
        if r['tracking']:part.append(r)
        last=r['source_stamp_s']
    if part:segments.append(part)
    result={}
    for part in segments:
        anchors=[r for r in part if r['frame'] in graph]
        if not anchors:continue
        ts=np.array([r['source_stamp_s'] for r in anchors])
        corrections=[graph[r['frame']]@np.linalg.inv(np.asarray(r['pose']).reshape(4,4)) for r in anchors]
        for row in part:
            slot=int(np.argmin(abs(ts-row['source_stamp_s'])))
            if abs(ts[slot]-row['source_stamp_s'])>.9:continue
            result[row['frame']]=corrections[slot]@np.asarray(row['pose']).reshape(4,4)
    return result


def main(args):
    source=args.source.resolve();a=args.original.resolve();b=args.candidate.resolve();start=time.monotonic()
    for run in (a,b):
        summary=json.loads((run/'summary.json').read_text())
        if run!=source and Path(summary.get('source_capture') or '_').name!=source.name:raise ValueError('原录像与输入不一致')
    poses=[world_poses(a),world_poses(b)]
    rgb,_=recording_index(source);common=sorted(set(rgb)&set(poses[0])&set(poses[1]))
    if len(common)<60:raise ValueError('共同可用机位不足')
    hold={common[i] for i in np.linspace(0,len(common)-1,30,dtype=int)}
    hold_times=np.array([rgb[i][0] for i in hold])
    train=[];previous=-np.inf
    for i in common:
        stamp=rgb[i][0]
        if stamp-previous>=450 and np.min(np.abs(hold_times-stamp))>=220:
            train.append(i);previous=stamp
    if len(train)<20:raise ValueError('共同训练机位不足')
    grids=[volume(.04),volume(.04)];views=[];selected=set(train)|hold
    for frame,_ in recorded_frames(source,full=True,frame_ids=selected):
        i=int(frame.frame_id)
        if abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms)>40:raise ValueError('共同机位出现错误的深度配对')
        color,depth,k=registered_frame(frame,480)
        if i in hold:views.append((i,depth,k));continue
        for j in range(2):integrate(grids[j],color,depth,k,poses[j][i])
    assert len(views)==len(hold) and not set(train)&hold
    quality=[]
    for grid,dictionary in zip(grids,poses):
        mesh=grid.extract_triangle_mesh(weight_threshold=2.).to_legacy()
        quality.append(dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles),**raycheck(mesh,views,dictionary)))
    scored={a['frame'] for a,b in zip(quality[0]['per_view'],quality[1]['per_view']) if a['mae_m'] is not None and b['mae_m'] is not None}
    for result in quality:
        rows=result['per_view']
        result['median']={'coverage':float(np.median([r['coverage'] for r in rows]))}
        result['median'].update({k:float(np.median([r[k] for r in rows if r['frame'] in scored])) if scored else None
                                 for k in ('mae_m','p90_m','near_20cm','far_20cm')})
        result['unscorable_frames']=[r['frame'] for r in rows if r['mae_m'] is None]
        result['number_in_paired_error']=len(scored)
    result={'source':source.name,'original':a.name,'candidate':b.name,'raw_frames':len(rgb),'common_poses':len(common),
            'train_frames':train,'held_frames':sorted(hold),'original_quality':quality[0],'candidate_quality':quality[1],
            'scope':'相同真实源帧；保留帧及附近220毫秒未参与表面融合；视觉位姿仍来自同源录像，不是独立尺量',
            'width':480,'voxel_m':.04,'seconds':time.monotonic()-start}
    atomic_json(args.output,result)
    print(len(train),len(hold),quality[0]['median'],quality[1]['median'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('original',type=Path);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    main(p.parse_args())

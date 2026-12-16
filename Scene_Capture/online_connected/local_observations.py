"""列出失跟时实际观测的独立片段，核对回接两侧可比较的原始地图机位。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np


LOCAL_ASSET=re.compile(r'local-([1-9][0-9]*)-([1-9][0-9]*)\.ply')
REVIEW_ASSET=re.compile(r'review-([1-9][0-9]*)-([1-9][0-9]*)\.ply')


def fragment_path(folder,name):
    if LOCAL_ASSET.fullmatch(name):return folder/name
    match=REVIEW_ASSET.fullmatch(name)
    if match:return folder/'route_review'/'fragments'/f'local-{match[1]}-{match[2]}.ply'
    return None


def list_assets(folder):
    items=[]
    for path in folder.glob('local-*-*.ply'):
        match=LOCAL_ASSET.fullmatch(path.name)
        if not match:continue
        with path.open('rb') as stream:
            header=stream.read(256).split(b'end_header\n',1)[0]
        vertices=re.search(rb'(?m)^element vertex ([0-9]+)$',header)
        if vertices:
            items.append({'group':int(match[1]),'section':int(match[2]),'asset':path.name,
                          'points':int(vertices[1]),'version':path.stat().st_mtime_ns})
    retained=folder/'route_review'/'fragments'/'local-sections.json'
    if retained.is_file():
        data=json.loads(retained.read_text())
        for section in data['sections']:
            g=section['group'];s=section['section'];name=f'review-{g}-{s}.ply';path=fragment_path(folder,name)
            if path is not None and path.is_file():
                items.append(dict(group=g,section=s,points=section['points'],asset=name,origin='after_save_raw_RGBD',
                             version=path.stat().st_mtime_ns))
    return sorted(items,key=lambda item:(item.get('origin',''),item['group'],item['section']))


def assess(folder):
    from repair_intervals import align_side,disagreement
    from scan_session import atomic_json
    graph=json.loads((folder/'graph.json').read_text())
    world={int(i):np.asarray(m).reshape(4,4) for i,m in graph['poses']}
    trace=folder/'local-tracking.jsonl'
    if not trace.is_file():return
    primary={r['frame']:r for r in map(json.loads,(folder/'tracking.jsonl').read_text().splitlines())}
    grouped=defaultdict(list)
    for row in map(json.loads,trace.read_text().splitlines()):
        grouped[row['group'],row['section']].append(row)
    sections=[];supported=set();missing={n for n,r in primary.items() if not r['tracking']}
    for record in list_assets(folder):
        if record.get('origin')=='after_save_raw_RGBD':continue
        rows=grouped[record['group'],record['section']]
        local={r['frame']:np.asarray(r['local_pose']).reshape(4,4) for r in rows
               if r['local_pose'] is not None and r['local_inliers']>=20}
        new=set(local)&missing
        supported.update(new)
        evidence=dict(record,coordinate='local_only',observed=len(local),lost_observed=len(new),
                      observed_while_lost=sorted(new),first_camera=next(r['local_pose'] for r in rows if r['local_pose'] is not None))
        # 两侧只取原地图优化过的同一机位。单侧重叠不能证明已经穿过缺口。
        if new:
            comparison=[]
            for side in ('before','after'):
                anchor=[n for n in sorted(local.keys()&world.keys()) if n<min(new)] if side=='before' else [
                        n for n in sorted(local.keys()&world.keys()) if n>max(new)]
                spread=primary[anchor[-1]]['source_stamp_s']-primary[anchor[0]]['source_stamp_s'] if anchor else 0.
                transform,details=align_side(local,world,anchor) if spread>=.35 else (None,{'reason':'同侧重叠时间不足','common':len(anchor)})
                evidence[side]=details;comparison.append(transform)
            if all(m is not None for m in comparison):
                # 比较真实观测位置的偏差，避免局部坐标原点的旋转掩盖远处误差。
                errors=[disagreement(comparison[0]@local[n],comparison[1]@local[n]) for n in new]
                distance,angle=np.max(errors,axis=0)
                evidence['two_sided_check']={'max_distance_m':float(distance),'max_angle_deg':float(angle),
                    'consistent':bool(distance<=.12 and angle<=5.)}
        sections.append(evidence)
    queue_file=folder/'local-queue.json'
    result={'run':folder.name,'coordinate':'local_only','primary_lost':len(missing),'distinct_local_observations_while_lost':len(supported),
            'missing_in_both':len(missing-supported),'sections':sections,
            'queue_dropped':json.loads(queue_file.read_text()).get('queue_dropped') if queue_file.is_file() else None}
    atomic_json(folder/'local-sections.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path)
    result=assess(p.parse_args().folder)
    if result:print({k:v for k,v in result.items() if k!='sections'},'sections',len(result['sections']))

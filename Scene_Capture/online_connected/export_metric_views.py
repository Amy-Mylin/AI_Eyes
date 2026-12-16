"""导出同一录像的原生照片、配准深度和米制机位，供电脑复查断点与训练展示模型。"""
import argparse
from pathlib import Path
import json
import shutil
import time

import cv2
import numpy as np
from scan_session import atomic_json,registered_frame
from box_recorded_frames import recorded_frames,recording_index
from route_notebook import build_route


def export(source,run,out,ranges=()):
    start=time.monotonic();source=source.resolve();run=run.resolve()
    route=build_route(run);graph=json.loads((run/'graph.json').read_text())
    summary=json.loads((run/'summary.json').read_text())
    if run!=source and Path(summary['source_capture']).resolve()!=source:raise ValueError('原片身份不符')
    out.mkdir(parents=True,exist_ok=False)
    images=out/'images';depths=out/'depth';images.mkdir();depths.mkdir()
    archive,_=recording_index(source)
    anchors={int(i):m for i,m in graph['poses']}
    requested=set(anchors);previous=-np.inf
    intervals=[(g['start_s'],g['end_s']) for g in route['gaps']]
    # 录像回放时的墙钟经过偏移，以真实第一对帧求相对时间。
    flags={r['frame']:r['tracking'] for r in map(json.loads,(run/'tracking.jsonl').read_text().splitlines())}
    first=archive[next(iter(flags))][0]/1000
    for n,(stamp,*_) in sorted(archive.items()):
        seconds=stamp/1000-first
        gap=any(a-.5<=seconds<=b+.5 for a,b in intervals)
        if stamp-previous>=1000/(6 if gap else 3):
            requested.add(n);previous=stamp
    if ranges:
        requested={n for n in archive if any(a<=n<=b for a,b in ranges)}
    rows=[];cv2.setNumThreads(2)
    for f,_ in recorded_frames(source,full=True,frame_ids=requested):
        if abs(f.rgb_timestamp_ms-f.depth_timestamp_ms)>40:continue
        n=int(f.frame_id);_,depth,k=registered_frame(f,640)
        name=f'{n:06d}';rgb_path=name+'.jpg'
        if not cv2.imwrite(str(images/rgb_path),f.rgb,[cv2.IMWRITE_JPEG_QUALITY,97]):raise IOError('实拍照片写入失败')
        z=np.rint(depth*1000).astype(np.uint16)
        if not cv2.imwrite(str(depths/(name+'.png')),z,[cv2.IMWRITE_PNG_COMPRESSION,2]):raise IOError('原深度写入失败')
        rows.append(dict(frame=n,image=rgb_path,depth=name+'.png',stamp_s=f.rgb_timestamp_ms/1000,
                         depth_stamp_s=f.depth_timestamp_ms/1000,pose=anchors.get(n),online_valid=flags.get(n)))
    if not ranges:
        if set(anchors)-{r['frame'] for r in rows}:raise ValueError('电脑数据包遗漏原地图机位')
        shutil.copy2(run/'final.ply',out/'seed.ply')
    atomic_json(out/'views.json',dict(capture=source.name,run=run.name,map_version=route['map_version'],
        rows=rows,native=f.calibration['color'],registered=k,gaps=intervals,first_original_s=first,
        native_source='original BGR, JPEG quality 97 for PC transfer; immutable DB3 remains on box',
        raw_rgb_count=len(archive),ranges=ranges,seconds=time.monotonic()-start))
    print(out,'views',len(rows),'anchors',len(anchors),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('source','run','out'):p.add_argument(n,type=Path)
    p.add_argument('--range',dest='ranges',nargs=2,type=int,action='append',default=[])
    a=p.parse_args();export(a.source,a.run,a.out,a.ranges)

"""85厘米固定机位的两椅收窄提示试验。连续保存同步组，不签发通行许可。"""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np


def visible_pair(depth_mm, near_mm=1500, far_mm=3000):
    """仅检查指定椅对观察深度带；默认沿用原固定场景的1.5～3米。"""
    if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value) for value in (near_mm, far_mm))
            or near_mm <= 0 or far_mm <= near_mm):
        raise ValueError('椅对观察深度带须为递增的有限正数毫米')
    x0,x1,y0,y1=175,480,225,345
    z=depth_mm[y0:y1,x0:x1]
    mask=np.uint8((z>=near_mm)&(z<=far_mm))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    large=[i for i in range(1,n) if stats[i,4]>=500 and stats[i,3]>=24]
    if len(large)!=2:
        return None
    l,r=sorted(large,key=lambda i:centers[i,0])
    gaps=[]; spans=[]
    for y,row in enumerate(labels[::2]):
        left=np.flatnonzero(row==l); right=np.flatnonzero(row==r)
        if len(left)>=4 and len(right)>=4:
            gaps.append(int(right[0]-left[-1]-1))
            spans.append([int(left[-1])+x0,2*y+y0,int(right[0])+x0,2*y+y0])
    if len(gaps)<6:return None
    middle=float(np.median(gaps))
    return {'gap_px':max(0,middle),'span_px':spans[int(np.argmin(np.abs(np.asarray(gaps)-middle)))],
            'centers_px':[[round(float(centers[i,0]+x0),2),round(float(centers[i,1]+y0),2)] for i in (l,r)]}


def run(seconds):
    import pyrealsense2 as rs
    out=Path('/home/mylin/Desktop/Eyes/spatial_check/results')/('continuous_chairs_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:4])
    out.mkdir(exist_ok=False)
    pipe=rs.pipeline(); cfg=rs.config()
    cfg.enable_device('045322072127')
    cfg.enable_stream(rs.stream.depth,640,480,rs.format.z16,15)
    cfg.enable_stream(rs.stream.color,640,480,rs.format.rgb8,15)
    hist=deque(maxlen=10); base=None; consecutive=0; warning=None; output=[];started=False
    report=dict(session=out.name,mode='silent_live_test',movement_permission=False,
                audio_onset_ns=None,onset_to_audio_ms=None,frames=output)
    print('SESSION',str(out),flush=True)
    try:
        profile=pipe.start(cfg);started=True
        scale=profile.get_device().first_depth_sensor().get_depth_scale()
        report['scale_m']=scale
        start=time.monotonic(); warm=0
        while time.monotonic()-start<seconds:
            group=pipe.wait_for_frames(2500); acquired=time.monotonic_ns()
            dep=group.get_depth_frame();rgb=group.get_color_frame()
            if not dep or not rgb:continue
            raw=np.asanyarray(dep.get_data())
            pair=visible_pair(raw*(scale*1000))
            n=len(output)
            row=dict(index=n,depth_n=dep.get_frame_number(),color_n=rgb.get_frame_number(),
                     received_ns=acquired,sdk_depth_ms=dep.get_timestamp(),sdk_color_ms=rgb.get_timestamp(),sdk_clock=str(dep.get_frame_timestamp_domain()),pair=pair)
            if base is None:
                warm+=1
                if warm>6 and pair and pair['gap_px']>=12:hist.append(pair['gap_px'])
                else:hist.clear()
                if len(hist)==hist.maxlen and np.ptp(hist)<=max(8,.20*np.median(hist)):
                    base=float(np.median(hist));report.update(baseline_gap_px=base,baseline_index=n,baseline_received_ns=acquired)
                    print('READY',n,base,flush=True)
            else:
                consecutive=consecutive+1 if pair and pair['gap_px']<=.65*base else 0
                if consecutive>=3 and warning is None:
                    warning=time.monotonic_ns();report['warning']={'frame_index':n,'issued_ns':warning,'text':'前方可见空隙变窄，先停一下'}
                    print('WARNING',n,flush=True)
            row['decision_ns']=time.monotonic_ns()
            tag=f'{n:04}'
            if not cv2.imwrite(str(out/(tag+'.png')),raw,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError('Z16 write failed')
            if not cv2.imwrite(str(out/(tag+'.jpg')),cv2.cvtColor(np.asanyarray(rgb.get_data()),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85]):raise IOError('RGB write failed')
            output.append(row)
            if warning and (time.monotonic_ns()-warning)>1_000_000_000:break
            if base is None and time.monotonic()-start>9:break
    finally:
        if started:pipe.stop()
        (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('END',out,len(output),report.get('warning'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',action='store_true');p.add_argument('--seconds',type=int,default=55,choices=range(10,61))
    args=p.parse_args()
    if args.start:run(args.seconds)
    else:print('预检通过；现场就绪后用 --start 开始。')

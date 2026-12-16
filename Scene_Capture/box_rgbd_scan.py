"""盒端短测：用项目定位器把当前参考系内的彩色深度点叠加，输出只读预览。"""
import argparse
import collections
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from navigation import Frame, LocalTracker, color_depth_map, load_capture_frame

def frames_live(bag_path=None, color_size=(640, 480), fps=6, serial=None, motion_tap=None):
    sys.path.insert(0, glob.glob('/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-*/')[0])
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    if serial is not None:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color,*color_size,rs.format.bgr8,fps)
    cfg.enable_stream(rs.stream.depth,640,480,rs.format.z16,fps)
    if bag_path is not None:
        cfg.enable_record_to_file(str(bag_path))
    if motion_tap is not None:motion_tap.prepare_usb(rs,serial)
    active = None
    try:
        active = pipe.start(cfg)
        color = active.get_stream(rs.stream.color).as_video_stream_profile()
        depth = active.get_stream(rs.stream.depth).as_video_stream_profile()
        def intr(prof):
            i=prof.intrinsics
            return {k:getattr(i,k) for k in ('width','height','fx','fy','ppx','ppy','coeffs')} | {'model':str(i.model)}
        ex=depth.get_extrinsics_to(color)
        cal=dict(color=intr(color),depth=intr(depth),depth_to_color=dict(rotation=ex.rotation,translation=ex.translation),depth_scale_m=active.get_device().first_depth_sensor().get_depth_scale(),serial=active.get_device().get_info(rs.camera_info.serial_number))
        (out/'calibration.json').write_text(json.dumps(cal))
        if motion_tap is not None:motion_tap.start(rs,active.get_device(),depth,color)
        while True:
            pair=pipe.wait_for_frames(3500)
            c=pair.get_color_frame();d=pair.get_depth_frame()
            if not c or not d:continue
            domains=[str(f.get_frame_timestamp_domain()) for f in (c,d)]
            times=[f.get_timestamp() for f in (c,d)]
            clock=[('timestamp_domain.system_time' if v=='timestamp_domain.global_time' else v) for v in domains]
            yield Frame('live_d435i',out.name,out.name,'d435i',str(c.get_frame_number()),c.get_frame_number(),d.get_frame_number(),*times,*clock,
                        np.asanyarray(c.get_data()).copy(),np.asanyarray(d.get_data()).copy(),cal),domains
    finally:
        try:
            if motion_tap is not None:motion_tap.close()
        finally:
            if active is not None:pipe.stop()

def scan(source,live,seconds):
    tracker=LocalTracker(mode='live' if live else 'offline_replay')
    voxels={};epoch=None;counts=collections.Counter(); reasons=collections.Counter()
    start=time.monotonic();first=None;max_shift=0.;peak=0;last_pose=None;last_preview=0
    with (out/'frames.jsonl').open('w') as log:
        for f,domains in source:
            now=time.time()*1000
            p=tracker.update(f,now if live else None);state=p['tracking'];counts[state]+=1
            e=p['reference_epoch']
            if e!=epoch:voxels.clear();epoch=e;last_pose=None
            ok=state=='tracking' and (not live or time.time()*1000<p['valid_until_ms'])
            if not ok:reasons[str(p.get('reason') or 'expired')]+=1
            if ok:
                T=np.array(p['T_anchor_camera']);last_pose=T
                z=color_depth_map(f)[::8,::8];y,x=np.nonzero((z>.24)&(z<4));z=z[y,x];i=f.calibration['color']
                pts=np.column_stack(((x*8-i['ppx'])*z/i['fx'],(y*8-i['ppy'])*z/i['fy'],z))@T[:3,:3].T+T[:3,3]
                rgb=f.rgb[y*8,x*8]
                voxels.update(zip(map(tuple,np.floor(pts/.025).astype(int)),map(tuple,rgb)))
                peak=max(peak,len(voxels));max_shift=max(max_shift,float(np.linalg.norm(T[:3,3])))
                if first is None and voxels:first=time.monotonic()-start
            if time.monotonic()-last_preview>.32 or first is None:
                last_preview=time.monotonic()
                board=np.zeros((360,640,3),np.uint8);board[:]=[32,29,25]
                if ok and voxels:
                    v=(np.array(list(voxels))+.5)*.025;colors=np.array(list(voxels.values()))
                    xx=(320+130*(.85*v[:,0]+.45*v[:,2])).astype(int)
                    yy=(150+120*(v[:,1]+.20*v[:,2])).astype(int)
                    mask=(xx>=0)&(xx<639)&(yy>=0)&(yy<359)
                    xx=xx[mask];yy=yy[mask];board[yy,xx]=colors[mask];board[yy+1,xx]=colors[mask]
                canvas=np.hstack([cv2.resize(f.rgb,(480,360)),board])
                cv2.putText(canvas,f'{state}   epoch {e}   voxels {len(voxels)}',(490,30),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),1)
                cv2.imwrite(str(out/'buffer.jpg'),canvas);os.replace(out/'buffer.jpg',out/'preview.jpg')
            log.write(json.dumps(dict(frame=f.frame_id,domains=domains,t=f.rgb_timestamp_ms,depth_t=f.depth_timestamp_ms,received=now,state=state,reason=p.get('reason'),fused=ok,epoch=e,points=len(voxels),pose=p.get('T_anchor_camera')))+'\n');log.flush()
            if time.monotonic()-start>=seconds:break
    if voxels:
        np.savez_compressed(out/'last_epoch.npz',xyz_m=(np.array(list(voxels))+.5)*.025,bgr=np.array(list(voxels.values()),dtype=np.uint8))
    return dict(mode='live' if live else 'replay',counts=counts,reasons=reasons,peak_voxels=peak,first_cloud_s=first,max_estimated_shift_m=max_shift,elapsed_s=time.monotonic()-start)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['live','replay']);parser.add_argument('output',type=Path);parser.add_argument('--seconds',type=int,default=20)
    a=parser.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
    capture=Path('/home/mylin/Desktop/Eyes/control_stack/data/captures/20261109_165408')
    source=frames_live() if a.mode=='live' else ((load_capture_frame(capture,n),[]) for n in range(112))
    try:result=scan(source,a.mode=='live',a.seconds)
    finally:source.close()
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


"""把最长未定位区间的原始 RGB 帧按相机时间编码，供工作人员复看画面。"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scan_session import atomic_json
from box_recorded_frames import recorded_frames,recording_index
from route_notebook import saved_route


def encode(source,frames,target,stamps,cal):
    import gi
    gi.require_version('Gst','1.0')
    from gi.repository import Gst
    Gst.init(None)
    w,h=cal['width'],cal['height']
    pipeline=Gst.parse_launch('appsrc name=input is-live=false block=true format=time '
        f'caps="video/x-raw,format=BGR,width={w},height={h},framerate=0/1" '
        '! videoconvert ! video/x-raw,format=I420 ! vp8enc deadline=1 cpu-used=5 threads=2 target-bitrate=3200000 keyframe-max-dist=30 '
        '! webmmux ! filesink name=output')
    sink=pipeline.get_by_name('output');sink.set_property('location',str(target))
    app=pipeline.get_by_name('input');bus=pipeline.get_bus();seen=[];first=stamps[frames[0]]
    ticks=[int(round((stamps[n]-first)*1e6)) for n in frames]
    last_duration=int(np.median(np.diff(ticks))) if len(ticks)>1 else 66666667
    try:
        pipeline.set_state(Gst.State.PLAYING)
        for i,(f,_) in enumerate(recorded_frames(source,full=True,frame_ids=set(frames))):
            n=int(f.frame_id)
            if n!=frames[i]:raise ValueError('原片顺序变化')
            payload=np.ascontiguousarray(f.rgb).tobytes();buf=Gst.Buffer.new_allocate(None,len(payload),None)
            buf.fill(0,payload);buf.pts=ticks[i];buf.duration=(ticks[i+1]-ticks[i]) if i+1<len(ticks) else last_duration
            if app.emit('push-buffer',buf)!=Gst.FlowReturn.OK:raise RuntimeError('原片编码失败')
            seen.append(n)
        app.emit('end-of-stream')
        event=bus.timed_pop_filtered(40*Gst.SECOND,Gst.MessageType.ERROR|Gst.MessageType.EOS)
        if event is None:raise TimeoutError('原片写入未结束')
        if event.type==Gst.MessageType.ERROR:raise RuntimeError(str(event.parse_error()[0]))
        if seen!=frames:raise ValueError('最长间隔中的真实帧没有全部写入')
    finally:pipeline.set_state(Gst.State.NULL)
    return (ticks[-1]+last_duration)*1e-9


def build(folder):
    summary=json.loads((folder/'summary.json').read_text())
    source=folder if (folder/'room_rgbd.db3').is_file() else Path(summary.get('source_capture') or '.')
    if not (source/'room_rgbd.db3').is_file():return
    route=saved_route(folder,read_only=True);gaplist=route['between_confirmed_frames']
    if not gaplist:return
    added=sorted(p['elapsed_s'] for p in route['reviewed_points']);parts=[]
    for g in gaplist:
        a,b=g['start_s'],g['end_s'];ticks=[a,*[t for t in added if a<t<b],b]
        parts.extend((u,v) for u,v in zip(ticks,ticks[1:]) if v-u>.45)
    if not parts:return
    start,end=max(parts,key=lambda v:v[1]-v[0]);base=folder/'route_review/gap_clips';base.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256((route['map_version']+'|'+str(route['supplement_version'])).encode()).hexdigest()[:16];final=base/key
    with (base/'clip.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not final.exists():
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                staged=Path(tmp)/'ready';staged.mkdir()
                index,_=recording_index(source);stamps={n:v[0] for n,v in index.items()}
                origin=route['original_start_s'];frames=[n for n in sorted(index) if start-.35<=stamps[n]/1000-origin<=end+.35]
                if len(frames)<2:return
                size=json.loads((source/'calibration.json').read_text())['color']
                elapsed=encode(source,frames,staged/'source.webm',stamps,size)
                info=dict(session=folder.name,source=source.name,map_version=route['map_version'],supplement_version=route['supplement_version'],
                    key=key,interval_s=[start,end],frames=frames,source_stamps_ms=[stamps[n] for n in frames],
                    duration_s=elapsed,bytes=(staged/'source.webm').stat().st_size,resolution=[size['width'],size['height']],
                    image_evidence_only=True)
                atomic_json(staged/'clip.json',info);staged.rename(final)
        info=json.loads((final/'clip.json').read_text());atomic_json(base/'latest.json',info)
        return info


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('record',type=Path);a=p.parse_args()
    r=build(a.record.resolve());print({k:v for k,v in r.items() if k not in ('frames','source_stamps_ms')} if r else 'no gap',flush=True)

"""固定机位空隙新增遮挡与恢复的静默实测。读原始深度，不签发通行许可。"""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid
import warnings

import cv2
import numpy as np

from candidate_display import CandidateDisplay
from continuous_chairs import visible_pair


def median_depth(arrays):
    data=np.stack(arrays).astype('float32')
    data[(data<300)|(data>8000)]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmedian(data,axis=0)


def change_metrics(current, baseline, roi):
    x0,y0,x1,y1=roi
    old=baseline[y0:y1,x0:x1]
    new=current[y0:y1,x0:x1]
    supported=np.isfinite(old)
    count=int(supported.sum())
    good=supported&(new>=300)&(new<=8000)
    nearer=good&((old-new)>300)
    total=max(count,1)
    return {'reference_pixels':count,
            'current_valid_fraction':float(good.sum()/total),
            'new_near_fraction':float(nearer.sum()/total),
            'reference_return_fraction':float((good&(abs(old-new)<180)).sum()/total)}


def run(seconds):
    import pyrealsense2 as rs
    out=Path('/home/mylin/Desktop/Eyes/spatial_check/results')/('continuous_box_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:4])
    out.mkdir(exist_ok=False)
    report={'session':out.name,'movement_permission':False,'mode':'silent_visible_gap_test','mount_height_reported_m':.85,
            'events':[],'frames':[],'duration_limit_s':seconds}
    pipe=rs.pipeline();cfg=rs.config()
    cfg.enable_device('045322072127')
    cfg.enable_stream(rs.stream.depth,640,480,rs.format.z16,15)
    cfg.enable_stream(rs.stream.color,640,480,rs.format.rgb8,15)
    buffers=deque(maxlen=10);pairs=deque(maxlen=10)
    display=CandidateDisplay();baseline=None;roi=None
    risk_count=0;clear_count=0;blocked=False;restored_at=None;started=False

    def event(kind,index,details=None):
        e={'kind':kind,'index':index,'issued_ns':time.monotonic_ns(),**(details or {})}
        report['events'].append(e)
        print(kind.upper(),index,flush=True)
        return e

    print('SESSION',out,flush=True)
    try:
        profile=pipe.start(cfg);started=True
        scale=profile.get_device().first_depth_sensor().get_depth_scale()
        report['depth_scale_m']=scale
        from capture import intrinsics_record
        report['depth_intrinsics']=intrinsics_record(profile.get_stream(rs.stream.depth))
        report['color_intrinsics']=intrinsics_record(profile.get_stream(rs.stream.color))
        begin=time.monotonic()
        while time.monotonic()-begin<seconds:
            frames=pipe.wait_for_frames(2500);now=time.monotonic_ns()
            depth=frames.get_depth_frame();color=frames.get_color_frame()
            if not depth or not color:continue
            raw=np.asanyarray(depth.get_data()).copy()
            mm=raw.astype('float32')*(scale*1000)
            pair=visible_pair(mm);index=len(report['frames'])
            row={'index':index,'received_ns':now,'depth_n':depth.get_frame_number(),
                 'rgb_n':color.get_frame_number(),'depth_ms':depth.get_timestamp(),
                 'rgb_ms':color.get_timestamp(),'depth_clock':str(depth.get_frame_timestamp_domain()),
                 'rgb_clock':str(color.get_frame_timestamp_domain()),'pair':pair}
            if baseline is None:
                if index>=6 and pair and pair['gap_px']>=20:
                    buffers.append(mm);pairs.append(pair)
                else:
                    buffers.clear();pairs.clear()
                if len(buffers)==10 and np.ptp([p['gap_px'] for p in pairs])<=max(8,.2*np.median([p['gap_px'] for p in pairs])):
                    span=pairs[-1]['span_px']
                    box=[span[0]+3,max(250,min(span[1]-15,315)),span[2]-3,465]
                    temp=median_depth(buffers)
                    x0,y0,x1,y1=box
                    fraction=float(np.isfinite(temp[y0:y1,x0:x1]).mean()) if x1>x0 else 0
                    if x1-x0>=12 and fraction>=.35:
                        baseline,roi=temp,box
                        report.update(roi_px=roi,reference_frame=index,baseline_gap_px=float(np.median([p['gap_px'] for p in pairs])))
                        np.save(out/'reference_depth_mm.npy',baseline)
                        event('reference',index)
                row['state']='建立参考'
            else:
                metrics=change_metrics(mm,baseline,roi);row.update(metrics)
                closer=metrics['new_near_fraction']
                pair_matches=bool(pair and .80*report['baseline_gap_px']<=pair['gap_px']<=1.25*report['baseline_gap_px'])
                clean=closer<.04 and metrics['reference_return_fraction']>=.75 and pair_matches
                uncertain=closer>=.06 or metrics['current_valid_fraction']<.60 or pair is None
                risk_count=risk_count+1 if closer>=.12 else 0
                clear_count=clear_count+1 if clean else 0
                visible=display.update(session=out.name,frame=index,observed_ns=now,now_ns=time.monotonic_ns(),
                    raw_state='uncertain' if uncertain else 'clear',
                    confirmed_clear=clear_count>=5,span=pair['span_px'] if pair else None)
                row['candidate']=visible
                if visible['visible'] and 'ready_frame' not in report:
                    report['ready_frame']=index
                    event('ready',index)
                if visible['withdrawn_ref']:event('withdrawn',index,{'source_ref':visible['withdrawn_ref']})
                if risk_count>=3 and not blocked:
                    blocked=True;event('blocked',index,{'text':'前方可见空隙出现新遮挡，先停一下'})
                if blocked and clear_count>=5 and visible['visible'] and restored_at is None:
                    restored_at=event('restored',index,{'text':'可见区域重新接近参考，通路待确认'})['issued_ns']
                row['state']='新增遮挡' if risk_count>=3 else ('观察候选' if visible['visible'] else '待确认')
            row['decision_ns']=time.monotonic_ns()
            tag=f'{index:04}'
            if not cv2.imwrite(str(out/(tag+'.png')),raw,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError('depth write failed')
            if not cv2.imwrite(str(out/(tag+'.jpg')),cv2.cvtColor(np.asanyarray(color.get_data()),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85]):raise IOError('RGB write failed')
            report['frames'].append(row)
            if restored_at and time.monotonic_ns()-restored_at>1_000_000_000:break
            if baseline is None and time.monotonic()-begin>12:break
    except BaseException as e:
        report['failure']=str(e)
        raise
    finally:
        if started:pipe.stop()
        (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('END',out,len(report['frames']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',action='store_true')
    p.add_argument('--seconds',type=int,choices=range(30,181),default=180)
    a=p.parse_args()
    if a.start:run(a.seconds)
    else:print('就绪后用 --start 开始本轮连续实测。')

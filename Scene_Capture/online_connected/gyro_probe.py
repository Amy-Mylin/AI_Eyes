"""仅开D435i运动模块，核对样本、时间域和标定；不启RGB或深度流。"""
import argparse
from collections import Counter
import glob
import json
from pathlib import Path
import sys
import time
import numpy as np
from gyro_prior import GyroRecorder, RecordedGyro, rotation_error_deg


def run(folder, seconds):
    sys.path.insert(0,glob.glob('/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-*/')[0])
    import pyrealsense2 as rs
    context=rs.context()
    device=next(d for d in context.query_devices() if d.get_info(rs.camera_info.serial_number)=='045322072127')
    profiles=[p for s in device.query_sensors() for p in s.get_stream_profiles()]
    def profile(kind,fmt,size):
        return next(p for p in profiles if p.stream_type()==kind and p.format()==fmt and p.fps()==15 and
                    (p.as_video_stream_profile().width(),p.as_video_stream_profile().height())==size)
    color=profile(rs.stream.color,rs.format.bgr8,(1280,720))
    depth=profile(rs.stream.depth,rs.format.z16,(640,480))
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'calibration.json').write_text(json.dumps({'serial':'045322072127'}))
    tap=GyroRecorder(folder)
    tap.start(rs,device,depth,color)
    try:
        if not tap.started:raise RuntimeError(tap.profile)
        time.sleep(seconds)
    finally:tap.close()
    archive=RecordedGyro(folder)
    rates=np.array([sample[2] for sample in archive.samples])
    times=np.array(archive.stamps)
    if len(times)<20:raise ValueError('运动样本不足')
    domain=archive.samples[len(times)//2][1]
    delta,reason=archive.between(times[5],times[18],domain)
    result=dict(samples=len(times),hz=(len(times)-1)*1000/(times[-1]-times[0]),
                domains=dict(Counter(s[1] for s in archive.samples)),
                max_dt_ms=float(np.diff(times).max()),median_rate_rad_s=np.median(rates,axis=0).tolist(),
                checked_interval_deg=rotation_error_deg(delta) if delta is not None else None,
                interval_status=reason,image_stream_starts=0)
    (folder/'probe.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);parser.add_argument('--seconds',type=int,default=6)
    args=parser.parse_args();run(args.folder,args.seconds)

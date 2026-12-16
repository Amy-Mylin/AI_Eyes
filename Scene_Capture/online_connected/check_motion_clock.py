"""盒端台架短测；仅留标定、帧号、时间与运动样本。"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from scan_session import box_rgbd_scan
from gyro_prior import GyroRecorder, RecordedGyro

def run(folder,seconds):
    busy=subprocess.run(['fuser',*map(str,Path('/dev').glob('video*'))],capture_output=True)
    if busy.returncode==0:raise RuntimeError('图像接口正在使用')
    folder=folder.resolve();folder.mkdir(parents=True,exist_ok=False)
    box_rgbd_scan.out=folder
    tap=GyroRecorder(folder)
    source=box_rgbd_scan.frames_live(None,(1280,720),15,serial='045322072127',motion_tap=tap)
    rows=[]
    try:
        for frame,domains in source:
            rows.append({'id':int(frame.frame_id),'stamp':frame.rgb_timestamp_ms,'depth_stamp':frame.depth_timestamp_ms,
                         'clock':domains[0],'depth_clock':domains[1]})
            tap.profile['rgb_clock']=domains[0]
            if (rows[-1]['stamp']-rows[0]['stamp'])/1000>=seconds:break
    finally:source.close()
    (folder/'clock-frames.json').write_text(json.dumps(rows))
    archive=RecordedGyro(folder)
    aligned=0
    angular=[]
    for before,after in zip(rows,rows[1:]):
        R,_=archive.between(before['stamp'],after['stamp'],after['clock'])
        if R is not None:
            aligned+=1
            angular.append(float(np.rad2deg(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))))
    summary={'rgb_frames':len(rows),'gyro_samples':len(archive.samples),'aligned_intervals':aligned,
             'intervals':len(rows)-1,'rgb_clocks':sorted({r['clock'] for r in rows}),'gyro_clocks':sorted({s[1] for s in archive.samples}),
             'median_interval_angle_deg':float(np.median(angular)) if angular else None,
             'pixel_data_saved':False,'motion':'未安排佩戴或移动'}
    (folder/'clock-check.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(summary,flush=True)
    if aligned<.8*(len(rows)-1):raise ValueError('不足80%的相邻彩色帧有同钟陀螺仪覆盖')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--seconds',type=int,default=10)
    a=p.parse_args();run(a.folder,a.seconds)

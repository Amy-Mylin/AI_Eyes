"""固定机位通行试验，先连续采样入内存，停止相机后保存原始四路图像。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid

import numpy as np
from PIL import Image

from capture import boot_id, intrinsics_record
from compare_depth_quality import wait_for_exposure


def capture(preview_only):
    import pyrealsense2 as rs

    root=Path('/home/mylin/Desktop/Eyes/spatial_check/results')
    out=root/('passage_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6])
    out.mkdir(exist_ok=False)
    phase={'name':'preview' if preview_only else 'passage','frames':[]}
    record={'status':'starting','boot_id':boot_id(),'phases':[phase], 'cameraStopped':False,
            'captureSourceSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'sceneFacts':{'target_gap_m':.8,'target_exit_space_m':.6,
                          'source':'用户确认已按本轮布置要求摆好，目标值及现场实测分别记录'},
            'mountHeightReferenceM':.835,'mountHeightSource':'沿用上轮实测参考，本轮未复测'}
    arrays=[]
    pipe=rs.pipeline()
    started=False
    try:
        cfg=rs.config()
        cfg.enable_device('045322072127')
        cfg.enable_stream(rs.stream.depth,640,480,rs.format.z16,15)
        cfg.enable_stream(rs.stream.color,640,480,rs.format.rgb8,15)
        for index in (1,2):
            cfg.enable_stream(rs.stream.infrared,index,640,480,rs.format.y8,15)
        profile=pipe.start(cfg)
        started=True
        record['warmup']=wait_for_exposure(pipe,rs)
        sensor=profile.get_device().first_depth_sensor()
        record['scale_m']=sensor.get_depth_scale()
        record['intrinsics']=intrinsics_record(profile.get_stream(rs.stream.depth))
        record['colorIntrinsics']=intrinsics_record(profile.get_stream(rs.stream.color))
        ex=profile.get_stream(rs.stream.depth).get_extrinsics_to(profile.get_stream(rs.stream.color))
        record['depthToColor']={'rotation':list(ex.rotation),'translation':list(ex.translation)}
        record['infraredIntrinsics']=[intrinsics_record(profile.get_stream(rs.stream.infrared,index)) for index in (1,2)]
        last_frame=None
        deadline=time.monotonic()+10
        wanted=1 if preview_only else 45
        while len(phase['frames'])<wanted:
            if time.monotonic()>deadline:
                raise TimeoutError('10秒内未收到足够不同新帧')
            group=pipe.wait_for_frames(3000)
            observed=time.monotonic_ns()
            dep,rgb=group.get_depth_frame(),group.get_color_frame()
            irs=[group.get_infrared_frame(index) for index in (1,2)]
            if not dep or not rgb or not all(irs):
                raise RuntimeError('四路图像组不完整')
            if dep.get_frame_number()==last_frame:
                continue
            last_frame=dep.get_frame_number()
            tag=f'{len(phase["frames"]):03d}'
            frame={'file':tag+'.png','rgb':tag+'_rgb.png','sdkFrame':last_frame,
                   'observedNs':observed,'sdkDepthMs':dep.get_timestamp(),
                   'sdkColorMs':rgb.get_timestamp(),'sdkDomain':str(dep.get_frame_timestamp_domain()),
                   'depthMetadata':{},'infrared':[]}
            for option_name in ('actual_exposure','gain_level','frame_laser_power'):
                key=getattr(rs.frame_metadata_value,option_name)
                if dep.supports_frame_metadata(key):
                    frame['depthMetadata'][option_name]=dep.get_frame_metadata(key)
            arrays.extend([(frame['file'],np.asanyarray(dep.get_data()).copy()),
                           (frame['rgb'],np.asanyarray(rgb.get_data()).copy())])
            for index,ir in enumerate(irs,1):
                name=f'{tag}_ir{index}.png'
                arrays.append((name,np.asanyarray(ir.get_data()).copy()))
                frame['infrared'].append({'file':name,'sdkFrame':ir.get_frame_number(),'sdkMs':ir.get_timestamp()})
            phase['frames'].append(frame)
        record['status']='completed'
    except BaseException as error:
        record['status']='failed'
        record['failure']=str(error)
        raise
    finally:
        try:
            if started:
                pipe.stop()
            record['cameraStopped']=True
        finally:
            (out/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf8')
            print(out,flush=True)
            hashes={}
            for name,array in arrays:
                Image.fromarray(array).save(out/name)
                hashes[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
            (out/'sha256.json').write_text(json.dumps(hashes,indent=2),'utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',action='store_true')
    parser.add_argument('--preview-only',action='store_true')
    args=parser.parse_args()
    if args.start:
        capture(args.preview_only)
    else:
        print('入口就绪，尚未导入设备SDK或开启相机。')

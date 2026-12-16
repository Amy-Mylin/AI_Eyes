"""验证已有运动采集，不创建实时相机对象。原生标定和时间域须从该录像自身读取。"""
import argparse
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess
import time
import tempfile
import cv2
import numpy as np
from scan_session import HERE,atomic_json,registered_frame,write_calibration
from navigation import Frame
from gyro_prior import integrate,rotation_error_deg,VisualAgreement


def prepare(bag,folder,calibration_path):
    if folder.exists():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.prepare-') as temporary:
        staging=Path(temporary)/'registered'
        prepare_frames(bag,staging,calibration_path)
        staging.rename(folder)


def prepare_frames(bag,folder,calibration_path):
    from rosbags.highlevel import AnyReader
    calibration=json.loads(calibration_path.read_text())
    projection=dict(calibration)
    for channel in ('depth','color'):
        lens=dict(calibration[channel])
        if lens['model'] in ('distortion.brown_conrady','distortion.inverse_brown_conrady') and np.array_equal(lens['coeffs'],np.zeros(5)):
            lens['model']='distortion.none'
        projection[channel]=lens
    folder.mkdir(parents=True,exist_ok=False)
    color=[];depth=[];motion=[];clocks={'color':set(),'depth':set(),'gyro':set()}
    with AnyReader([bag]) as reader:
        for con,receive_ns,data in reader.messages():
            topic=con.topic
            kind='color' if '/Color_0/' in topic else 'depth' if '/Depth_0/' in topic else 'gyro' if '/Gyro_0/' in topic else None
            if kind is None:continue
            if topic.endswith('/metadata'):
                field=reader.deserialize(data,con.msgtype)
                if field.key=='timestamp_domain':clocks[kind].add(field.value)
                continue
            if not topic.endswith('/data'):continue
            m=reader.deserialize(data,con.msgtype);stamp=m.header.stamp.sec*1000.+m.header.stamp.nanosec*1e-6
            if kind=='gyro':
                rate=m.angular_velocity;motion.append([stamp,'timestamp_domain.hardware_clock',[rate.x,rate.y,rate.z],m.header.seq])
            elif kind=='color':
                if m.encoding!='rgb8' or m.step!=m.width*3:raise ValueError('彩色编码不符')
                color.append((stamp,m.header.seq,np.ascontiguousarray(m.data.reshape(m.height,m.width,3)[:,:,::-1])))
            else:
                if m.encoding not in ('mono16','16UC1') or m.step!=m.width*2:raise ValueError('深度编码不符')
                depth.append((stamp,m.header.seq,np.frombuffer(m.data,dtype='>u2' if m.is_bigendian else '<u2').reshape(m.height,m.width).astype(np.uint16)))
    if any(v!={'Hardware Clock'} for v in clocks.values()):raise ValueError('样例的源时间域与登记不符')
    if any(b[0]<=a[0] for data in (color,depth,motion) for a,b in zip(data,data[1:])):raise ValueError('文件样本时间不单调')
    dt=np.array([d[0] for d in depth]);rows=[];used_depth=set()
    for stamp,number,bgr in color:
        idx=int(np.argmin(np.abs(dt-stamp)));dstamp,dnumber,z=depth[idx]
        if abs(dstamp-stamp)>.5 or dnumber in used_depth:continue
        used_depth.add(dnumber)
        f=Frame(bag.stem,bag.stem,'external','file-rgbd',str(number),number,dnumber,stamp,dstamp,
                'timestamp_domain.hardware_clock','timestamp_domain.hardware_clock',bgr,z,projection)
        rgb,meters,k=registered_frame(f,480)
        np.savez(folder/(str(number)+'.npz'),bgr=rgb,depth=meters)
        rows.append({'id':number,'rgb_ms':stamp,'depth_ms':dstamp,'depth_id':dnumber})
    if len(rows)<.95*len(color):raise ValueError('录像全段没有稳定的RGB/深度硬件时间对应')
    write_calibration(folder/'camera.yaml',k)
    (folder/'gyro.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in motion))
    atomic_json(folder/'file-origin.json',{'provider':'RealSense SDK public D435i sample','file':str(bag),
        'archive_sample':bag.stem,'serial':calibration['serial'],'calibration':calibration,'registered':k,
        'hardware_clock_checked':True,'rgb':len(color),'depth':len(depth),'gyro':len(motion),'pairs':rows,
        'max_rgb_depth_skew_ms':max(abs(r['rgb_ms']-r['depth_ms']) for r in rows),
        'clock_sources':{k:sorted(v) for k,v in clocks.items()},'camera_calls':0})
    print(bag.name,'pairs',len(rows),'gyro',len(motion),flush=True)


def run(folder,out,parameters,enable,hz,binary=None):
    out.mkdir(parents=True,exist_ok=False);meta=json.loads((folder/'file-origin.json').read_text())
    gyro=[json.loads(s) for s in (folder/'gyro.jsonl').read_text().splitlines()]
    R=(np.asarray(meta['imu_to_camera_rotation']) if 'imu_to_camera_rotation' in meta else
       np.asarray(meta['calibration']['depth_to_color']['rotation']).reshape(3,3,order='F'))
    agreement=VisualAgreement()
    rows=[];first=meta['pairs'][0]['rgb_ms'];slot=-1;previous=None;previous_stamp=None
    rotations=[];negative=[];count_valid=0;sent=0;start=time.monotonic()
    with (out/'backend.log').open('wb') as log,(out/'frames.jsonl').open('w') as trace:
        process=subprocess.Popen([str(Path(binary or HERE/'build/native_connected').resolve()),str(out),str(folder/'camera.yaml'),str(parameters)],
                                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                                 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2'))
        try:
            while True:
                line=process.stdout.readline()
                if not line:raise RuntimeError('定位器初始化失败')
                if line.startswith(b'{') and json.loads(line).get('ready'):break
            for packet in meta['pairs']:
                stamp=packet['rgb_ms'];bin_id=int((stamp-first)*hz/1000)
                if bin_id==slot:continue
                slot=bin_id;number=packet['id']
                with np.load(folder/(str(number)+'.npz')) as sample:
                    img=sample['bgr'];depth=sample['depth']
                delta,reason=integrate(gyro,previous_stamp,stamp,'timestamp_domain.hardware_clock',R,
                                      verified_device_clock=meta['hardware_clock_checked'])
                allowed=enable and agreement.approve(delta)
                header=struct.pack('<4I3d',0x4759524f if allowed else 0x45594553,img.shape[1],img.shape[0],number,stamp/1000,time.time(),time.monotonic())
                process.stdin.write(header)
                if allowed:process.stdin.write(struct.pack('<10d',previous_stamp/1000,*delta.ravel()))
                process.stdin.write(memoryview(img).cast('B'));process.stdin.write(memoryview(depth).cast('B'));process.stdin.flush()
                while True:
                    line=process.stdout.readline()
                    if not line:raise RuntimeError('文件回放定位器提前退出')
                    if line.startswith(b'{'):
                        row=json.loads(line)
                        if row.get('frame')==number:break
                current=np.asarray(row['pose']).reshape(4,4) if row['tracking'] else None
                used=bool(row.get('gyro_prior_used'))
                if bool(row.get('gyro_prior_available',used))!=bool(allowed) or (used and not allowed):
                    raise ValueError('盒端先验状态与送入的原始运动区间不符')
                angle=rotation_error_deg(delta) if delta is not None else None
                if previous is not None and current is not None and delta is not None and row['inliers']>=35 and angle>=1:
                    observed=previous[:3,:3].T@current[:3,:3];rotations.append(rotation_error_deg(delta.T@observed));negative.append(rotation_error_deg(delta@observed))
                error=agreement.observe(delta,previous,current,row,used)
                if row.get('relocalized'):agreement.votes.clear()
                if current is not None:previous=current;previous_stamp=stamp
                if used:sent+=1
                if delta is not None:count_valid+=1
                row.update(recorded_t=stamp/1000,original_stamp_s=stamp/1000,gyro_angle_deg=angle,gyro_reason=reason,visual_error=error,agreement=len(agreement.votes))
                trace.write(json.dumps(row)+'\n');rows.append(row)
        finally:
            process.stdin.close();process.wait(timeout=45);process.stdout.close()
    if process.returncode:raise RuntimeError('文件回放失败')
    good=[r for r in rows if r['tracking']]
    report={'name':meta['archive_sample'],'provider':meta['provider'],'serial':meta['serial'],'input_frames':len(rows),
            'source_id_hash':hashlib.sha256(json.dumps([r['frame'] for r in rows]).encode()).hexdigest(),
            'valid_poses':len(good),'gyro_samples':len(gyro),'bracketed_intervals':count_valid,'used_priors':sent,
            'checked_nonstationary_intervals':len(rotations),'median_visual_gyro_error_deg':float(np.median(rotations)) if rotations else None,
            'opposite_sign_median_error_deg':float(np.median(negative)) if negative else None,
            'median_track_ms':float(np.median([r['track_ms'] for r in rows])),'hz':hz,
            'elapsed_s':time.monotonic()-start,'mode':'file_only_no_live_device','absolute_gt':None}
    atomic_json(out/'validation.json',report);print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();cmd=parser.add_subparsers(dest='verb',required=True)
    p=cmd.add_parser('prepare');p.add_argument('file',type=Path);p.add_argument('folder',type=Path);p.add_argument('calibration',type=Path)
    p=cmd.add_parser('run');p.add_argument('folder',type=Path);p.add_argument('out',type=Path);p.add_argument('params',type=Path);p.add_argument('--gyro',action='store_true');p.add_argument('--hz',type=float,default=15);p.add_argument('--binary',type=Path)
    args=parser.parse_args()
    if args.verb=='prepare':prepare(args.file,args.folder,args.calibration)
    else:run(args.folder,args.out,args.params,args.gyro,args.hz,args.binary)

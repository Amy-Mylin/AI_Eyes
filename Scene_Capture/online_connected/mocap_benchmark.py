"""在带独立动捕真值的 TUM RGB-D 文件上回放。定位完成以后才读取真值评分。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scan_session import atomic_json,scaled_intrinsics,write_calibration


def timestamps(path):
    rows=[s.split() for s in path.read_text().splitlines() if s and not s.startswith('#')]
    return [(float(t),name) for t,name in rows]


def image_pairs(folder,hz):
    color=timestamps(folder/'rgb.txt');depth=timestamps(folder/'depth.txt')
    dstamps=np.array([t for t,_ in depth])
    choices=[]
    for n,(t,_) in enumerate(color):
        center=int(np.searchsorted(dstamps,t))
        for j in range(max(0,center-1),min(len(depth),center+2)):
            dt=abs(t-dstamps[j])
            if dt<=.020:choices.append((dt,n,j))
    matches={};used=set()
    for _,n,j in sorted(choices):
        if n not in matches and j not in used:
            matches[n]=j;used.add(j)
    packets=[];previous=-1
    for n,j in sorted(matches.items()):
        t,rgb=color[n];slot=int((t-color[0][0])*hz)
        if slot==previous:continue
        z,path=depth[j];packets.append((n+1,t,rgb,z,path));previous=slot
    return packets


def run(folder,out,binary,parameters,hz,width):
    packets=image_pairs(folder,hz);out.mkdir(parents=True,exist_ok=False)
    k=scaled_intrinsics(dict(width=640,height=480,fx=525.,fy=525.,ppx=319.5,ppy=239.5),width)
    write_calibration(out/'calibration.yaml',k)
    cv2.setNumThreads(1);start=time.monotonic()
    with (out/'backend.log').open('wb') as log,(out/'frames.jsonl').open('w') as trace:
        process=subprocess.Popen([str(binary.resolve()),str(out.resolve()),str((out/'calibration.yaml').resolve()),str(parameters.resolve())],
                                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                                 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2'))
        try:
            while True:
                line=process.stdout.readline()
                if not line:raise RuntimeError('文件定位器初始化失败')
                if line.startswith(b'{') and json.loads(line).get('ready'):break
            for number,t,rgb,z,path in packets:
                color=cv2.imread(str(folder/rgb));depth=cv2.imread(str(folder/path),cv2.IMREAD_UNCHANGED)
                if color is None or depth is None or color.shape!=(480,640,3) or depth.shape!=(480,640) or depth.dtype!=np.uint16:
                    raise ValueError('输入彩深与公开标定不符')
                size=(k['width'],k['height'])
                color=cv2.resize(color,size,interpolation=cv2.INTER_AREA)
                # 深度已配准到彩色像素，距离按该数据集存储单位换算。
                depth=cv2.resize(depth,size,interpolation=cv2.INTER_NEAREST_EXACT).astype(np.float32)/5000.
                depth[(depth<.2)|(depth>6.)]=0.
                process.stdin.write(struct.pack('<4I3d',0x45594553,*size,number,t,time.time(),time.monotonic()))
                process.stdin.write(memoryview(color).cast('B'));process.stdin.write(memoryview(depth).cast('B'));process.stdin.flush()
                while True:
                    line=process.stdout.readline()
                    if not line:raise RuntimeError('定位器退出，见 backend.log')
                    if line.startswith(b'{'):
                        record=json.loads(line)
                        if record.get('frame')==number:break
                record.update(original_stamp_s=t,rgb=rgb,depth=path,depth_stamp_s=z)
                trace.write(json.dumps(record)+'\n')
        finally:
            process.stdin.close()
            try:process.wait(timeout=75)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            process.stdout.close()
    if process.returncode:raise RuntimeError('定位器保存失败')
    atomic_json(out/'file-origin.json',{'source':folder.name,'selected':len(packets),'hz':hz,'width':width,
        'max_rgb_depth_skew_ms':max(abs(t-z)*1000. for _,t,_,z,_ in packets),
        'input_signature':hashlib.sha256(json.dumps(packets).encode()).hexdigest(),
        'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'config':parameters.read_text(),
        'elapsed_s':time.monotonic()-start,'camera_calls':0,'scale_fitted':False})


def groundtruth(folder,times):
    data=np.loadtxt(folder/'groundtruth.txt');stamps=data[:,0]
    if not np.all(np.diff(stamps)>0):raise ValueError('动捕时间不单调')
    lerp=Slerp(stamps,Rotation.from_quat(data[:,4:]))
    result={}
    for number,t in times.items():
        j=np.searchsorted(stamps,t)
        if j==0 or j==len(stamps) or stamps[j]-stamps[j-1]>.04:continue
        pose=np.eye(4);pose[:3,3]=[np.interp(t,stamps,data[:,i]) for i in (1,2,3)]
        pose[:3,:3]=lerp(t).as_matrix();result[number]=pose
    return result


def trajectory_errors(estimate,truth,times,ids):
    ids=sorted(ids,key=times.get)
    if len(ids)<3:return {'scored':len(ids)}
    predicted=np.stack([estimate[n] for n in ids]);target=np.stack([truth[n] for n in ids])
    a=predicted[:,:3,3];b=target[:,:3,3]
    u,_,vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
    sign=np.linalg.det(vt.T@u.T);R=vt.T@np.diag([1.,1.,sign])@u.T
    aligned=(a-a.mean(0))@R.T+b.mean(0)
    error=np.linalg.norm(aligned-b,axis=1)
    ticks=np.asarray([times[n] for n in ids])
    orient=Rotation.from_matrix((R@predicted[:,:3,:3]).transpose(0,2,1)@target[:,:3,:3]).magnitude()*180/np.pi
    relatives=[];angles=[]
    for i,stamp in enumerate(ticks):
        j=int(np.argmin(np.abs(ticks-(stamp+1.))))
        if abs(ticks[j]-stamp-1.)>.10:continue
        true_step=np.linalg.inv(target[i])@target[j];step=np.linalg.inv(predicted[i])@predicted[j]
        drift=np.linalg.inv(true_step)@step
        relatives.append(np.linalg.norm(drift[:3,3]));angles.append(Rotation.from_matrix(drift[:3,:3]).magnitude()*180/np.pi)
    return {'scored':len(ids),'ate_rmse_m':float(np.sqrt(np.mean(error**2))),'ate_p95_m':float(np.percentile(error,95)),
            'orientation_p50_deg':float(np.median(orient)),'rpe_1s_pairs':len(relatives),
            'rpe_1s_rmse_m':float(np.sqrt(np.mean(np.square(relatives)))) if relatives else None,
            'rpe_1s_rmse_deg':float(np.sqrt(np.mean(np.square(angles)))) if angles else None}


def score(folder,runs,save):
    records={p:[json.loads(s) for s in (p/'frames.jsonl').read_text().splitlines()] for p in runs}
    times={row['frame']:row['original_stamp_s'] for row in records[runs[0]]}
    if any([row['frame'] for row in rows]!=list(times) for rows in records.values()):raise ValueError('输入帧顺序不同')
    truth=groundtruth(folder,times)
    modes={};result={}
    for run,rows in records.items():
        valid=[r for r in rows if r['tracking']]
        online={r['frame']:np.asarray(r['pose']).reshape(4,4) for r in valid}
        graph=json.loads((run/'graph.json').read_text())
        final={int(n):np.asarray(m).reshape(4,4) for n,m in graph['poses']}
        modes[run]={'online':online,'saved_keyframes':final}
        bounds=[min(times.values()),*[r['original_stamp_s'] for r in valid],max(times.values())]
        result[run.name]=dict(selected=len(rows),tracked=len(valid),longest_unknown_s=float(max(np.diff(bounds))),
                  p95_track_ms=float(np.percentile([r['track_ms'] for r in rows],95)))
    for stream in ('online','saved_keyframes'):
        common=set(truth).intersection(*(set(values[stream]) for values in modes.values()))
        for run,values in modes.items():
            result[run.name][stream]={'own':trajectory_errors(values[stream],truth,times,set(truth)&set(values[stream])),
                                     'common':trajectory_errors(values[stream],truth,times,common)}
    atomic_json(save,{'source':folder.name,'truth':'external optical motion capture','scale_fitted':False,
                     'scores':result,'gt_associated':len(truth),'selected':len(times)})
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();cmd=p.add_subparsers(dest='verb',required=True)
    runp=cmd.add_parser('run');runp.add_argument('folder',type=Path);runp.add_argument('out',type=Path)
    runp.add_argument('binary',type=Path);runp.add_argument('parameters',type=Path);runp.add_argument('--hz',type=float,default=12.);runp.add_argument('--width',type=int,default=480)
    scorep=cmd.add_parser('score');scorep.add_argument('folder',type=Path);scorep.add_argument('save',type=Path);scorep.add_argument('runs',nargs='+',type=Path)
    a=p.parse_args()
    if a.verb=='run':run(a.folder,a.out,a.binary,a.parameters,a.hz,a.width)
    else:score(a.folder,a.runs,a.save)

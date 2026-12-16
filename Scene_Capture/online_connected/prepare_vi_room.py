"""从 TUM VI 同步双目原片计算米制视差深度，使用官方机身外参把陀螺仪转到整流光学坐标。"""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from scan_session import atomic_json,write_calibration


def frames(path):
    with path.open() as stream:return [(int(t),name) for t,name in csv.reader(line for line in stream if not line.startswith('#'))]


def prepare(data,out):
    start=time.monotonic();out.mkdir(exist_ok=False,parents=True);cv2.setNumThreads(2)
    conf=yaml.safe_load((data/'dso/camchain.yaml').read_text())
    left,right=conf['cam0'],conf['cam1'];baseline=np.asarray(right['T_cn_cnm1'])
    def camera(c):
        if c['distortion_model']!='equidistant':raise ValueError('镜头模型不符')
        fx,fy,cx,cy=c['intrinsics'];return np.float64([[fx,0,cx],[0,fy,cy],[0,0,1]])
    K0,K1=camera(left),camera(right)
    R0,R1,*_=cv2.stereoRectify(K0,None,K1,None,tuple(left['resolution']),baseline[:3,:3],baseline[:3,3],flags=cv2.CALIB_ZERO_DISPARITY)
    size=(480,360);fx=260.;u,v=(size[0]-1)/2,(size[1]-1)/2
    K=np.float64([[fx,0,u],[0,fx,v],[0,0,1]])
    maps=[cv2.fisheye.initUndistortRectifyMap(C,np.asarray(record['distortion_coeffs']),R,K,size,cv2.CV_16SC2)
          for C,record,R in [(K0,left,R0),(K1,right,R1)]]
    trans=R1@baseline[:3,3]
    if trans[0]>=0 or np.linalg.norm(trans[1:])>1e-5:raise ValueError('校正后双目基线不沿水平轴')
    pairdata=[frames(data/f'mav0/cam{i}/data.csv') for i in (0,1)]
    if [d[0] for d in pairdata[0]]!=[d[0] for d in pairdata[1]]:raise ValueError('左右原片未逐帧同钟')
    sgbm=cv2.StereoSGBM_create(0,96,5,8*25,32*25,1,24,10,40,1,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    rows=[];coverage=[];xcoords=np.arange(size[0])[None,:];ycoords=np.arange(size[1])[:,None]
    for i,((t,n0),(_,n1)) in enumerate(zip(*pairdata),1):
        images=[cv2.imread(str(data/f'mav0/cam{j}/data'/n),cv2.IMREAD_UNCHANGED) for j,n in enumerate([n0,n1])]
        if any(im is None or im.shape!=(512,512) or im.dtype!=np.uint16 for im in images):raise ValueError('公开双目原片格式不符')
        pair=[cv2.remap(im,*maps[j],cv2.INTER_LINEAR) for j,im in enumerate(images)]
        lo,hi=np.percentile(pair[0][::8,::8],[.5,99.5])
        pair=[np.rint(255*np.sqrt(np.clip((im.astype(float)-lo)/max(1.,hi-lo),0,1))).astype(np.uint8) for im in pair]
        dl=sgbm.compute(*pair).astype(np.float32)/16.
        dr=sgbm.compute(np.ascontiguousarray(pair[1][:,::-1]),np.ascontiguousarray(pair[0][:,::-1])).astype(np.float32)[:,::-1]/16.
        match_x=np.rint(xcoords-dl).astype(int)
        valid=(dl>0)&(match_x>=0)&(match_x<size[0])&(np.abs(dr[ycoords,np.clip(match_x,0,size[0]-1)]-dl)<=1.)
        depth=np.where(valid,fx*(-trans[0])/np.maximum(dl,.01),0.).astype(np.float32)
        depth[(depth<.25)|(depth>6.)]=0.
        np.savez(out/f'{i}.npz',bgr=cv2.cvtColor(pair[0],cv2.COLOR_GRAY2BGR),depth=depth)
        rows.append({'id':i,'rgb_ms':t*1e-6,'depth_ms':t*1e-6,'depth_id':i});coverage.append(float(np.count_nonzero(depth)/depth.size))
    tci=np.asarray(left['T_cam_imu']);rect=np.eye(4);rect[:3,:3]=R0;rect=rect@tci
    motion=np.loadtxt(data/'mav0/imu0/data.csv',delimiter=',')
    if np.any(np.diff(motion[:,0])<=0):raise ValueError('原始IMU时钟回退')
    with (out/'gyro.jsonl').open('w') as stream:
        for i,row in enumerate(motion):stream.write(json.dumps([row[0]*1e-6,'timestamp_domain.hardware_clock',row[1:4].tolist(),i])+'\n')
    k={'fx':fx,'fy':fx,'ppx':u,'ppy':v,'width':size[0],'height':size[1]};write_calibration(out/'camera.yaml',k)
    info=dict(provider='TUM VI, calibrated Room 1, hardware-synchronized stereo and IMU',archive_sample=data.name,
              serial='TUM-VI-room1-external',imu_to_camera_rotation=rect[:3,:3].tolist(),hardware_clock_checked=True,
              pairs=rows,gyro=len(motion),rectified_T_cam_imu=rect.tolist(),registered=k,stereo_baseline_m=-trans[0],
              depth_valid_fraction_p10_p50_p90=np.percentile(coverage,[10,50,90]).tolist(),elapsed_s=time.monotonic()-start,
              calibration=conf,clock_evidence='same stereo timestamps; dataset calibrated common IMU time; no offsets tuned',
              camera_calls=0)
    atomic_json(out/'file-origin.json',info)
    # 动捕文件仅写入评分输入；定位器接口不会读取它。
    gt=np.loadtxt(data/'mav0/mocap0/data.csv',delimiter=',')
    Twi=np.repeat(np.eye(4)[None],len(gt),axis=0);Twi[:,:3,3]=gt[:,1:4];Twi[:,:3,:3]=Rotation.from_quat(gt[:,[5,6,7,4]]).as_matrix()
    Twc=Twi@np.linalg.inv(rect)
    np.savetxt(out/'groundtruth.txt',np.column_stack((gt[:,0]*1e-9,Twc[:,:3,3],Rotation.from_matrix(Twc[:,:3,:3]).as_quat())),fmt='%.12f')
    print('pairs',len(rows),'gyro',len(motion),'depth',info['depth_valid_fraction_p10_p50_p90'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();prepare(a.dataset,a.out)

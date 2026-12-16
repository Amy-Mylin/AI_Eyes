"""D435i角速度的同钟短时旋转先验。行走位移继续由视觉和深度估计。"""
from bisect import bisect_left, bisect_right
from collections import deque
import json
import math
from pathlib import Path
import threading
import subprocess

import cv2
import numpy as np


def rotation_error_deg(rotation):
    return math.degrees(math.acos(float(np.clip((np.trace(rotation)-1.)/2.,-1.,1.))))


def integrate(samples, begin, end, clock, depth_to_color, *, verified_device_clock=False):
    """按彩色时间边界对角速度插值，使用梯形法逐小段复合旋转。时间单位ms。"""
    if clock not in ('timestamp_domain.global_time','timestamp_domain.system_time') and not (
            verified_device_clock and clock=='timestamp_domain.hardware_clock'):
        return None,'未确认共同时间域'
    if begin is None or not 0 < end-begin <= 350:
        return None,'缺少相邻可靠机位'
    if not samples:return None,'无陀螺仪样本'
    stamps=[s[0] for s in samples]
    left=max(0,bisect_right(stamps,begin)-1)
    right=min(len(stamps),bisect_left(stamps,end)+1)
    window=samples[left:right]
    if len(window)<2 or window[0][0]>begin or window[-1][0]<end:
        return None,'样本未夹住两帧'
    if any(s[1]!=clock for s in window):
        return None,'陀螺仪与彩色时间域不符'
    times=np.asarray([s[0] for s in window],dtype=float)
    if np.any(np.diff(times)<=0) or np.max(np.diff(times))>25:
        return None,'陀螺仪中间断流'
    rates=np.asarray([s[2] for s in window],dtype=float)
    if not np.isfinite(rates).all() or np.max(np.linalg.norm(rates,axis=1))>17:
        return None,'角速度超出可用范围'
    ticks=np.r_[begin,times[(times>begin)&(times<end)],end]
    rate=np.column_stack([np.interp(ticks,times,rates[:,i]) for i in range(3)]) @ depth_to_color.T
    rotation=np.eye(3)
    for omega,dt in zip((rate[:-1]+rate[1:])*.5,np.diff(ticks)*.001):
        rotation=rotation@cv2.Rodrigues(omega*dt)[0]
    return rotation,'已积分'


class GyroRecorder:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.profile={'state':'未启动','sample_unit':'rad/s'}
        self.sensor=None
        self.opened=False
        self.started=False
        self.stream=None
        self.saved_global_time=None
        self.samples=deque(maxlen=800)
        self.lock=threading.Lock()
        self.count=0
        self.io_failure=None
        self.depth_to_color=np.eye(3)
        self.external=None
        self.external_thread=None
        self.external_tried=False
        self.external_log=None
        self.first_external=threading.Event()

    def prepare_usb(self,rs,serial):
        """原生SDK没有HID流时，先用普通用户独立打开运动接口，再开原有V4L图像流。"""
        context=rs.context()
        devices=[d for d in context.query_devices() if d.get_info(rs.camera_info.serial_number)==serial]
        if len(devices)!=1:return
        if any(p.stream_type()==rs.stream.gyro for sensor in devices[0].query_sensors() for p in sensor.get_stream_profiles()):return
        self.external_tried=True
        try:
            self.external_log=(self.folder/'gyro-usb.log').open('w')
            helper=Path(__file__).parent/'build/usb_gyro'
            self.external=subprocess.Popen([str(helper),serial,'280'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                           stderr=self.external_log,text=True,bufsize=1)
            self.stream=(self.folder/'gyro.jsonl').open('x',encoding='utf8',buffering=65536)
            def receive():
                try:
                    header=json.loads(self.external.stdout.readline())
                    if header.get('serial')!=serial:raise ValueError('运动传感器序列号不符')
                    transform=np.asarray(header['rotation_column_major']).reshape(3,3,order='F')
                    if not np.allclose(transform.T@transform,np.eye(3),atol=1e-3) or np.linalg.det(transform)<.999:
                        raise ValueError('运动后端旋转标定无效')
                    self.depth_to_color=transform
                    self.profile.update(serial=serial,gyro_hz=header['hz'],session=self.folder.name,
                                        depth_to_color=transform.tolist(),backend='private_rsusb_motion_only',
                                        axes='D435i SDK angular velocity in depth optical convention')
                    for line in self.external.stdout:
                        sample=json.loads(line)
                        self._store(sample)
                        self.first_external.set()
                except Exception as error:
                    self.io_failure=str(error)
                finally:self.first_external.set()
            self.external_thread=threading.Thread(target=receive,name='gyro-usb-reader',daemon=True)
            self.external_thread.start()
            if not self.first_external.wait(8) or not self.count:
                raise RuntimeError('运动后端未返回样本；详见 gyro-usb.log')
            self.profile['state']='recording'
        except (OSError,ValueError,RuntimeError) as error:
            self.profile.update(state='unavailable',reason=str(error))
            self.close()

    def start(self,rs,device,depth,color):
        if self.external_tried:
            actual=np.asarray(depth.get_extrinsics_to(color).rotation).reshape(3,3,order='F')
            if self.count and (self.profile['serial']!=device.get_info(rs.camera_info.serial_number) or
                               not np.allclose(actual,self.depth_to_color,atol=1e-5)):
                self.io_failure='彩深与运动后端设备标定不一致'
            self._save()
            return
        try:
            options=[(s,p) for s in device.query_sensors() for p in s.get_stream_profiles()
                     if p.stream_type()==rs.stream.gyro and p.format()==rs.format.motion_xyz32f]
            if not options:raise ValueError('设备未提供陀螺仪流')
            self.sensor,profile=min(options,key=lambda pair:abs(pair[1].fps()-200))
            transform=np.array(depth.get_extrinsics_to(color).rotation).reshape(3,3,order='F')
            if not np.isfinite(transform).all() or not np.allclose(transform.T@transform,np.eye(3),atol=1e-3) or np.linalg.det(transform)<.999:
                raise ValueError('深度到彩色旋转标定无效')
            self.depth_to_color=transform
            self.profile.update(serial=device.get_info(rs.camera_info.serial_number),gyro_hz=profile.fps(),
                                session=self.folder.name,depth_to_color=transform.tolist(),
                                gyro_to_depth_sdk=list(profile.get_extrinsics_to(depth).rotation),
                                axes='D435i SDK angular velocity in depth optical convention')
            if self.sensor.supports(rs.option.global_time_enabled):
                self.saved_global_time=(rs.option.global_time_enabled,self.sensor.get_option(rs.option.global_time_enabled))
                if not self.saved_global_time[1]:self.sensor.set_option(rs.option.global_time_enabled,1.)
            self.stream=(self.folder/'gyro.jsonl').open('x',encoding='utf-8',buffering=65536)
            self.sensor.open(profile)
            self.opened=True
            self.sensor.start(self._receive)
            self.started=True
            self.profile['state']='recording'
        except Exception as error:
            self.profile.update(state='unavailable',reason=str(error))
            self.close()
        self._save()

    def _receive(self,frame):
        try:
            rate=frame.as_motion_frame().get_motion_data()
            sample=(float(frame.get_timestamp()),str(frame.get_frame_timestamp_domain()),
                    (rate.x,rate.y,rate.z),int(frame.get_frame_number()))
            self._store(sample)
        except Exception as error:
            self.io_failure=str(error)

    def _store(self,sample):
        if not all(math.isfinite(v) for v in (sample[0],*sample[2])):return
        with self.lock:
            if self.samples and self.samples[-1][0]>=sample[0]:
                self.samples.clear()
                self.profile['clock_resets']=self.profile.get('clock_resets',0)+1
            self.samples.append(sample)
            self.stream.write(json.dumps(sample,separators=(',',':'))+'\n')
            self.count+=1
            if self.count%200==0:self.stream.flush()

    def between(self,begin,end,clock):
        if self.io_failure:return None,'陀螺仪留存失败'
        with self.lock:samples=list(self.samples)
        return integrate(samples,begin,end,clock,self.depth_to_color)

    def _save(self):
        self.profile['samples']=self.count
        if self.io_failure:self.profile['write_error']=self.io_failure
        (self.folder/'gyro-profile.json').write_text(json.dumps(self.profile,ensure_ascii=False,indent=2),encoding='utf-8')

    def close(self):
        try:
            if self.external is not None:
                self.external.stdin.close()
                try:self.external.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.external.kill();self.external.wait()
                if self.external_thread:self.external_thread.join(timeout=4)
                self.external.stdout.close()
                self.external=None
            if self.external_log:self.external_log.close();self.external_log=None
            if self.started:self.sensor.stop()
        finally:
            self.started=False
            if self.opened:self.sensor.close()
            self.opened=False
            if self.saved_global_time and not self.saved_global_time[1]:
                self.sensor.set_option(*self.saved_global_time)
            self.saved_global_time=None
            if self.stream:self.stream.close()
            self.stream=None
            if self.profile['state']=='recording':self.profile['state']='saved'
            self._save()


class RecordedGyro:
    def __init__(self, folder):
        self.profile=json.loads((folder/'gyro-profile.json').read_text())
        calibration=json.loads((folder/'calibration.json').read_text())
        if self.profile.get('state')!='saved' or self.profile.get('session')!=folder.name or self.profile.get('serial')!=calibration.get('serial') or self.profile.get('write_error'):
            raise ValueError('陀螺仪数据与录像不符或留存不完整')
        self.samples=[json.loads(line) for line in (folder/'gyro.jsonl').read_text().splitlines()]
        self.stamps=[s[0] for s in self.samples]
        if len(self.samples)!=self.profile['samples'] or any(b<=a for a,b in zip(self.stamps,self.stamps[1:])):
            raise ValueError('陀螺仪样本缺失或时间不单调')
        self.rotation=np.array(self.profile['depth_to_color'])

    def between(self,begin,end,clock):
        index=max(0,bisect_left(self.stamps,end-400)-1)
        return integrate(self.samples[index:bisect_right(self.stamps,end)+1],begin,end,clock,self.rotation)


class VisualAgreement:
    """用有视觉内点的实际转动校对方向。静止、持续失跟均不能自行启用先验。"""
    def __init__(self):
        self.votes=deque(maxlen=12)

    def approve(self,rotation):
        return rotation is not None and 1.0<=rotation_error_deg(rotation)<=65 and len(self.votes)>=6 and sum(self.votes)>=.83*len(self.votes)

    def observe(self,delta,previous,current,row,used=False):
        if delta is None or previous is None or current is None or row.get('relocalized') or row['inliers']<35:return None
        angle=rotation_error_deg(delta)
        if not 1.0<=angle<=65:return None
        observed=previous[:3,:3].T@current[:3,:3]
        error=rotation_error_deg(delta.T@observed)
        agreed=error<=max(.9,.35*angle) and error<rotation_error_deg(observed)
        if not agreed:self.votes.clear()
        # 已由先验参与的匹配不能替自己的时间和方向校准投票。
        elif not used:self.votes.append(True)
        return error

"""D435i同源彩深输入。构造与预检不取流，start只由显式验收操作调用。"""
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np


SDK=Path('/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-2.58.1.10581')


class CameraSource:
    def __init__(self, serial='045322072127'):
        self.serial=serial
        self.frames=queue.Queue(maxsize=1)
        self.stop_event=threading.Event()
        self.thread=None
        self.pipe=None
        self.error=None
        self.calibration=None

    def start(self):
        sys.path.insert(0,str(SDK))
        import pyrealsense2 as rs
        self.rs=rs
        context=rs.context()
        device=next((d for d in context.query_devices() if d.get_info(rs.camera_info.serial_number)==self.serial),None)
        if device is None:raise RuntimeError('未找到已知D435i')
        for sensor in device.query_sensors():
            if sensor.supports(rs.option.global_time_enabled):sensor.set_option(rs.option.global_time_enabled,1)
        pipe,config=rs.pipeline(context),rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.depth,640,480,rs.format.z16,15)
        config.enable_stream(rs.stream.color,640,480,rs.format.rgb8,15)
        profile=pipe.start(config)
        self.pipe=pipe
        try:
            def intr(stream):
                p=stream.as_video_stream_profile().get_intrinsics()
                if any(abs(x)>1e-9 for x in p.coeffs):
                    raise RuntimeError('当前投影需已核零畸变模式')
                return dict(width=p.width,height=p.height,fx=p.fx,fy=p.fy,cx=p.ppx,cy=p.ppy)
            depth=profile.get_stream(rs.stream.depth);color=profile.get_stream(rs.stream.color)
            extr=depth.get_extrinsics_to(color)
            self.scale=profile.get_device().first_depth_sensor().get_depth_scale()
            self.calibration=dict(depth=intr(depth),color=intr(color),
                depth_to_color=dict(rotation=list(extr.rotation),translation=list(extr.translation)),
                depth_scale_m=self.scale,serial=self.serial)
        except BaseException:
            pipe.stop();self.pipe=None
            raise
        self.thread=threading.Thread(target=self._capture,daemon=True)
        self.thread.start()

    def _capture(self):
        last=-1
        try:
            while not self.stop_event.is_set():
                try:
                    frames=self.pipe.wait_for_frames(2000)
                except RuntimeError as exc:
                    if self.stop_event.is_set():break
                    if 'Frame didn' in str(exc):
                        self.error='等待有效彩深帧，当前无法判断'
                        continue
                    raise
                depth,color=frames.get_depth_frame(),frames.get_color_frame()
                if not depth or not color:continue
                now=time.monotonic_ns();wall=time.time_ns()
                frame_number=depth.get_frame_number()
                if frame_number<=last:continue
                last=frame_number
                dt,ct=depth.get_timestamp(),color.get_timestamp()
                domains=(str(depth.get_frame_timestamp_domain()),str(color.get_frame_timestamp_domain()))
                if domains[0]!=domains[1] or 'global_time' not in domains[0]:
                    self.error='彩深时钟尚未形成同域global_time'
                    continue
                age_ms=wall/1e6-dt
                if abs(dt-ct)>40 or not -20<=age_ms<500:
                    self.error='彩深时间差或帧龄无效'
                    continue
                stamp=min(now,now-round(age_ms*1e6))
                item=dict(raw=np.asanyarray(depth.get_data()).copy(),
                    rgb=np.asanyarray(color.get_data()).copy(),observed_ns=stamp,
                    depth_frame=frame_number,color_frame=color.get_frame_number(),
                    depth_timestamp_ms=dt,color_timestamp_ms=ct,clock=domains[0])
                self.error=None
                if self.frames.full():
                    try:self.frames.get_nowait()
                    except queue.Empty:pass
                self.frames.put_nowait(item)
        except Exception as exc:
            if not self.stop_event.is_set():self.error=f'取流退出：{exc}'

    def close(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=2.2)
        if self.pipe:self.pipe.stop();self.pipe=None

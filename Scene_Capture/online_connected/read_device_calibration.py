"""读取指定D435i的SDK标定，不启动图像流。"""
import argparse
import glob
import json
from pathlib import Path
import sys

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--serial',default='045322072127')
options=parser.parse_args()
sys.path.insert(0,glob.glob('/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-*/')[0])
import pyrealsense2 as rs
device=next(item for item in rs.context().query_devices() if item.get_info(rs.camera_info.serial_number)==options.serial)
profiles=[profile for sensor in device.query_sensors() for profile in sensor.get_stream_profiles()]
def select(kind,format):
    for profile in profiles:
        if profile.stream_type()!=kind or profile.format()!=format or profile.fps()!=15:
            continue
        video=profile.as_video_stream_profile()
        if (video.width(),video.height())==(640,480):
            return video
    raise ValueError('SDK没有对应的640x480/15配置')
def intrinsics(profile):
    value=profile.get_intrinsics()
    return {key:getattr(value,key) for key in ('width','height','fx','fy','ppx','ppy','coeffs')}|{'model':str(value.model)}
depth=select(rs.stream.depth,rs.format.z16)
color=select(rs.stream.color,rs.format.rgb8)
extrinsic=depth.get_extrinsics_to(color)
result=dict(serial=options.serial,color=intrinsics(color),depth=intrinsics(depth),
            depth_scale_m=device.first_depth_sensor().get_depth_scale(),
            depth_to_color=dict(rotation=extrinsic.rotation,translation=extrinsic.translation),
            camera_stream_starts=0,source='当前设备SDK只读标定查询')
options.output.parent.mkdir(parents=True,exist_ok=True)
options.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False))

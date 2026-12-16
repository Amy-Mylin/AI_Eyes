"""为原速对照预读无损压缩的真实相机帧。采集与显示时延仍按各自来源记录。"""
import ctypes
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np


class Codec:
    def __init__(self):
        self.lib=ctypes.CDLL('liblz4.so.1')
        self.lib.LZ4_compressBound.argtypes=[ctypes.c_int]
        self.lib.LZ4_compress_default.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
        self.lib.LZ4_decompress_safe.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]

    def compress(self,raw):
        limit=self.lib.LZ4_compressBound(len(raw));buf=ctypes.create_string_buffer(limit)
        n=self.lib.LZ4_compress_default(raw,buf,len(raw),limit)
        if n<=0:raise IOError('原始帧压缩失败')
        return buf.raw[:n]

    def decompress(self,data,length):
        buf=ctypes.create_string_buffer(length)
        n=self.lib.LZ4_decompress_safe(data,buf,len(data),length)
        if n!=length:raise IOError('录像复查缓存损坏')
        return buf


def fingerprint(source):
    db=(source/'room_rgbd.db3').stat()
    return dict(source=source.name,bytes=db.st_size,mtime_ns=db.st_mtime_ns,
                calibration_sha256=hashlib.sha256((source/'calibration.json').read_bytes()).hexdigest())


def pack(source,out,width=None):
    import cv2
    from scan_session import atomic_json,scaled_intrinsics
    from box_recorded_frames import recorded_frames
    out.mkdir(exist_ok=False,parents=True);codec=Codec();rows=[];start=time.monotonic()
    with (out/'native.lz4').open('wb') as blob:
        for frame,meta in recorded_frames(source,full=True,with_clock=True):
            color=frame.rgb
            if width:
                small=scaled_intrinsics(frame.calibration['color'],width)
                color=cv2.resize(color,(small['width'],small['height']),interpolation=cv2.INTER_AREA)
            raw=color.tobytes()+frame.depth.tobytes();data=codec.compress(raw)
            if codec.decompress(data,len(raw)).raw!=raw:raise IOError('无损回读不一致')
            offset=blob.tell();blob.write(data)
            rows.append(dict(rgb=frame.rgb_frame_id,depth=frame.depth_frame_id,offset=offset,bytes=len(data),
                        unpacked=len(raw),crc32=zlib.crc32(raw),meta=meta))
    atomic_json(out/'index.json',dict(recording=fingerprint(source),rows=rows,
                pack_s=time.monotonic()-start,bytes=(out/'native.lz4').stat().st_size,all_frames_roundtrip_exact=True,
                tracking_width=width,stored_color=small if width else frame.calibration['color']))


class CachedFrames:
    def __init__(self,source,cache,output,width):
        from scan_session import atomic_json
        self.source=source;self.index=json.loads((cache/'index.json').read_text())
        if fingerprint(source)!=self.index['recording']:raise ValueError('预读缓存与当前原录像身份不符')
        self.calibration=json.loads((source/'calibration.json').read_text())
        reduced=self.index.get('tracking_width')
        if reduced:
            if width!=reduced:raise ValueError('预缩放缓存与本轮定位分辨率不符')
            self.calibration=dict(self.calibration,color=self.index['stored_color'])
        available=int(next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')).split()[1])*1024
        size=(cache/'native.lz4').stat().st_size
        if self.index['bytes']!=size or available-size<3*1024**3:raise RuntimeError('完整预读空间不足或归档不完整')
        start=time.monotonic();self.blob=(cache/'native.lz4').read_bytes();self.codec=Codec()
        atomic_json(output/'preload.json',dict(bytes=size,seconds=time.monotonic()-start,physical_camera=False,
                  frames=len(self.index['rows']),source=source.name,lossless_full_native=not reduced,
                  pre_resized_color_width=reduced,raw_depth_unchanged=True))

    def __iter__(self):
        from navigation import Frame
        color=self.calibration['color'];depth=self.calibration['depth'];rgb_bytes=color['width']*color['height']*3
        for row in self.index['rows']:
            off=row['offset'];size=row['bytes'];meta=row['meta']
            raw=self.codec.decompress(self.blob[off:off+size],row['unpacked'])
            if zlib.crc32(raw)!=row['crc32']:raise IOError('原始像素校验失败')
            rgb=np.frombuffer(raw,np.uint8,count=rgb_bytes).reshape(color['height'],color['width'],3)
            z=np.frombuffer(raw,'<u2',offset=rgb_bytes).reshape(depth['height'],depth['width'])
            n=row['rgb']
            yield Frame(self.source.name,'file-only','paced-replay','recorded-rgbd',str(n),n,row['depth'],
                meta['original_rgb_ms'],meta['original_depth_ms'],meta['gyro_rgb_clock'],meta['depth_clock'],
                rgb,z,self.calibration),meta

    def close(self):
        self.blob=b''


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--width',type=int)
    a=p.parse_args();pack(a.source.resolve(),a.output.resolve(),a.width)

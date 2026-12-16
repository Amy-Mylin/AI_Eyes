"""新 SDK 路径的短时深度流核验；共享设备释放后才运行。"""

import argparse
import json
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--serial', default='045322072127', help='本轮目标 D435i 序列号')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('结果文件已存在，不覆盖')
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
    started = False
    result = {'schema': 'd435i-sdk-depth-smoke.v1', 'requested': '640x480 Z16 15fps',
              'serial_requested': args.serial,
              'status': 'failed', 'frames': [], 'sdk_path': rs.__file__}
    try:
        profile = pipeline.start(config)
        started = True
        device = profile.get_device()
        result['serial'] = device.get_info(rs.camera_info.serial_number)
        result['depth_scale_m'] = device.first_depth_sensor().get_depth_scale()
        for _ in range(5):
            frames = pipeline.wait_for_frames(timeout_ms=3000)
            depth = frames.get_depth_frame()
            if not depth:
                raise RuntimeError('未收到深度帧')
            pixels = np.asanyarray(depth.get_data())
            if pixels.shape != (480, 640) or pixels.dtype != np.uint16:
                raise RuntimeError('深度帧格式或尺寸不符')
            result['frames'].append({'number': depth.get_frame_number(),
                                     'host_monotonic_ns': time.monotonic_ns(),
                                     'nonzero_pixels': int(np.count_nonzero(pixels))})
        if any(b['number'] <= a['number'] for a, b in zip(result['frames'], result['frames'][1:])):
            raise RuntimeError('帧序号未递增')
        result['status'] = 'passed'
    except Exception as error:
        result['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if started:
            pipeline.stop()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

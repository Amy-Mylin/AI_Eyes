"""复核真实既有数据的输入有效性，输出小型摘要；不启动设备。"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

try:
    from .input import DoorDepthReplay, SceneCaptureReplay, optical_to_nominal_left_up_forward
except ImportError:
    from input import DoorDepthReplay, SceneCaptureReplay, optical_to_nominal_left_up_forward


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_hash(folder: Path, patterns: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for pattern in patterns:
        for path in sorted(folder.glob(pattern)):
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(bytes.fromhex(file_hash(path)))
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--door-depth')
    p.add_argument('--dynamic', help='Scene_Capture 动态批次目录')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    rows = list(SceneCaptureReplay(a.scene))
    first = rows[0]
    valid = np.argwhere((first.depth_z16 > 0) & (first.depth_z16 < 65535))
    y, x = valid[len(valid) // 2]
    optical = first.depth_pixel_to_optical_m(int(x), int(y))
    summary = {'scene_folder': a.scene, 'frames': len(rows),
        'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__,
                    'opencv': cv2.__version__},
        'temporal_valid': sum(r.meta['validity']['temporal'] for r in rows),
        'depth_valid': sum(r.meta['validity']['depth'] for r in rows),
        'cross_pixel_valid': sum(r.meta['validity']['cross_pixel'] for r in rows),
        'pair_error_ms_min_max': [min(r.meta['pair_error_ms'] for r in rows),
                                  max(r.meta['pair_error_ms'] for r in rows)],
        'reasons': dict(Counter(reason for r in rows for reason in r.meta['validity']['reasons'])),
        'example_depth_pixel_xy': [int(x), int(y)], 'example_optical_right_down_forward_m': optical,
        'example_nominal_left_up_forward_m': optical_to_nominal_left_up_forward(optical),
        'imu_present_frames': sum(bool(r.meta['imu']) for r in rows)}
    scene = Path(a.scene)
    summary['source_hashes'] = {
        'scene_capture_json_sha256': file_hash(scene / 'capture.json'),
        'scene_rgb_depth_png_bundle_sha256': bundle_hash(scene, ('rgb/*.png', 'depth/*.png'))}
    if a.door_depth:
        door = list(DoorDepthReplay(a.door_depth))
        summary['door'] = {'frames': len(door), 'raw_rgb_frames': sum(r.rgb_bgr is not None for r in door),
            'temporal_valid': sum(r.meta['validity']['temporal'] for r in door),
            'cross_pixel_valid': sum(r.meta['validity']['cross_pixel'] for r in door),
            'scale_provenance': door[0].meta['calibration']['scale_provenance']}
        base = Path(a.door_depth).parent
        script = base / 'original_capture.py'
        summary['source_hashes']['door_original_capture_py_sha256'] = file_hash(script)
        summary['door_batches'] = {}
        for folder in sorted(p for p in base.iterdir() if p.is_dir() and (p / 'result.json').exists()):
            packets = list(DoorDepthReplay(folder))
            source_report = json.loads((folder / 'result.json').read_text(encoding='utf8'))
            summary['door_batches'][folder.name] = {
                'saved_depth_frames': len(packets),
                'original_report_paired_frames': source_report['summary']['paired'],
                'depth_data_valid': sum(p.meta['validity']['depth'] for p in packets),
                'temporal_valid': sum(p.meta['validity']['temporal'] for p in packets),
                'raw_rgb_frames': sum(p.rgb_bgr is not None for p in packets),
                'cross_pixel_valid': sum(p.meta['validity']['cross_pixel'] for p in packets)}
            summary['source_hashes'][folder.name] = {
                'result_json_sha256': file_hash(folder / 'result.json'),
                'depth_log_sha256': file_hash(folder / 'depth.log'),
                'saved_depth_pair_bundle_sha256': bundle_hash(folder, ('depth-*.png', 'pair-*.jpg'))}
    if a.dynamic:
        count = temporal = aligned = 0
        reasons = Counter()
        for packet in SceneCaptureReplay(a.dynamic):
            count += 1
            temporal += bool(packet.meta['validity']['temporal'])
            aligned += packet.meta['coordinate']['depth'] == 'aligned_color_pixel'
            reasons.update(packet.meta['validity']['reasons'])
        summary['dynamic'] = {'folder': a.dynamic, 'frames': count,
                              'temporal_valid': temporal, 'aligned_color_pixel': aligned,
                              'reasons': dict(reasons)}
        summary['source_hashes']['dynamic_result_json_sha256'] = file_hash(Path(a.dynamic) / 'result.json')
    Path(a.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(a.output)


if __name__ == '__main__':
    main()

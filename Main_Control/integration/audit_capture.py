"""只读核验移动 RGB-D 记录；缺安装姿态时不产生通行结论。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def finite_positive(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def audit(capture_path):
    capture_path = Path(capture_path).resolve()
    root = capture_path.parent
    manifest = json.loads(capture_path.read_text(encoding='utf-8'))
    samples = manifest['samples']
    intr = manifest['depth']
    scale = manifest['depth_scale_m']
    if not samples or not finite_positive(scale):
        raise ValueError('采集帧或深度尺度缺失')
    for key in ('width', 'height', 'fx', 'fy', 'ppx', 'ppy'):
        if not finite_positive(intr[key]):
            raise ValueError(f'深度内参 {key} 无效')
    if intr['model'] not in ('distortion.none', 'distortion.brown_conrady') or any(intr['coeffs']):
        raise ValueError('深度流畸变模型尚不能按针孔模型读取')
    previous = None
    rows = []
    for sample in samples:
        sid = sample['id']
        depth_path = root / 'depth' / f'{sid}.png'
        rgb_path = root / 'rgb' / f'{sid}.png'
        if not depth_path.is_file() or not rgb_path.is_file():
            raise ValueError(f'{sid} 缺原始 RGB 或深度文件')
        if sample['depth_clock'] != sample['rgb_clock']:
            raise ValueError(f'{sid} 两路时间域不一致')
        timestamp = sample['depth_timestamp_ms']
        frame_number = sample['depth_frame']
        if previous and (timestamp <= previous[0] or frame_number <= previous[1]):
            raise ValueError(f'{sid} 深度采集时间或帧号未递增')
        previous = timestamp, frame_number
        with Image.open(depth_path) as image:
            raw = np.asarray(image)
            if image.format != 'PNG' or image.size != (intr['width'], intr['height']) or raw.dtype != np.uint16:
                raise ValueError(f'{sid} 不是当前内参对应的原始 Z16 PNG')
        with Image.open(rgb_path) as image:
            if image.format != 'PNG' or image.size != (manifest['color']['width'], manifest['color']['height']):
                raise ValueError(f'{sid} RGB 文件与采集内参不符')
        valid = raw > 0
        center = raw[intr['height'] // 3:intr['height'] * 2 // 3,
                     intr['width'] // 3:intr['width'] * 2 // 3]
        center = center[center > 0]
        rows.append({
            'sample_id': sid,
            'depth_frame_number': frame_number,
            'rgb_frame_number': sample['rgb_frame'],
            'capture_timestamp_ms': timestamp,
            'capture_time_domain': sample['depth_clock'],
            'rgb_depth_delta_ms': round(sample['rgb_timestamp_ms'] - timestamp, 3),
            'valid_depth_fraction': round(float(valid.mean()), 6),
            'center_valid_depth_median_m': round(float(np.median(center)) * scale, 4) if center.size else None,
            'depth_file': str(depth_path),
            'rgb_file': str(rgb_path),
        })
    return {
        'schema': 'integration-capture-audit.v1',
        'evidence': 'real_recorded_rgbd',
        'source_manifest': str(capture_path),
        'source_session': root.name,
        'sample_count': len(rows),
        'depth_scale_m_per_unit': scale,
        'depth_intrinsics': intr,
        'depth_to_color': manifest.get('depth_to_color'),
        'timestamp_domain': rows[0]['capture_time_domain'],
        'spatial_status': 'unknown',
        'spatial_reason': '记录无已核验相机到地面变换、人体档案和行进方向；中央原始深度统计不能给出可走结论',
        'position_status': 'unavailable',
        'position_reason': '此审计未运行顺序位姿估计；COLMAP 轨迹尺度不能作为实时米制定位',
        'samples': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.capture)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f"已核 {result['sample_count']} 组真实 RGB-D；空间和定位保持未知")


if __name__ == '__main__':
    main()

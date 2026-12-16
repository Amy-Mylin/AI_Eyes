"""用指定地面区域的真实深度拟合固定机位姿态，供空间检查读取。"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from check import validate_intrinsics, positive


def fit_floor(depth_file, intr, scale, roi, measured_height_m, seed=7):
    """ROI 仅指定候选地面；是否为可用地面由点云一致性和量具高度决定。"""
    positive(scale, '深度单位')
    positive(measured_height_m, '量具安装高度')
    with Image.open(depth_file) as image:
        if image.format != 'PNG' or image.mode not in ('I', 'I;16'):
            raise ValueError('需要原始单通道 Z16 PNG')
        if image.size != (intr['width'], intr['height']):
            raise ValueError('地面帧与内参分辨率不符')
        pixels = np.asarray(image)
        if pixels.min() < 0 or pixels.max() > 65535:
            raise ValueError('深度像素超出 Z16')
        depth = pixels.astype(np.uint16)
    validate_intrinsics(intr, depth.shape[1], depth.shape[0])
    x0, y0, x1, y1 = [int(roi[k]) for k in ('x0', 'y0', 'x1', 'y1')]
    if not (0 <= x0 < x1 <= intr['width'] and 0 <= y0 < y1 <= intr['height']):
        raise ValueError('地面 ROI 越界')
    yy, xx = np.mgrid[y0:y1, x0:x1]
    samples = depth[y0:y1, x0:x1]
    good = (samples != 0) & (samples != 65535)
    good = good & (samples.astype(float) * scale > 0.1) & (samples.astype(float) * scale < 8)
    zz = samples[good].astype(float) * scale
    if len(zz) < 2000:
        raise ValueError('候选地面有效深度不足')
    points = np.stack(((xx[good] - intr['cx']) * zz / intr['fx'],
                       (yy[good] - intr['cy']) * zz / intr['fy'], zz), axis=1)
    rng = np.random.default_rng(seed)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(250):
        triple = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(triple[1] - triple[0], triple[2] - triple[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        offset = -normal @ triple[0]
        support = np.abs(points @ normal + offset) <= 0.025
        if support.sum() > best.sum():
            best = support
    if best.sum() < 2000 or best.mean() < 0.55:
        raise ValueError('候选地面没有稳定平面支持')
    center = points[best].mean(axis=0)
    _, _, vt = np.linalg.svd(points[best] - center, full_matrices=False)
    up = vt[-1]
    height = -up @ center
    if height < 0:
        up = -up
        height = -height
    residual = np.abs((points[best] - center) @ up)
    p95 = float(np.percentile(residual, 95))
    if p95 > 0.03:
        raise ValueError('地面拟合残差过大')
    if not 0.2 <= measured_height_m <= 2.5 or abs(height - measured_height_m) > 0.05:
        raise ValueError('深度推得的安装高度与量具读数不符')
    forward = np.array([0.0, 0.0, 1.0])
    forward -= up * (up @ forward)
    if np.linalg.norm(forward) < 0.3:
        raise ValueError('镜头前向无法投影到地面')
    forward /= np.linalg.norm(forward)
    lateral = np.cross(up, forward)
    rotation = np.stack((lateral, up, forward))
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[1, 3] = height
    return {
        'matrix': matrix.tolist(), 'source': f'{depth_file.name} 地面ROI拟合 + 量具高度',
        'floor_roi_px': roi, 'floor_inliers': int(best.sum()),
        'floor_roi_valid': int(len(points)), 'floor_residual_p95_m': round(p95, 4),
        'height_depth_m': round(float(height), 4),
        'height_tape_m': measured_height_m,
        'axis_convention': 'x正向镜头左侧，y正向上，z正向为镜头前向投影到地面',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('depth', type=Path)
    parser.add_argument('intrinsics', type=Path)
    parser.add_argument('--roi', nargs=4, type=int, metavar=('X0', 'Y0', 'X1', 'Y1'), required=True)
    parser.add_argument('--scale-m', type=float, required=True)
    parser.add_argument('--height-m', type=float, required=True, help='量具测得镜头中心离地高度')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    intr = json.loads(args.intrinsics.read_text(encoding='utf-8'))
    roi = dict(zip(('x0', 'y0', 'x1', 'y1'), args.roi))
    result = fit_floor(args.depth, intr, args.scale_m, roi, args.height_m)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('地面拟合有效点', result['floor_inliers'], '残差P95米', result['floor_residual_p95_m'])


if __name__ == '__main__':
    main()

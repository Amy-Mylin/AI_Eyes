"""从同帧原生深度和实测高度生成佩戴地面参考，供主控准备现场配置。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from calibrate_floor import fit_floor
from connected_bypass_candidate import intrinsics_fingerprint
from engine import rigid


def _points(path, intrinsics, scale, roi):
    with Image.open(path) as image:
        depth = np.asarray(image, dtype=np.uint16)
    y, x = np.mgrid[roi['y0']:roi['y1'], roi['x0']:roi['x1']]
    raw = depth[roi['y0']:roi['y1'], roi['x0']:roi['x1']]
    z = raw.astype(float) * scale
    valid = (raw != 0) & (raw != 65535) & (z > .1) & (z < 8.)
    z = z[valid]
    return np.column_stack(((x[valid] - intrinsics['cx']) * z / intrinsics['fx'],
                            (y[valid] - intrinsics['cy']) * z / intrinsics['fy'], z))


def derive_floor_reference(depth_file, intrinsics, scale, height_m, context,
                           *, ground_source, measurement_source):
    """同帧左右独立候选互验。ground_source由主控核对原彩色地面后提供。"""
    if not ground_source.strip() or not measurement_source.strip():
        raise ValueError('地面来源与高度实测来源须明确')
    required = ('session_id', 'source_epoch', 'source_frame_id', 'reference_epoch',
                'boot_id', 'device_serial', 'depth_intrinsics_sha256',
                'color_intrinsics_sha256')
    if any(context.get(key) is None or context.get(key) == '' for key in required):
        raise ValueError('原帧身份、设备或位姿参考绑定不完整')
    if any(type(context[key]) is not int or context[key] < 0
           for key in ('source_epoch', 'reference_epoch')):
        raise ValueError('来源轮次或位姿参考轮次无效')
    if intrinsics_fingerprint(intrinsics) != context['depth_intrinsics_sha256']:
        raise ValueError('深度内参与原帧profile指纹不一致')
    anchor_rgb = rigid(context.get('T_anchor_rgb'), '同帧RGB光学位姿')
    rgb_depth = rigid(context.get('T_rgb_depth'), '当前SDK深到彩外参')
    if context.get('depth_file') and Path(context['depth_file']).name != Path(depth_file).name:
        raise ValueError('选中深度文件与原位姿记录帧不一致')
    width, height = intrinsics['width'], intrinsics['height']
    rois = [dict(x0=round(width*.08), x1=round(width*.45),
                 y0=round(height*.55), y1=round(height*.95)),
            dict(x0=round(width*.55), x1=round(width*.92),
                 y0=round(height*.55), y1=round(height*.95))]
    fits = [fit_floor(depth_file, intrinsics, scale, roi, height_m) for roi in rois]
    matrices = [rigid(fit['matrix'], '地面拟合') for fit in fits]
    # 初始化采用站直并向前/轻俯的安装姿态，拒绝把下半画面的墙当成脚前。
    if any(matrix[1, 1] > -.5 for matrix in matrices):
        raise ValueError('候选平面方向不符合本轮站姿地面范围')
    angle = math.degrees(math.acos(float(np.clip(
        matrices[0][1, :3] @ matrices[1][1, :3], -1., 1.))))
    height_delta = abs(fits[0]['height_depth_m'] - fits[1]['height_depth_m'])
    if angle > 3. or height_delta > .05:
        raise ValueError('左右地面候选不一致，保留原片继续核对')
    support = []
    holdout = []
    for index, roi in enumerate(rois):
        points = _points(depth_file, intrinsics, scale, roi)
        own = points @ matrices[index][1, :3] + matrices[index][1, 3]
        points = points[np.abs(own) <= .025]
        other = matrices[1-index]
        residual = np.abs(points @ other[1, :3] + other[1, 3])
        p95 = float(np.quantile(residual, .95))
        if p95 > .04:
            raise ValueError('独立地面区域互验误差超出本轮候选范围')
        support.append(points)
        holdout.append(p95)
    chosen = int(fits[1]['floor_inliers'] > fits[0]['floor_inliers'])
    transform = matrices[chosen]
    all_points = np.concatenate(support)
    world = (transform[:3, :3] @ all_points.T).T + transform[:3, 3]
    bounds = dict(x_min_m=float(np.quantile(world[:, 0], .01)),
                  x_max_m=float(np.quantile(world[:, 0], .99)),
                  z_near_m=float(np.quantile(world[:, 2], .01)),
                  z_far_m=float(np.quantile(world[:, 2], .99)))
    source = f'{ground_source}，{measurement_source}'
    digest = hashlib.sha256(Path(depth_file).read_bytes()).hexdigest()
    anchor_ground = anchor_rgb @ rgb_depth @ np.linalg.inv(transform)
    evidence_mode = context.get('evidence_mode', 'unknown')
    status = 'verified' if evidence_mode == 'live' else 'measured_candidate'
    source_kind = 'synthetic_fixture' if evidence_mode == 'synthetic' else 'wearable_calibrated'
    ground_validity = {'source': source, **bounds}
    return {'status': status, **{key: context[key] for key in required},
        'evidence_mode': evidence_mode,
        'measured_height_m': height_m, 'measurement_source': measurement_source,
        'ground_source': ground_source, 'wear_mount_id': context.get('wear_mount_id'),
        'verification_method': '同帧独立平面互验、实测高度及调用方原图地面核对',
        'version': 'wearable-floor-'+digest[:12], 'source': source,
        'source_kind': 'depth_plane_height_checked', 'depth_sha256': digest,
        'camera_to_world': {**fits[chosen], 'source': source,
            'source_kind': source_kind, 'version': 'floor-'+digest[:12],
            'ground_validity': ground_validity},
        'T_anchor_ground': anchor_ground.tolist(),
        'ground_validity': ground_validity,
        'valid_scope': '同会话同来源及位姿参考，限原地面支持范围',
        'independent_rois': rois, 'holdout_p95_m': holdout,
        'normal_difference_deg': angle, 'height_difference_m': height_delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth', type=Path, required=True)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--height-cm', type=float, required=True)
    parser.add_argument('--measurement-source', required=True)
    parser.add_argument('--ground-source', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    context = json.loads(args.context.read_text(encoding='utf8'))
    reference = derive_floor_reference(args.depth, context['depth_intrinsics'],
        context['depth_scale_m'], args.height_cm/100., context,
        ground_source=args.ground_source, measurement_source=args.measurement_source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix+'.tmp')
    temporary.write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(args.out)
    print(json.dumps({'path': str(args.out), 'version': reference['version'],
                      'status': reference['status']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

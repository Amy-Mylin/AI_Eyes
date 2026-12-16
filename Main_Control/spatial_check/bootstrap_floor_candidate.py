"""仅供测试：由两份同源原Z16自动提出佩戴地面和起步任务轴。"""

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image

from check import validate_intrinsics
from connected_bypass_candidate import intrinsics_fingerprint
from engine import rigid


def _points(depth_file, intrinsics, scale, roi):
    with Image.open(depth_file) as image:
        if image.format != 'PNG' or image.mode not in ('I', 'I;16'):
            raise ValueError('自动地面只接原生Z16 PNG')
        raw = np.asarray(image, dtype=np.uint16)
    validate_intrinsics(intrinsics, raw.shape[1], raw.shape[0])
    y0, y1, x0, x1 = roi
    yy, xx = np.mgrid[y0:y1, x0:x1]
    section = raw[y0:y1, x0:x1]
    z = section.astype(float) * scale
    good = (section > 0) & (section < 65535) & (z > .1) & (z < 8.)
    z = z[good]
    if z.size < 2000:
        raise ValueError('自动地面候选ROI原深度不足')
    return np.column_stack(((xx[good] - intrinsics['cx']) * z / intrinsics['fx'],
                            (yy[good] - intrinsics['cy']) * z / intrinsics['fy'], z))


def _fit(points, seed):
    """沿用现有平面候选的2.5厘米内点/RANSAC/SVD判据，不输入量具高度。"""
    stride = max(1, len(points) // 12000)
    sampled = points[::stride]
    rng = np.random.default_rng(seed)
    best = np.zeros(len(sampled), bool)
    for _ in range(180):
        triple = sampled[rng.choice(len(sampled), 3, replace=False)]
        normal = np.cross(triple[1] - triple[0], triple[2] - triple[0])
        length = np.linalg.norm(normal)
        if length < 1e-6:
            continue
        normal /= length
        support = np.abs(sampled @ normal - normal @ triple[0]) <= .025
        if support.sum() > best.sum():
            best = support
    if best.sum() < 1000 or best.mean() < .55:
        raise ValueError('自动地面候选没有稳定平面')
    seed_points = sampled[best]
    center = seed_points.mean(axis=0)
    _, _, vt = np.linalg.svd(seed_points - center, full_matrices=False)
    up = vt[-1]
    height = -float(up @ center)
    if height < 0:
        up, height = -up, -height
    residual = np.abs(points @ up + height)
    accepted = residual <= .025
    if accepted.sum() < 2000 or accepted.mean() < .55 or (
            np.quantile(residual[accepted], .95) > .03):
        raise ValueError('自动地面候选全量留出残差不足')
    forward = np.array([0., 0., 1.])
    forward -= up * float(up @ forward)
    if np.linalg.norm(forward) < .3:
        raise ValueError('镜头前向不能投到地面')
    forward /= np.linalg.norm(forward)
    lateral = np.cross(up, forward)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack((lateral, up, forward))
    matrix[1, 3] = height
    return matrix, accepted, float(height), int(accepted.sum()), float(
        np.quantile(residual[accepted], .95))


def derive_auto_floor_and_axis(first_depth, second_depth, *, depth_intrinsics,
                               color_intrinsics, scale_m, T_anchor_rgb_first,
                               T_anchor_rgb_second, T_rgb_depth, context,
                               height_range_m=(1.1, 2.1),
                               startup_confirmed=False):
    """两视角真实原料只生成有来源的候选；未知体心偏置仍独立待量。"""
    first_depth, second_depth = Path(first_depth), Path(second_depth)
    required = ('session_id', 'source_epoch', 'reference_epoch',
                'device_serial', 'first_frame_id', 'second_frame_id',
                'source_capture', 'evidence_mode')
    clock_known = (bool(context.get('boot_id')) if context.get('evidence_mode') == 'live'
                   else bool(context.get('recording_context_id')) and
                        context.get('source_boot_id_unknown') is True)
    if (any(context.get(key) is None or context.get(key) == ''
            for key in required) or
            not clock_known or
            context['first_frame_id'] == context['second_frame_id'] or
            context['evidence_mode'] not in ('live', 'saved_depth') or
            not (0.5 <= height_range_m[0] < height_range_m[1] <= 2.5) or
            not math.isfinite(scale_m) or scale_m <= 0):
        raise ValueError('两原帧来源身份或试验高度范围无效')
    first_sha = hashlib.sha256(first_depth.read_bytes()).hexdigest()
    second_sha = hashlib.sha256(second_depth.read_bytes()).hexdigest()
    if first_sha == second_sha:
        raise ValueError('两视角不得复用同一原深度PNG')
    if context['evidence_mode'] == 'live':
        bindings = [context.get('first_frame_binding'),
                    context.get('second_frame_binding')]
        for binding, frame_id, digest, matrix in zip(bindings,
                (context['first_frame_id'], context['second_frame_id']),
                (first_sha, second_sha),
                (T_anchor_rgb_first, T_anchor_rgb_second)):
            if (not isinstance(binding, dict) or
                    binding.get('session_id') != context['session_id'] or
                    binding.get('source_epoch') != context['source_epoch'] or
                    binding.get('reference_epoch') != context['reference_epoch'] or
                    binding.get('source_capture') != context['source_capture'] or
                    binding.get('source_frame_id') != frame_id or
                    binding.get('depth_sha256') != digest or
                    not isinstance(binding.get('sdk_clock_domain'), str) or
                    not isinstance(binding.get('depth_frame_number'), int) or
                    not isinstance(binding.get('rgb_frame_number'), int) or
                    not isinstance(binding.get('rgb_sdk_timestamp_ms'), (int, float)) or
                    not isinstance(binding.get('depth_sdk_timestamp_ms'), (int, float)) or
                    abs(binding['rgb_sdk_timestamp_ms'] -
                        binding['depth_sdk_timestamp_ms']) > 35 or
                    not np.allclose(np.asarray(binding.get('T_anchor_rgb'),dtype=float),
                                    np.asarray(matrix,dtype=float), atol=1e-8)):
                raise ValueError('自动地面原帧与位姿绑定缺失或混源')
        if (bindings[0]['sdk_clock_domain'] != bindings[1]['sdk_clock_domain'] or
                bindings[0]['depth_frame_number'] >= bindings[1]['depth_frame_number'] or
                bindings[0]['rgb_frame_number'] >= bindings[1]['rgb_frame_number'] or
                bindings[0]['depth_sdk_timestamp_ms'] >=
                    bindings[1]['depth_sdk_timestamp_ms']):
            raise ValueError('两视角SDK原帧逆序或混时钟域')
    t0 = rigid(T_anchor_rgb_first, '首RGB位姿') @ rigid(T_rgb_depth, '当前SDK外参')
    t1 = rigid(T_anchor_rgb_second, '复核RGB位姿') @ rigid(T_rgb_depth, '当前SDK外参')
    motion_m = float(np.linalg.norm(t0[:3, 3] - t1[:3, 3]))
    relative = t0[:3, :3].T @ t1[:3, :3]
    motion_deg = math.degrees(math.acos(float(np.clip((np.trace(relative) - 1)/2, -1, 1))))
    if motion_m < .12 and motion_deg < 4.:
        raise ValueError('两个视角过近，仍需自然新观察')
    w, h = depth_intrinsics['width'], depth_intrinsics['height']
    rois = [(round(h*.55), round(h*.95), round(w*.08), round(w*.45)),
            (round(h*.55), round(h*.95), round(w*.55), round(w*.92))]
    first_points = [_points(first_depth, depth_intrinsics, scale_m, roi)
                    for roi in rois]
    fits = [_fit(points, 7 + i) for i, points in enumerate(first_points)]
    angle = math.degrees(math.acos(float(np.clip(np.dot(
        fits[0][0][1, :3], fits[1][0][1, :3]), -1, 1))))
    height_difference = abs(fits[0][2] - fits[1][2])
    if angle > 3. or height_difference > .05:
        raise ValueError('左右原深度地面候选不一致')
    cross = [float(np.quantile(np.abs(points[fits[i][1]] @
                                       fits[1-i][0][1, :3] +
                                       fits[1-i][0][1, 3]), .95))
             for i, points in enumerate(first_points)]
    if max(cross) > .04:
        raise ValueError('左右独立ROI互验残差过大')
    chosen = int(fits[1][3] > fits[0][3])
    depth_to_ground = fits[chosen][0]
    camera_height = fits[chosen][2]
    if not height_range_m[0] <= camera_height <= height_range_m[1]:
        raise ValueError('深度推得的镜头离地范围不符佩戴试验')
    anchor_ground = t0 @ np.linalg.inv(depth_to_ground)
    ground_from_second = np.linalg.inv(anchor_ground) @ t1
    holdout = []
    holdout_counts = []
    for roi in rois:
        points = _points(second_depth, depth_intrinsics, scale_m, roi)
        transformed = (ground_from_second[:3, :3] @ points.T).T + ground_from_second[:3, 3]
        residual = np.abs(transformed[:, 1])
        valid = residual <= .06
        if valid.sum() < 1000 or valid.mean() < .2 or (
                np.ptp(transformed[valid, 0]) < .35 or
                np.ptp(transformed[valid, 2]) < .35):
            raise ValueError('第二视角地砖原回波留出不足')
        holdout.append(float(np.quantile(residual[valid], .95)))
        holdout_counts.append(int(valid.sum()))
    support = np.concatenate([first_points[i][fits[i][1]] for i in range(2)])
    ground_points = (depth_to_ground[:3, :3] @ support.T).T + depth_to_ground[:3, 3]
    bounds = {'x_min_m': float(np.quantile(ground_points[:, 0], .01)),
              'x_max_m': float(np.quantile(ground_points[:, 0], .99)),
              'z_near_m': max(0., float(np.quantile(ground_points[:, 2], .01))),
              'z_far_m': float(np.quantile(ground_points[:, 2], .99))}
    if bounds['x_max_m'] <= bounds['x_min_m'] or bounds['z_far_m'] <= bounds['z_near_m']:
        raise ValueError('实观地面初始范围无效')
    depth_hash = intrinsics_fingerprint(depth_intrinsics)
    color_hash = intrinsics_fingerprint(color_intrinsics)
    source = (f"同源原Z16 {context['first_frame_id']} / {context['second_frame_id']}"
              ' 左右ROI拟合及第二独立视角留出；无量具高度真值')
    # 地面几何只由本次有绑定的原深度与两视角位姿签证；场地静态声明另设门。
    live_verified = (context['evidence_mode'] == 'live' and
        bool(context.get('boot_id')) and
        context.get('first_frame_binding') is not None and
        context.get('second_frame_binding') is not None)
    identity = {key: context[key] for key in
                ('session_id', 'source_epoch', 'reference_epoch', 'device_serial')}
    identity['boot_id'] = context.get('boot_id')
    identity['recording_context_id'] = context.get('recording_context_id')
    identity['source_boot_id_unknown'] = context.get('source_boot_id_unknown') is True
    validity = {'source': source, **bounds}
    work_domain = None
    if context.get('scope') is not None:
        first_foot_g = depth_to_ground[:3, 3]
        work_domain = {'coordinate_frame': 'fixed_ground_G_xz_m',
            'bounds_xz_m': [float(first_foot_g[0] + context['scope']['left_m']),
                float(first_foot_g[0] + context['scope']['right_m']),
                float(first_foot_g[2] + context['scope']['near_m']),
                float(first_foot_g[2] + context['scope']['far_m'])],
            'source': '首个可信起步视角在实测G上的本轮有限检查窗；格内仍须原深度逐格核证'}
    floor = {**identity, 'status': 'verified' if live_verified else 'measured_candidate',
        'source': source, 'version': 'auto-floor-' + first_sha[:12],
        'depth_sha256': first_sha, 'second_depth_sha256': second_sha,
        'source_capture': context['source_capture'],
        'depth_intrinsics_sha256': depth_hash,
        'color_intrinsics_sha256': color_hash,
        'verification_method': '双ROI原深度独立平面互验＋第二视角原回波留出；无外部高度真值',
        'camera_to_world': {'matrix': depth_to_ground.tolist(),
            'source': source, 'source_kind': 'wearable_calibrated',
            'version': 'auto-floor-' + first_sha[:12],
            'ground_validity': validity},
        'T_anchor_ground': anchor_ground.tolist(),
        'ground_validity': validity,
        'height_depth_m': camera_height, 'height_tape_m': None,
        'holdout_p95_m': holdout,
        'height_difference_m': height_difference,
        'first_roi_cross_p95_m': cross,
        'second_view_floor_inliers': holdout_counts,
        'independent_rois': [dict(y0=a, y1=b, x0=c, x1=d) for a,b,c,d in rois],
        'relative_pose_change_m': motion_m,
        'relative_pose_change_deg': motion_deg,
        'static_floor_ttl_source': '未启用受控静态期限；仅当前500毫秒'}
    if (live_verified and isinstance(context.get('scene_floor_ttl_s'), (int, float))
            and math.isfinite(context['scene_floor_ttl_s']) and
            context['scene_floor_ttl_s'] > 0 and
            isinstance(context.get('scene_floor_ttl_source'), str) and
            context['scene_floor_ttl_source']):
        floor['static_floor_ttl_s'] = context['scene_floor_ttl_s']
        floor['static_floor_ttl_source'] = context['scene_floor_ttl_source']
    axis = {**identity,
        'depth_intrinsics_sha256': depth_hash,
        'color_intrinsics_sha256': color_hash,
        'status': ('confirmed_startup_alignment' if startup_confirmed and live_verified
                   else 'pending_start_confirmation'),
        'confirmation_source': ('可信开始引导时用户面向前方，首镜头光轴投地并锁定'
                                if startup_confirmed and live_verified else
                                '首镜头光轴投地候选；等待可信任务开始确认'),
        'task_forward_anchor': anchor_ground[:3, 2].tolist(),
        'version': 'auto-axis-' + first_sha[:12],
        'source': source, 'source_capture': context['source_capture']}
    return {'schema': 'wearable-auto-floor-axis-candidate.v1',
        'floor_reference': floor, 'task_axis': axis,
        'center_bound': None,
        'work_domain': work_domain,
        'status': 'verified_source_geometry' if live_verified else 'saved_depth_diagnostic',
        'limit': '深度平面和相对视角一致；非外部高度真值，体心偏置独立待量。'}

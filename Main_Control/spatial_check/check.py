"""在深度相机原坐标上检查固定机位的有限通道；输出保留证据不足的区域。"""

import argparse
import base64
from functools import lru_cache
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} 必须是有限正数')
    return float(value)


def sourced(data, name):
    if not isinstance(data, dict) or not isinstance(data.get('source'), str) or not data['source'].strip():
        raise ValueError(f'{name} 缺少来源')
    return data


def reject_nonfinite(value, name='输入'):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{name} 含非有限数字')
    if isinstance(value, dict):
        for key, item in value.items():
            reject_nonfinite(item, f'{name}.{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            reject_nonfinite(item, f'{name}[{index}]')


def validate_intrinsics(intr, width, height):
    sourced(intr, '深度内参')
    if intr.get('width') != width or intr.get('height') != height:
        raise ValueError('深度尺寸与当前流内参不一致')
    for key in ('fx', 'fy'):
        positive(intr.get(key), f'内参 {key}')
    # SDK 报告 brown_conrady 但系数全零时，反投影与针孔式相同；非零不能忽略。
    model = str(intr.get('distortion_model', '')).lower().removeprefix('distortion.')
    coeffs = intr.get('coefficients')
    if (model not in ('none', 'brown_conrady') or not isinstance(coeffs, list)
            or len(coeffs) != 5 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                       or not math.isfinite(v) or v != 0 for v in coeffs)):
        raise ValueError('该深度流需先做有来源的去畸变校准')
    for key, limit in (('cx', width), ('cy', height)):
        value = intr.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value < limit):
            raise ValueError(f'内参 {key} 超出图像')


def read_input(spec, base):
    if not isinstance(spec, dict) or spec.get('schema') != 'spatial-check-input.v1':
        raise ValueError('输入格式不匹配')
    reject_nonfinite(spec)
    depth_info = sourced(spec['depth'], '深度记录')
    intr = sourced(spec['intrinsics'], '深度内参')
    pose = sourced(spec['camera_to_world'], '安装标定')
    scope = sourced(spec['scope'], '检查范围')
    body = sourced(spec['body'], '人体参数')
    if not isinstance(depth_info.get('png'), str) or not depth_info['png']:
        raise ValueError('缺少深度 PNG 路径')
    path = (base / depth_info['png']).resolve()
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode not in ('I', 'I;16'):
            raise ValueError('需要原始单通道 Z16 PNG')
        pixels = np.asarray(image)
        if pixels.min() < 0 or pixels.max() > 65535:
            raise ValueError('深度像素超出 Z16')
        raw = pixels.astype(np.uint16)
    validate_intrinsics(intr, raw.shape[1], raw.shape[0])
    transform = np.asarray(pose['matrix'], dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('安装变换必须为有限的 4×4 矩阵')
    rotation = transform[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3)
            or not np.allclose(transform[3], [0, 0, 0, 1])):
        raise ValueError('安装变换不是有效刚体变换')
    ground_validity = pose.get('ground_validity')
    if ground_validity is not None:
        sourced(ground_validity, '地面校准有效区域')
        for key in ('x_min_m', 'x_max_m', 'z_near_m', 'z_far_m'):
            value = ground_validity.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'地面校准有效区域 {key} 必须为有限数字')
        if not (ground_validity['x_min_m'] < ground_validity['x_max_m']
                and 0 <= ground_validity['z_near_m'] < ground_validity['z_far_m']):
            raise ValueError('地面校准有效区域边界无效')
    for key in ('left_m', 'right_m', 'near_m', 'far_m'):
        if isinstance(scope[key], bool) or not isinstance(scope[key], (int, float)) or not math.isfinite(scope[key]):
            raise ValueError(f'检查范围 {key} 必须为有限数字')
    if not (scope['left_m'] < 0 < scope['right_m']
            and 0 < scope['near_m'] < scope['far_m']):
        raise ValueError('检查范围须含正前方和有限纵深')
    cell = positive(scope['cell_m'], '网格尺寸')
    cols = round((scope['right_m'] - scope['left_m']) / cell)
    rows = round((scope['far_m'] - scope['near_m']) / cell)
    if not 1 <= cols <= 100 or not 1 <= rows <= 100:
        raise ValueError('检查范围网格数无效')
    if (abs(scope['left_m'] + cols * cell - scope['right_m']) > 1e-6
            or abs(scope['near_m'] + rows * cell - scope['far_m']) > 1e-6):
        raise ValueError('检查边界必须对齐网格')
    for key in ('width_m', 'height_m', 'depth_m'):
        if body.get(key) is not None:
            positive(body[key], f'人体 {key}')
    if body.get('clearance_m') is not None:
        value = body['clearance_m']
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('行动余量必须是有限非负数或 null')
    body_ready = all(body.get(key) is not None for key in ('width_m', 'height_m', 'depth_m', 'clearance_m'))
    body_ready &= all(isinstance(body.get(key), str) and body[key].strip() and '待' not in body[key]
                      for key in ('width_source', 'height_source', 'depth_source', 'clearance_source'))
    if body_ready:
        if body['width_m'] + 2 * body['clearance_m'] > scope['right_m'] - scope['left_m']:
            raise ValueError('人体宽度超出检查范围')
        if body['depth_m'] >= scope['far_m'] - scope['near_m']:
            raise ValueError('人体前后厚度须小于检查段纵深')
        analysis_height = body['height_m']
    else:
        analysis_height = positive(scope.get('measurement_height_m'), '几何测量高度')
        if not isinstance(scope.get('measurement_height_source'), str) or not scope['measurement_height_source'].strip():
            raise ValueError('几何测量高度缺少来源')
    if math.ceil(analysis_height / cell) > 100:
        raise ValueError('检查高度网格数超过 100')
    scale = positive(depth_info['scale_m'], '深度单位')
    for key in ('frame_monotonic_s', 'evaluation_monotonic_s'):
        if isinstance(spec.get(key), bool) or not isinstance(spec.get(key), (int, float)) or not math.isfinite(spec[key]):
            raise ValueError(f'{key} 必须为有限数字')
    positive(spec.get('max_age_s'), '最大帧龄')
    if not all(isinstance(value, str) and value.strip() for value in
               (spec.get('max_age_source'), scope.get('cell_source'))):
        raise ValueError('最大帧龄及网格尺寸须有来源')
    if spec.get('evaluation_mode') not in ('offline_replay', 'live'):
        raise ValueError('须声明 evaluation_mode 为 offline_replay 或 live')
    if not all(isinstance(spec.get(k), str) and spec[k].strip() for k in ('boot_id', 'session_id', 'age_origin')):
        raise ValueError('须记录 boot_id、session_id、age_origin')
    if spec['evaluation_mode'] == 'live':
        if (spec['age_origin'] != 'host_monotonic' or spec.get('evaluation_boot_id') != spec['boot_id']
                or spec.get('evaluation_session_id') != spec['session_id']):
            raise ValueError('live 帧与评估必须有相同 boot/session 的主机单调时钟依据')
    elif spec['age_origin'] != 'offline_injected':
        raise ValueError('offline_replay 帧龄须显式标记 offline_injected')
    return raw, scale, intr, transform, scope, body, path


def mark_grid(x, z, mask, scope, shape):
    cell = scope['cell_m']
    col = np.floor((x - scope['left_m']) / cell).astype(int)
    row = np.floor((z - scope['near_m']) / cell).astype(int)
    inside = mask & (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    return row[inside], col[inside]


def calibration_edge_tolerance(value, cell):
    """每个边界独立处理浮点误差，远边不能放宽近边，上限远小于一格。"""
    return min(32 * math.ulp(max(1.0, abs(value))), cell * 1e-8)


def measure_boundaries(x, y, z, u, v, obstacle, scope, intr, body, occupied, rays,
                       ground_validity=None):
    """同一纵深/高度片的左右实际返回点配对；缺任一边便不报净宽。"""
    cell = scope['cell_m']
    height_bin = max(0.2, cell)
    rows = occupied.shape[0]
    measurements = []
    support = []
    # 仅边界测量使用障碍返回；保留原像素顺序以维持极值并列时的选择。
    boundary = obstacle & (x >= scope['left_m']) & (x < scope['right_m'])
    if ground_validity is not None:
        boundary &= ((x >= ground_validity['x_min_m']) & (x < ground_validity['x_max_m'])
                     & (z >= ground_validity['z_near_m']) & (z < ground_validity['z_far_m']))
    candidates = np.flatnonzero(boundary)
    x, y, z, u, v = x[candidates], y[candidates], z[candidates], u[candidates], v[candidates]
    for row in range(rows):
        z0 = scope['near_m'] + row * cell
        if ground_validity is not None:
            near_eps = calibration_edge_tolerance(ground_validity['z_near_m'], cell)
            far_eps = calibration_edge_tolerance(ground_validity['z_far_m'], cell)
            if (z0 < ground_validity['z_near_m'] - near_eps
                    or z0 + cell > ground_validity['z_far_m'] + far_eps):
                continue
        row_mask = (z >= z0) & (z < z0 + cell)
        # 每个纵深片只筛一次候选点，后续高度片在该片内继续保持原像素顺序。
        row_ids = np.flatnonzero(row_mask)
        row_x, row_y, row_z = x[row_ids], y[row_ids], z[row_ids]
        row_u, row_v = u[row_ids], v[row_ids]
        for band in range(math.ceil(body['height_m'] / height_bin)):
            h0 = band * height_bin
            layer = (row_y >= h0) & (row_y < min(h0 + height_bin, body['height_m']))
            left = np.flatnonzero(layer & (row_x < 0))
            right = np.flatnonzero(layer & (row_x > 0))
            support.append({'z_near_m': round(z0, 3), 'height_near_m': round(h0, 3),
                            'negative_x_returns': len(left), 'positive_x_returns': len(right)})
            if len(left) < 3 or len(right) < 3:
                continue
            li = left[np.argmax(row_x[left])]
            ri = right[np.argmin(row_x[right])]
            if row_x[ri] - row_x[li] <= cell or np.any(layer & (row_x >= row_x[li]) & (row_x <= row_x[ri]) & (np.abs(row_x) < cell / 2)):
                continue
            # 中央已有实体返回时不把同一个跨中障碍的两侧误认作通道边界。
            center_col = int(math.floor(-scope['left_m'] / cell))
            if occupied[row, center_col] >= 3:
                continue
            gap_cols = [col for col in range(occupied.shape[1])
                        if row_x[li] + cell / 2 < scope['left_m'] + (col + 0.5) * cell < row_x[ri] - cell / 2]
            height_cells = [index for index in range(rays.shape[0])
                            if index * cell < min(h0 + height_bin, body['height_m'])
                            and (index + 1) * cell > h0]
            if not gap_cols or not height_cells or not np.all(rays[np.ix_(height_cells, [row], gap_cols, range(3))] > 0):
                continue
            left_support = int(np.count_nonzero(layer & (row_x >= row_x[li] - cell) & (row_x <= row_x[li])))
            right_support = int(np.count_nonzero(layer & (row_x >= row_x[ri]) & (row_x <= row_x[ri] + cell)))
            if left_support < 3 or right_support < 3:
                continue
            measurements.append({
                'z_near_m': round(z0, 3), 'z_far_m': round(z0 + cell, 3),
                'height_near_m': round(h0, 3),
                'height_far_m': round(min(h0 + height_bin, body['height_m']), 3),
                'negative_x_inner_point': {'x_m': round(float(row_x[li]), 4), 'y_m': round(float(row_y[li]), 4),
                                     'z_m': round(float(row_z[li]), 4), 'u_px': int(row_u[li]), 'v_px': int(row_v[li]),
                                     'near_edge_support': left_support},
                'positive_x_inner_point': {'x_m': round(float(row_x[ri]), 4), 'y_m': round(float(row_y[ri]), 4),
                                      'z_m': round(float(row_z[ri]), 4), 'u_px': int(row_u[ri]), 'v_px': int(row_v[ri]),
                                      'near_edge_support': right_support},
                'point_separation_m': round(float(row_x[ri] - row_x[li]), 4),
                'pixel_sampling_pitch_at_depth_m': round(float(max(row_z[li], row_z[ri]) / intr['fx']), 4),
                'lateral_grid_cell_m': cell,
                'calibrated_error_bound_m': None,
                'status': '双侧可见深度表面点；边缘采样及深度误差待量具核验',
            })
    return measurements, support


@lru_cache(maxsize=2)
def _fixed_ray_plan(width, height, intr_key, pose_bytes, scope_key, analysis_height, rows, cols):
    """缓存固定机位逐像素在各检查截面的目标格；格边像素留给原浮点式复算。"""
    fx, fy, cx, cy = intr_key
    left, right, near, cell = scope_key
    pose = np.frombuffer(pose_bytes, dtype=np.float64).reshape(4, 4)
    origin = pose[:3, 3]
    inverse_pose = np.linalg.inv(pose)
    plans = []
    for row in range(rows):
        target_z = near + (row + 0.5) * cell
        right_edge = max(right, left + cols * cell)
        corners = np.array([[left, 0, target_z, 1], [right_edge, 0, target_z, 1],
                            [left, analysis_height, target_z, 1],
                            [right_edge, analysis_height, target_z, 1]], dtype=float).T
        camera_corners = inverse_pose @ corners
        if np.all(camera_corners[2] > 1e-9):
            projected_u = fx * camera_corners[0] / camera_corners[2] + cx
            projected_v = fy * camera_corners[1] / camera_corners[2] + cy
            if np.isfinite(projected_u).all() and np.isfinite(projected_v).all():
                u0 = max(0, math.floor(float(projected_u.min())) - 2)
                u1 = min(width, math.ceil(float(projected_u.max())) + 3)
                v0 = max(0, math.floor(float(projected_v.min())) - 2)
                v1 = min(height, math.ceil(float(projected_v.max())) + 3)
                if u0 >= u1 or v0 >= v1:
                    plans.append((np.empty(0, dtype=np.int32), None, None))
                    continue
                vv, uu = np.mgrid[v0:v1, u0:u1]
                pixels = (vv * width + uu).ravel().astype(np.int32)
            else:
                pixels = np.arange(width * height, dtype=np.int32)
        else:
            pixels = np.arange(width * height, dtype=np.int32)
        uu = pixels % width
        vv = pixels // width
        camera_ray = np.stack(((uu - cx) / fx, (vv - cy) / fy,
                               np.ones(len(pixels))), axis=0)
        direction = pose[:3, :3] @ camera_ray
        with np.errstate(divide='ignore', invalid='ignore'):
            fraction = (target_z - origin[2]) / direction[2]
            sample_x = origin[0] + fraction * direction[0]
            sample_y = origin[1] + fraction * direction[1]
            col_float = (sample_x - left) / cell
            level_float = sample_y / cell
            third_float = col_float * 3
        finite = np.isfinite(col_float) & np.isfinite(level_float)
        # 距离格线足够远的像素才用缓存。边界附近沿用本帧原公式，避免舍入改变计数。
        with np.errstate(invalid='ignore'):
            near_line = (np.abs(col_float - np.rint(col_float)) < 1e-6) | (
                np.abs(level_float - np.rint(level_float)) < 1e-6) | (
                np.abs(third_float - np.rint(third_float)) < 3e-6) | (
                np.abs(sample_y - analysis_height) < 1e-6)
        uncertain = ~finite | near_line | (np.abs(direction[2]) < 1e-4)
        inside = finite & (col_float >= 0) & (col_float < cols) & (
            level_float >= 0) & (level_float < math.ceil(analysis_height / cell)) & (
            sample_y < analysis_height)
        bins = np.full(len(pixels), -1, dtype=np.int32)
        selected = inside & ~uncertain
        col = np.floor(col_float[selected]).astype(np.int32)
        level = np.floor(level_float[selected]).astype(np.int32)
        subx = col_float[selected]
        sub = np.minimum(2, np.floor((subx - np.floor(subx)) * 3).astype(np.int32))
        bins[selected] = (level * cols + col) * 3 + sub
        plans.append((pixels, bins, uncertain))
    return plans


def count_free_rays(x, y, z, valid, pose, intr, scope, analysis_height, rows, cols):
    """只扫描射线与当前纵深截面可能相交的像素；截面内保持原判据。"""
    cell = scope['cell_m']
    levels = math.ceil(analysis_height / cell)
    rays = np.zeros((levels, rows, cols, 3), dtype=np.int32)
    origin = pose[:3, 3]
    inverse_pose = np.linalg.inv(pose)
    pixel_to_valid = np.full(valid.shape, -1, dtype=np.int32)
    pixel_to_valid[valid] = np.arange(len(z), dtype=np.int32)
    world_magnitude = max(*(abs(float(value)) for value in origin),
                          *(abs(float(scope[key])) for key in
                            ('left_m', 'right_m', 'near_m', 'far_m')),
                          abs(float(analysis_height)), 1.0)
    # 坐标舍入已接近格边时，深度缩放的浮点误差不能用固定射线代替。
    stable_grid = np.spacing(world_magnitude) / cell < 1e-6
    if valid.size <= 640 * 480 and rows <= 20 and stable_grid:
        plan = _fixed_ray_plan(valid.shape[1], valid.shape[0],
                               tuple(float(intr[k]) for k in ('fx', 'fy', 'cx', 'cy')),
                               pose.tobytes(),
                               tuple(float(scope[k]) for k in ('left_m', 'right_m', 'near_m', 'cell_m')),
                               float(analysis_height), rows, cols)
        for row, (pixels, bins, uncertain) in enumerate(plan):
            if not len(pixels):
                continue
            ids = pixel_to_valid.ravel()[pixels]
            present = ids >= 0
            ids, bins, uncertain = ids[present], bins[present], uncertain[present]
            if not len(ids):
                continue
            target_z = scope['near_m'] + (row + 0.5) * cell
            dz = z[ids] - origin[2]
            fraction = np.divide(target_z - origin[2], dz,
                                 out=np.full_like(dz, np.nan), where=np.abs(dz) > 1e-9)
            forward = ((fraction > 0) &
                       (fraction < 1 - cell / (2 * np.maximum(np.abs(dz), 1e-9))) &
                       np.isfinite(fraction))
            ready = forward & ~uncertain & (bins >= 0)
            flat = bins[ready]
            recalc = forward & uncertain
            if np.any(recalc):
                sample_x = origin[0] + fraction[recalc] * (x[ids[recalc]] - origin[0])
                sample_y = origin[1] + fraction[recalc] * (y[ids[recalc]] - origin[1])
                safe = np.isfinite(sample_x) & np.isfinite(sample_y)
                col = np.floor(np.where(safe, (sample_x - scope['left_m']) / cell, -1)).astype(int)
                level = np.floor(np.where(safe, sample_y / cell, -1)).astype(int)
                inside = (safe & (col >= 0) & (col < cols) & (level >= 0) &
                          (level < levels) & (sample_y < analysis_height))
                subx = (sample_x[inside] - scope['left_m']) / cell
                sub = np.minimum(2, np.floor((subx - np.floor(subx)) * 3).astype(int))
                extra = (level[inside] * cols + col[inside]) * 3 + sub
                flat = np.concatenate((flat, extra))
            rays[:, row] = np.bincount(flat, minlength=levels * cols * 3).reshape(levels, cols, 3).astype(np.int32)
        return rays
    for row in range(rows):
        target_z = scope['near_m'] + (row + 0.5) * cell
        # 同一深度平面上的矩形投影仍是凸四边形，角点bbox外不可能落入此格。
        right_edge = max(scope['right_m'], scope['left_m'] + cols * cell)
        corners = np.array([[scope['left_m'], 0, target_z, 1],
                            [right_edge, 0, target_z, 1],
                            [scope['left_m'], analysis_height, target_z, 1],
                            [right_edge, analysis_height, target_z, 1]], dtype=float).T
        camera_corners = inverse_pose @ corners
        if np.all(camera_corners[2] > 1e-9):
            projected_u = intr['fx'] * camera_corners[0] / camera_corners[2] + intr['cx']
            projected_v = intr['fy'] * camera_corners[1] / camera_corners[2] + intr['cy']
            if np.isfinite(projected_u).all() and np.isfinite(projected_v).all():
                u0 = max(0, math.floor(float(projected_u.min())) - 2)
                u1 = min(valid.shape[1], math.ceil(float(projected_u.max())) + 3)
                v0 = max(0, math.floor(float(projected_v.min())) - 2)
                v1 = min(valid.shape[0], math.ceil(float(projected_v.max())) + 3)
                if u0 >= u1 or v0 >= v1:
                    continue
                ids = pixel_to_valid[v0:v1, u0:u1].ravel()
                ids = ids[ids >= 0]
            else:
                ids = np.arange(len(z))
        else:
            # 平面跨过镜头或投影不有限时回到完整像素，绝不缩小观察范围。
            ids = np.arange(len(z))
        if not len(ids):
            continue
        zi, xi, yi = z[ids], x[ids], y[ids]
        dz = zi - origin[2]
        fraction = np.divide(target_z - origin[2], dz,
                             out=np.full_like(dz, np.nan), where=np.abs(dz) > 1e-9)
        # 半个纵深格的间隔防止把刚好落在该格的返回误计为空闲。
        forward = (fraction > 0) & (fraction < 1 - cell / (2 * np.maximum(np.abs(dz), 1e-9))) & np.isfinite(fraction)
        sample_x = origin[0] + fraction * (xi - origin[0])
        sample_y = origin[1] + fraction * (yi - origin[1])
        safe = forward & np.isfinite(sample_x) & np.isfinite(sample_y)
        col = np.floor(np.where(safe, (sample_x - scope['left_m']) / cell, -1)).astype(int)
        level = np.floor(np.where(safe, sample_y / cell, -1)).astype(int)
        inside = safe & (col >= 0) & (col < cols) & (level >= 0) & (level < levels) & (sample_y < analysis_height)
        subx = (sample_x[inside] - scope['left_m']) / cell
        sub = np.minimum(2, np.floor((subx - np.floor(subx)) * 3).astype(int))
        flat = (level[inside] * cols + col[inside]) * 3 + sub
        rays[:, row] = np.bincount(flat, minlength=levels * cols * 3).reshape(levels, cols, 3).astype(np.int32)
    return rays


def inspect(spec, base):
    raw, scale, intr, pose, scope, body, path = read_input(spec, base)
    body_ready = all(body.get(key) is not None for key in ('width_m', 'height_m', 'depth_m', 'clearance_m'))
    body_ready &= all(isinstance(body.get(key), str) and '待' not in body[key]
                      for key in ('width_source', 'height_source', 'depth_source', 'clearance_source'))
    analysis_height = body['height_m'] if body_ready else scope['measurement_height_m']
    depth = raw.astype(np.float64) * scale
    valid = (raw != 0) & (raw != 65535) & (depth > 0.1) & (depth < 8)
    yy, xx = np.indices(raw.shape)
    camera = np.stack(((xx[valid] - intr['cx']) * depth[valid] / intr['fx'],
                       (yy[valid] - intr['cy']) * depth[valid] / intr['fy'],
                       depth[valid]), axis=0)
    world = pose[:3, :3] @ camera + pose[:3, 3:4]
    x, y, z = world
    rows = round((scope['far_m'] - scope['near_m']) / scope['cell_m'])
    cols = round((scope['right_m'] - scope['left_m']) / scope['cell_m'])
    shape = (rows, cols)
    floor = np.zeros((*shape, 3), dtype=np.int32)
    occupied = np.zeros(shape, dtype=np.int32)
    floor_tolerance = min(0.04, scope['cell_m'] / 2)
    grid_col = np.floor((x - scope['left_m']) / scope['cell_m']).astype(int)
    grid_row = np.floor((z - scope['near_m']) / scope['cell_m']).astype(int)
    inside_grid = (grid_col >= 0) & (grid_col < cols) & (grid_row >= 0) & (grid_row < rows)
    ground = (np.abs(y) <= floor_tolerance) & inside_grid
    ground_validity = spec['camera_to_world'].get('ground_validity')
    qualified = np.ones(shape, dtype=bool)
    if ground_validity is not None:
        ground &= ((x >= ground_validity['x_min_m']) & (x < ground_validity['x_max_m'])
                   & (z >= ground_validity['z_near_m']) & (z < ground_validity['z_far_m']))
        # 整格边界都须在校准区内，避免跨界格仅凭局部返回被签为已观测。
        x0 = scope['left_m'] + np.arange(cols) * scope['cell_m']
        z0 = scope['near_m'] + np.arange(rows) * scope['cell_m']
        edges = {key: calibration_edge_tolerance(ground_validity[key], scope['cell_m'])
                 for key in ('x_min_m', 'x_max_m', 'z_near_m', 'z_far_m')}
        qualified = ((x0 >= ground_validity['x_min_m'] - edges['x_min_m'])
                     & (x0 + scope['cell_m'] <= ground_validity['x_max_m'] + edges['x_max_m']))[None, :] & (
                     (z0 >= ground_validity['z_near_m'] - edges['z_near_m'])
                     & (z0 + scope['cell_m'] <= ground_validity['z_far_m'] + edges['z_far_m']))[:, None]
    rr, cc = mark_grid(x, z, ground, scope, shape)
    ground_x = x[ground]
    thirds = np.minimum(2, np.floor(((ground_x - scope['left_m']) / scope['cell_m'] % 1) * 3).astype(int))
    np.add.at(floor, (rr, cc, thirds), 1)
    floor[~qualified] = 0
    obstacle = (y >= min(0.06, scope['cell_m'])) & (y <= analysis_height)
    rr, cc = mark_grid(x, z, obstacle, scope, shape)
    np.add.at(occupied, (rr, cc), 1)

    # 逐高度格记录返回点之前的空闲射线；返回之后和视野之外不推断为空。
    rays = count_free_rays(x, y, z, valid, pose, intr, scope, analysis_height, rows, cols)

    # 地面返回点与所有高度、横向子格的射线覆盖缺一不可。
    observed = np.all(floor >= 1, axis=2) & np.all(rays >= 1, axis=(0, 3))
    state = np.full(shape, '未知', dtype='<U3')
    state[observed] = '已观测'
    state[occupied >= 3] = '受阻'
    state[(occupied > 0) & (occupied < 3)] = '未知'
    center_col = int(math.floor((0 - scope['left_m']) / scope['cell_m']))
    required = body['width_m'] + 2 * body['clearance_m'] if body_ready else None
    # 只有同一条以任务前向为中心的直通道，在所有纵深格内均有依据才成立。
    corridor_cols = ([col for col in range(cols)
                      if scope['left_m'] + col * scope['cell_m'] < required / 2
                      and scope['left_m'] + (col + 1) * scope['cell_m'] > -required / 2]
                     if body_ready else [center_col])
    widths = []
    borders = []
    for row in state:
        if row[center_col] != '已观测':
            widths.append(None)
            borders.append(None)
            continue
        left = center_col
        right = center_col
        while left > 0 and row[left - 1] == '已观测':
            left -= 1
        while right + 1 < cols and row[right + 1] == '已观测':
            right += 1
        widths.append(round((right - left + 1) * scope['cell_m'], 3))
        borders.append([round(scope['left_m'] + left * scope['cell_m'], 3),
                        round(scope['left_m'] + (right + 1) * scope['cell_m'], 3)])
    age = spec['evaluation_monotonic_s'] - spec['frame_monotonic_s']
    fresh = 0 <= age <= spec['max_age_s']
    if fresh:
        boundary_measurements, boundary_support = measure_boundaries(
            x, y, z, xx[valid], yy[valid], obstacle, scope, intr,
            {'height_m': analysis_height}, occupied, rays, ground_validity)
    else:
        boundary_measurements, boundary_support = [], []
    measured_edge_clearance = min((m['point_separation_m'] for m in boundary_measurements), default=None)
    narrowest = min((w for w in widths if w is not None), default=None)
    blocked_rows = np.where(np.any(state[:, corridor_cols] == '受阻', axis=1))[0]
    unknown_rows = np.where(np.any(state[:, corridor_cols] == '未知', axis=1))[0]
    if not fresh:
        verdict, reason = '未知', '深度帧过期或时间无效；旧空间结果已撤销'
        widths = [None] * rows
        borders = [None] * rows
        state[:] = '未知'
        narrowest = None
        blocked_rows = np.array([], dtype=int)
        unknown_rows = np.arange(rows)
    elif not body_ready:
        verdict, reason = '未知', '待人体参数；仅输出已观测边界几何，不给身体通行结论'
    elif len(blocked_rows):
        verdict, reason = '空间不足', '固定前向身体通道内有深度返回障碍'
    elif len(unknown_rows):
        verdict, reason = '未知', '固定前向身体通道有地面或全高度覆盖缺口'
    else:
        verdict, reason = '通过候选', '固定前向有限直通道在当前网格分辨率下有地面及全高度视线依据；仍需量具核误差'
    corridor_issues = []
    for row in range(rows):
        for col in corridor_cols:
            if state[row, col] == '已观测':
                continue
            if not fresh:
                why = ['深度帧过期或时间逆行']
                missing_levels = []
            elif occupied[row, col] >= 3:
                why = ['障碍深度返回']
                missing_levels = []
            else:
                why = []
                if not qualified[row, col]:
                    why.append('超出地面校准有效区域')
                if occupied[row, col] > 0:
                    why.append('少量障碍返回，边界未确认')
                if not np.all(floor[row, col] >= 1):
                    why.append('地面返回覆盖不足')
                missing_levels = np.where(np.any(rays[:, row, col] < 1, axis=1))[0].tolist()
                if missing_levels:
                    why.append('高度射线覆盖不足')
            corridor_issues.append({
                'x_min_m': round(scope['left_m'] + col * scope['cell_m'], 3),
                'x_max_m': round(scope['left_m'] + (col + 1) * scope['cell_m'], 3),
                'z_near_m': round(scope['near_m'] + row * scope['cell_m'], 3),
                'z_far_m': round(scope['near_m'] + (row + 1) * scope['cell_m'], 3),
                'status': str(state[row, col]), 'reasons': why,
                'missing_height_bins': missing_levels,
            })
    picture = np.zeros((*raw.shape, 3), dtype=np.uint8)
    picture[:] = [70, 75, 80]
    picture[valid] = [73, 145, 161]
    picture[(valid) & (depth < scope['far_m'])] = [221, 153, 78]
    stream = io.BytesIO()
    Image.fromarray(picture).save(stream, format='PNG')
    preview = 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')
    synthetic = spec.get('evidence_type') == 'synthetic_first_hit_z16'
    result = {
        'schema': 'spatial-check-result.v2',
        'evidence': 'synthetic-depth-derived' if synthetic else 'depth-derived',
        'synthetic': synthetic,
        'coordinate_frame': 'x正向镜头左、负向镜头右；y正向上；z正向镜头前向地面投影；米',
        'frame_monotonic_s': spec['frame_monotonic_s'],
        'evaluation_mode': spec['evaluation_mode'], 'age_origin': spec['age_origin'],
        'boot_id': spec.get('boot_id'), 'session_id': spec.get('session_id'),
        'evaluation_boot_id': spec.get('evaluation_boot_id'),
        'evaluation_session_id': spec.get('evaluation_session_id'),
        'stage_label': spec.get('stage_label'), 'frame_number': spec.get('frame_number'),
        'sdk_timestamp_ms': spec.get('sdk_timestamp_ms'),
        'sdk_timestamp_domain': spec.get('sdk_timestamp_domain'),
        'reference_ruler': spec.get('reference_ruler'),
        'evaluation_monotonic_s': spec['evaluation_monotonic_s'],
        'max_age_s': spec['max_age_s'],
        'max_age_source': spec['max_age_source'],
        'valid_until_monotonic_s': (spec['frame_monotonic_s'] + spec['max_age_s']
                                    if fresh and spec['evaluation_mode'] == 'live' else None),
        'frame_age_s': round(age, 3),
        'verdict': verdict, 'reason': reason, 'movement_permission': False,
        'body_parameters_status': 'complete_provisional' if body_ready else 'pending',
        'analysis_height_m': analysis_height,
        'required_width_m': round(required, 3) if body_ready else None,
        'body_center_z_range_m': ([round(scope['near_m'] + body['depth_m'] / 2, 3),
                                   round(scope['far_m'] - body['depth_m'] / 2, 3)] if body_ready else None),
        'narrowest_observed_width_m': narrowest,
        'width_kind': '已观测连续空隙下界，网格量化；不等于两物体精确边缘净宽',
        'measured_edge_clearance_m': measured_edge_clearance,
        'measured_edge_clearance_kind': '双侧同一纵深/高度片的最近可见表面点间距；非完整椅边连续净宽',
        'measurement_assumptions': {
            'depth_scale_m_per_unit': scale,
            'z_bin_m': scope['cell_m'], 'height_bin_m': max(0.2, scope['cell_m']),
            'edge_selection': '同一片内深度返回点的横向极值，每侧近边至少三个返回',
            'depth_pose_and_edge_error_bound_m': None,
            'error_status': '深度噪声、安装姿态及真实边缘插值误差尚未经量具标定',
        },
        'boundary_measurements': boundary_measurements,
        'boundary_support_by_layer': boundary_support,
        'boundary_measurement_status': ('双侧可见表面点支持' if boundary_measurements else
                                        '过期无效' if not fresh else '双侧边界证据不足'),
        'row_widths_m': widths, 'row_borders_x_m': borders,
        'blocked_z_m': [round(scope['near_m'] + row * scope['cell_m'], 3) for row in blocked_rows],
        'unknown_z_m': [round(scope['near_m'] + row * scope['cell_m'], 3) for row in unknown_rows],
        'corridor_issues': corridor_issues,
        'segments': [{'z_near_m': round(scope['near_m'] + row * scope['cell_m'], 3),
                      'z_far_m': round(scope['near_m'] + (row + 1) * scope['cell_m'], 3),
                      'observed_gap_lower_bound_m': widths[row],
                      'observed_gap_borders_x_m': borders[row],
                      'body_corridor': '受阻' if row in blocked_rows else '未知' if row in unknown_rows else '已观测'}
                     for row in range(rows)],
        'depth_preview': preview,
        'grid': state.tolist(), 'floor_returns_per_third': floor.tolist(),
        'obstacle_returns': occupied.tolist(), 'ray_counts': rays.tolist(),
        'resolution': {'horizontal_cell_m': scope['cell_m'], 'vertical_cell_m': scope['cell_m'],
                       'cell_source': scope['cell_source'],
                       'horizontal_subcell_m': scope['cell_m'] / 3,
                       'minimum_free_rays_per_voxel_subcell': 1,
                       'minimum_floor_returns_per_subcell': 1,
                       'minimum_obstacle_returns': 3,
                       'floor_tolerance_m': floor_tolerance,
                       'assumption': '射线之间未直接测量；误差和量具容限待实测'},
        'scope': scope, 'body': body,
        'sources': {'depth': spec['depth']['source'], 'depth_file': str(path),
                    'intrinsics': intr['source'], 'camera_to_world': spec['camera_to_world']['source']},
    }
    if ground_validity is not None:
        result['ground_validity'] = dict(ground_validity)
        result['ground_qualified_cells'] = qualified.tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text(encoding='utf-8'),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'非法数字 {value}')))
    result = inspect(spec, args.input.parent)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(result['verdict'], result['reason'])


if __name__ == '__main__':
    main()

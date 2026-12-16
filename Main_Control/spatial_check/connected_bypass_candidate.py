"""仅供测试：从同源原深度建立可撤销的左右整段绕行证据。"""

import hashlib
import json
import math
from pathlib import Path
import time
from collections import deque

import cv2
import numpy as np

from check import inspect, read_input, count_free_rays
from connected_bypass_native import private_inspector, moving_scope_reader, make_counter
from connected_bypass_channels import inspect_channels
from engine import SpatialEngine, rigid, segment_hits_rect, unit, vector


BODY_WIDTH_M = 0.497
BODY_DEPTH_M = 0.245
BODY_HEIGHT_M = 1.78
SIDE_CLEARANCE_M = 0.05
SYSTEM_CLOCK = 'timestamp_domain.system_time'
GLOBAL_CLOCK = 'timestamp_domain.global_time'


def _spec_sha256(spec):
    raw = json.dumps(spec, ensure_ascii=False, sort_keys=True, allow_nan=False,
                     separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def intrinsics_fingerprint(intrinsics):
    """与采集端同一组当前profile字段算指纹，不混入可变说明文字。"""
    keys = ('width', 'height', 'fx', 'fy', 'cx', 'cy',
            'distortion_model', 'coefficients')
    if not isinstance(intrinsics, dict) or any(key not in intrinsics for key in keys):
        raise ValueError('SDK内参指纹字段不完整')
    body = {key: intrinsics[key] for key in keys}
    return _spec_sha256(body)


def _relative_relocalization_valid(ground, spec, pose, task, center_bound, scene_control):
    """仅受控单椅相对注册估计；一致性差是开发预算指标，不是绝对真值误差。"""
    if (not isinstance(task, dict) or not isinstance(center_bound, dict) or
            not isinstance(scene_control, dict) or
            not _number(spec.get('evaluation_monotonic_s')) or
            not ConnectedBypassCandidate._controlled_scene_valid(
                scene_control, spec, None, spec.get('evaluation_monotonic_s'))):
        return False
    reloc = ground.get('relocalization')
    if not isinstance(reloc, dict) or reloc.get('method') != 'VisualMap' or reloc.get('status') != 'verified':
        return False
    if (reloc.get('old_source_epoch') != ground.get('source_epoch') or
            reloc.get('old_reference_epoch') != ground.get('reference_epoch') or
            ground.get('source_anchor_source_epoch') != ground.get('source_epoch') or
            ground.get('source_anchor_reference_epoch') != ground.get('reference_epoch') or
            reloc.get('new_source_epoch') != spec.get('source_epoch') or
            reloc.get('new_reference_epoch') != pose.get('reference_epoch') or
            reloc.get('new_source_frame_id') != spec.get('source_frame_id') or
            not all(isinstance(reloc.get(name), str) and reloc[name]
                    for name in ('old_keyframe_frame_id', 'first_new_frame_id',
                                 'second_new_frame_id', 'new_source_frame_id')) or
            reloc['first_new_frame_id'] == reloc['second_new_frame_id'] or
            not reloc['old_keyframe_frame_id'].startswith(
                f"{ground.get('session_id')}:epoch{ground.get('source_epoch')}:") or
            not all(reloc[name].startswith(
                f"{spec.get('session_id')}:epoch{spec.get('source_epoch')}:")
                    for name in ('first_new_frame_id', 'second_new_frame_id',
                                 'new_source_frame_id')) or
            not isinstance(reloc.get('source'), str) or not reloc['source']):
        return False
    quality = reloc.get('quality')
    if (not isinstance(quality, dict) or
            not _visual_map_quality_ok(quality.get('direct_pnp')) or
            not _visual_map_quality_ok(quality.get('second_view_independent'))):
        return False
    difference = quality.get('consistency_disagreement')
    if (not isinstance(difference, dict) or
            not _number(difference.get('translation_m')) or
            not _number(difference.get('rotation_deg')) or
            difference['translation_m'] < 0 or not 0 <= difference['rotation_deg'] <= 65 or
            not _number(reloc.get('field_error_budget_m')) or
            not 0 <= reloc['field_error_budget_m'] <= center_bound.get('geometry_error_m', -1) or
            not isinstance(reloc.get('field_error_budget_source'), str) or
            not reloc['field_error_budget_source']):
        return False
    grid = task.get('map_scope')
    if not isinstance(grid, dict) or not all(_number(grid.get(key)) for key in
                                             ('x_min_m', 'x_max_m', 'z_min_m', 'z_max_m')):
        return False
    max_radius = max(math.hypot(x, z) for x in (grid['x_min_m'], grid['x_max_m'])
                     for z in (grid['z_min_m'], grid['z_max_m']))
    consistency_metric = (difference['translation_m'] + max_radius *
                          math.sin(math.radians(difference['rotation_deg'])))
    if consistency_metric > reloc['field_error_budget_m']:
        return False
    try:
        old_ground = rigid(ground['source_anchor_ground_matrix'], '原量测地面锚')
        old_from_new = rigid(reloc['T_old_anchor_new_anchor'], 'VisualMap旧锚到新锚')
        declared_new = rigid(ground['anchor_ground_matrix'], '当前重定位地面锚')
        calculated_new = np.linalg.inv(old_from_new) @ old_ground
        if (np.linalg.norm(declared_new[:3, 3] - calculated_new[:3, 3]) > 1e-3 or
                np.linalg.norm(declared_new[:3, :3] - calculated_new[:3, :3]) > 1e-3):
            return False
        old_forward = unit(reloc['old_task_forward_anchor'], '原已确认任务轴')
        new_forward = unit(task['task_forward_anchor'], '当前继承任务轴')
        expected_forward = unit(np.linalg.inv(old_from_new)[:3, :3] @ old_forward,
                                '注册后的任务轴')
        if np.linalg.norm(expected_forward - new_forward) > 1e-3:
            return False
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError):
        return False
    return True


def _wearable_ground_binding_valid(ground, spec, pose, task=None,
                                   center_bound=None, scene_control=None):
    if not isinstance(ground, dict) or not isinstance(pose, dict):
        return False
    depth = spec.get('depth')
    if not isinstance(depth, dict):
        return False
    try:
        rigid(ground['anchor_ground_matrix'], '锁定地面锚')
        profile_match = (
            ground.get('depth_intrinsics_sha256') == intrinsics_fingerprint(spec['intrinsics'])
            and ground.get('color_intrinsics_sha256') == intrinsics_fingerprint(
                spec['color_intrinsics']))
    except (ValueError, KeyError, TypeError):
        return False
    raw_sha = ground.get('depth_sha256')
    if not isinstance(raw_sha, str) or len(raw_sha) != 64 or any(
            char not in '0123456789abcdefABCDEF' for char in raw_sha):
        return False
    clock_binding = (ground.get('boot_id') == spec.get('boot_id') if spec.get('boot_id') else
                     isinstance(spec.get('recording_context_id'), str) and
                     ground.get('recording_context_id') == spec.get('recording_context_id'))
    original_source_ok = (ground.get('verification_status') == 'verified'
            and isinstance(ground.get('anchor_ground_source'), str)
            and bool(ground['anchor_ground_source'])
            and isinstance(ground.get('verification_method'), str)
            and bool(ground['verification_method'])
            and ground.get('session_id') == spec.get('session_id')
            and clock_binding and profile_match
            and isinstance(depth.get('serial'), str) and bool(depth['serial'])
            and ground.get('device_serial') == depth['serial'])
    if not original_source_ok:
        return False
    if (ground.get('source_epoch') == spec.get('source_epoch') and
            ground.get('reference_epoch') == pose.get('reference_epoch')):
        return True
    return _relative_relocalization_valid(ground, spec, pose, task,
                                          center_bound, scene_control)


def _center_bound_binding_valid(bound, spec, pose):
    if not isinstance(bound, dict) or bound.get('source_kind') != 'wearable_measured_bound':
        return False
    depth = spec.get('depth')
    if not isinstance(depth, dict):
        return False
    if (bound.get('status') != 'verified' or
            bound.get('device_serial') != depth.get('serial') or
            bound.get('boot_id') != spec.get('boot_id') or
            bound.get('valid_scope') != 'full_wearable_head_motion'):
        return False
    try:
        depth_fingerprint = intrinsics_fingerprint(spec['intrinsics'])
        color_fingerprint = intrinsics_fingerprint(spec['color_intrinsics'])
    except (ValueError, KeyError, TypeError):
        return False
    if (bound.get('depth_intrinsics_sha256') != depth_fingerprint or
            bound.get('color_intrinsics_sha256') != color_fingerprint):
        return False
    same_epoch = (bound.get('session_id') == spec.get('session_id') and
                  bound.get('source_epoch') == spec.get('source_epoch') and
                  bound.get('reference_epoch') == pose.get('reference_epoch'))
    if same_epoch:
        return True
    continuity = spec.get('wearing_continuity')
    if (isinstance(continuity, dict) and
            continuity.get('status') == 'same_worn_session' and
            continuity.get('source') == 'retained_live_capture' and
            continuity.get('wearing_change_observed') is False and
            continuity.get('boot_id') == spec.get('boot_id') == bound.get('boot_id') and
            continuity.get('session_id') == spec.get('session_id') == bound.get('session_id') and
            continuity.get('source_capture') == spec.get('source_capture') and
            continuity.get('device_serial') == depth.get('serial') and
            continuity.get('from_source_epoch') == bound.get('source_epoch') and
            continuity.get('to_source_epoch') == spec.get('source_epoch') and
            bound.get('depth_intrinsics_sha256') == depth_fingerprint and
            bound.get('color_intrinsics_sha256') == color_fingerprint):
        return True
    # 跨轮只复用同一实际穿戴装配/贴合档案；UI运行号不能替代这两个身份。
    return (isinstance(bound.get('mount_id'), str) and bool(bound['mount_id'])
            and isinstance(bound.get('wearing_fit_id'), str) and bool(bound['wearing_fit_id'])
            and bound['mount_id'] == spec.get('wearing_mount_id')
            and bound['wearing_fit_id'] == spec.get('wearing_fit_id'))


def _visual_map_quality_ok(quality):
    if not isinstance(quality, dict) or quality.get('reason') != 'ok':
        return False
    span = quality.get('inlier_span_px')
    return (all(_number(quality.get(key)) for key in
                ('inliers', 'inlier_ratio', 'reprojection_median_px',
                 'depth_residual_median_m', 'translation_m', 'rotation_deg'))
            and isinstance(span, (list, tuple)) and len(span) == 2
            and all(_number(value) for value in span)
            and quality['inliers'] >= 12 and quality['inlier_ratio'] >= .35
            and quality['reprojection_median_px'] <= 1.8
            and quality['depth_residual_median_m'] <= .3
            and min(span) >= 35 and quality['translation_m'] <= 1.5
            and quality['rotation_deg'] <= 65)


def _registration_summary(spec, task):
    ground = spec['camera_to_world']
    if ground.get('source_kind') == 'synthetic_fixture':
        return {'mode': 'synthetic_fixture', 'relative_only': False}
    if ground.get('source_epoch') == spec.get('source_epoch'):
        return {'mode': 'direct_measured_ground_current_epoch',
                'source_epoch': ground.get('source_epoch'),
                'relative_only': False}
    reloc = ground['relocalization']
    difference = reloc['quality']['consistency_disagreement']
    grid = task['map_scope']
    radius = max(math.hypot(x, z) for x in (grid['x_min_m'], grid['x_max_m'])
                 for z in (grid['z_min_m'], grid['z_max_m']))
    metric = difference['translation_m'] + radius * math.sin(math.radians(difference['rotation_deg']))
    return {'mode': 'controlled_visual_map_relative_registration',
            'old_floor_source_epoch': ground['source_epoch'],
            'new_source_epoch': spec['source_epoch'],
            'new_reference_epoch': reloc['new_reference_epoch'],
            'source': reloc['source'],
            'consistency_metric_m': metric,
            'field_error_budget_m': reloc['field_error_budget_m'],
            'relative_only': True,
            'not_absolute_accuracy_truth': True}


def _depth_path(spec, base):
    png = spec['depth']['png']
    if not isinstance(png, str) or not png:
        raise ValueError('原深度路径缺失')
    return (Path(base) / png).resolve()


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _current_boot_id():
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
    except OSError:
        return None


def _result_sha256(result, *, include_rays=True):
    digest = hashlib.sha256()
    keys = ['grid', 'floor_returns_per_third', 'obstacle_returns']
    if include_rays:
        keys.append('ray_counts')
    for optional in ('negative_ground_returns', 'candidate_floor_returns_per_third'):
        if optional in result:
            keys.append(optional)
    if not include_rays and 'sampled_ray_counts' in result:
        keys.append('sampled_ray_counts')
    for key in keys:
        values = np.asarray(result[key])
        if key == 'grid':
            values = np.asarray(values, dtype='<U3')
        else:
            values = np.asarray(values, dtype=np.int32)
        digest.update(key.encode('ascii'))
        digest.update(str(values.shape).encode('ascii'))
        digest.update(values.tobytes())
    return digest.hexdigest()


def make_checked_frame(spec, base, *, inspector=inspect, inspector_backend='python_original'):
    """同一原Z16检查一次，前后固定文件与输入身份，供障碍提取和候选共用。"""
    path = _depth_path(spec, base)
    before = _file_sha256(path)
    result = inspector(spec, Path(base))
    if _file_sha256(path) != before:
        raise ValueError('原深度文件在检查期间改变')
    return {'schema': 'checked-spatial-frame.v1', 'spec_sha256': _spec_sha256(spec),
            'depth_sha256': before, 'result_sha256': _result_sha256(result),
            'inspector_backend': inspector_backend, 'result': result}


def make_checked_endpoints(spec, base, *, sample_counter=None):
    """只签当前原端点、三分地面和低地反证；绝不伪造全高空闲射线。"""
    path = _depth_path(spec, base)
    before = _file_sha256(path)
    phase = ((spec['frame_number'] % 4, (spec['frame_number'] // 4) % 4)
             if sample_counter is not None else None)
    result = inspect_channels(spec, Path(base), ray_counter=sample_counter,
        input_reader=lambda s, b: moving_scope_reader(s, b, input_reader=read_input),
        array_channels=True, include_rays=False, sample_free_phase=phase)
    if _file_sha256(path) != before:
        raise ValueError('原深度文件在端点快检期间改变')
    return {'schema': 'checked-spatial-endpoints.v1',
        'spec_sha256': _spec_sha256(spec), 'depth_sha256': before,
        'result_sha256': _result_sha256(result, include_rays=False),
        'inspector_backend': 'original_z16_endpoints_no_free_rays',
        'result': result}


def _checked_result(spec, base, checked, *, allow_endpoint=False):
    endpoint = isinstance(checked, dict) and checked.get('schema') == 'checked-spatial-endpoints.v1'
    if (not isinstance(checked, dict) or
            checked.get('schema') not in (('checked-spatial-frame.v1',
                'checked-spatial-endpoints.v1') if allow_endpoint else
                ('checked-spatial-frame.v1',))
            or checked.get('spec_sha256') != _spec_sha256(spec)
            or checked.get('depth_sha256') != _file_sha256(_depth_path(spec, base))):
        raise ValueError('已检查空间帧与当前输入或原PNG不匹配')
    result = checked.get('result')
    if (not isinstance(result, dict) or result.get('schema') not in
            (('spatial-check-endpoints.v1',) if endpoint else
             ('spatial-check-result.v2', 'spatial-check-channels.v1')) or
            (endpoint and 'ray_counts' in result) or
            (not endpoint and 'ray_counts' not in result)):
        raise ValueError('已检查空间结果格式无效')
    if 'negative_ground_returns' not in result:
        raise ValueError('当前原深度低地反证通道缺失')
    if (spec.get('camera_to_world', {}).get('ground_expansion_mode') ==
            'controlled_connected_raw' and
            'candidate_floor_returns_per_third' not in result):
        raise ValueError('受控地面邻接原射线通道缺失')
    if checked.get('result_sha256') != _result_sha256(result, include_rays=not endpoint):
        raise ValueError('已检查空间网格或射线内容被修改')
    pairs = (('boot_id', 'boot_id'), ('session_id', 'session_id'),
             ('frame_number', 'frame_number'), ('sdk_timestamp_ms', 'sdk_timestamp_ms'),
             ('sdk_timestamp_domain', 'sdk_timestamp_domain'),
             ('frame_monotonic_s', 'frame_monotonic_s'),
             ('evaluation_monotonic_s', 'evaluation_monotonic_s'),
             ('evaluation_mode', 'evaluation_mode'), ('age_origin', 'age_origin'),
             ('max_age_s', 'max_age_s'))
    if any(result.get(left) != spec.get(right) for left, right in pairs):
        raise ValueError('已检查空间结果的来源或原时刻不匹配')
    sources = result.get('sources', {})
    if (result.get('scope') != spec.get('scope') or result.get('body') != spec.get('body')
            or sources.get('depth_file') != str(_depth_path(spec, base))
            or sources.get('depth') != spec['depth']['source']
            or sources.get('intrinsics') != spec['intrinsics']['source']
            or sources.get('camera_to_world') != spec['camera_to_world']['source']):
        raise ValueError('已检查空间结果的几何或原文件来源不匹配')
    return result


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _intersects(polygon, rectangle, *, closed=True):
    """源格按闭边界计入；视野边仅接触而无面积时不撤销旧整格。"""
    xmin, xmax, zmin, zmax = rectangle
    box = np.array(((xmin, zmin), (xmax, zmin), (xmax, zmax), (xmin, zmax)))
    axes = [np.array((1., 0.)), np.array((0., 1.))]
    axes += [np.array((-(b - a)[1], (b - a)[0])) for a, b in zip(polygon, np.roll(polygon, -1, axis=0))]
    for axis in axes:
        if np.linalg.norm(axis) < 1e-12:
            continue
        a, b = polygon @ axis, box @ axis
        if ((a.max() < b.min() - 1e-10 or b.max() < a.min() - 1e-10) if closed else
                (a.max() <= b.min() + 1e-10 or b.max() <= a.min() + 1e-10)):
            return False
    return True


def _cell_bounds(grid, row, col):
    cell = grid['cell_m']
    x = grid['x_min_m'] + col * cell
    z = grid['z_min_m'] + row * cell
    return x, x + cell, z, z + cell


def _bounds_for_cells(cells, grid):
    if not cells:
        return None
    bounds = [_cell_bounds(grid, row, col) for row, col in cells]
    return [round(min(b[0] for b in bounds), 3), round(max(b[1] for b in bounds), 3),
            round(min(b[2] for b in bounds), 3), round(max(b[3] for b in bounds), 3)]


def _merge_collinear_edges(edges):
    """四段已分组后才合并同向连续轴边；转折点和斜向端连接保留。"""
    merged = []
    for a, b in edges:
        if merged:
            previous_a, previous_b = merged[-1]
            first = (previous_b[0] - previous_a[0], previous_b[1] - previous_a[1])
            second = (b[0] - a[0], b[1] - a[1])
            same_axis = ((abs(first[1]) < 1e-9 and abs(second[1]) < 1e-9) or
                         (abs(first[0]) < 1e-9 and abs(second[0]) < 1e-9))
            if (previous_b == a and same_axis and
                    first[0] * second[0] + first[1] * second[1] > 0):
                merged[-1] = previous_a, b
                continue
        merged.append((a, b))
    return merged


def _target_states(source, scope, grid, shape, inverse, translation):
    """批量SAT，目标整格覆盖才可写已观测；和逐格闭边算法保持一致。"""
    rows, cols = shape
    iz, ix = np.indices((rows, cols))
    cell = grid['cell_m']
    middle = np.stack((grid['x_min_m'] + (ix + .5) * cell,
                       grid['z_min_m'] + (iz + .5) * cell), axis=-1)
    projected = (middle - translation) @ inverse.T
    edge_x, edge_z = inverse[:, 0] * cell, inverse[:, 1] * cell
    axes = np.array(((1., 0.), (0., 1.),
                     (-edge_x[1], edge_x[0]), (-edge_z[1], edge_z[0])))
    half_projection = (abs(axes @ edge_x) + abs(axes @ edge_z)) / 2
    lower = np.array((scope['left_m'], scope['near_m']))
    upper = np.array((scope['right_m'], scope['far_m']))
    scope_center = (upper + lower) / 2
    intersects_scope = np.all(abs((projected - scope_center) @ axes.T) <
                              half_projection + abs(axes) @ ((upper - lower) / 2) - 1e-10, axis=2)
    full = np.all(projected - half_projection[:2] >= lower - 1e-9, axis=2) & (
        np.all(projected + half_projection[:2] <= upper + 1e-9, axis=2))
    source_cell = scope['cell_m']
    source_index = np.floor((projected - lower) / source_cell).astype(int)
    limit = np.ceil(half_projection[:2] / source_cell + .5 + 1e-8).astype(int)
    radius_sum = half_projection + abs(axes).sum(axis=1) * source_cell / 2
    touched = np.zeros((rows, cols), bool)
    unknown = np.zeros_like(touched)
    blocked = np.zeros_like(touched)
    for dz in range(-limit[1], limit[1] + 1):
        for dx in range(-limit[0], limit[0] + 1):
            sr = source_index[:, :, 1] + dz
            sc = source_index[:, :, 0] + dx
            eligible = (intersects_scope & (sr >= 0) & (sr < source.shape[0]) &
                        (sc >= 0) & (sc < source.shape[1]))
            if not np.any(eligible):
                continue
            neighbor_center = lower + (np.stack((sc, sr), axis=-1) + .5) * source_cell
            hit = eligible & np.all(abs((projected - neighbor_center) @ axes.T) <= radius_sum + 1e-10,
                                    axis=2)
            row, col = np.nonzero(hit)
            src = source[sr[row, col], sc[row, col]]
            touched[row, col] = True
            unknown[row, col] |= src == '未知'
            blocked[row, col] |= src == '受阻'
    return np.select((~intersects_scope, blocked, unknown | ~touched, ~full),
                     ('无交集', '受阻', '未知', 'partial_scope'), default='已观测')


def _target_occupied_mask(source_mask, scope, grid, shape, inverse, translation):
    """只投影本帧确有回波的源格外接域，域外不可能成为受阻目标格。"""
    output = np.zeros(shape, dtype=bool)
    source_rows, source_cols = np.nonzero(source_mask)
    if len(source_rows) == 0:
        return output
    cell = scope['cell_m']
    x0 = scope['left_m'] + source_cols.min() * cell
    x1 = scope['left_m'] + (source_cols.max() + 1) * cell
    z0 = scope['near_m'] + source_rows.min() * cell
    z1 = scope['near_m'] + (source_rows.max() + 1) * cell
    corners = np.array(((x0, z0), (x1, z0), (x1, z1), (x0, z1)))
    projected = corners @ np.linalg.inv(inverse).T + translation
    target_cell = grid['cell_m']
    c0 = max(0, math.floor((projected[:, 0].min() - grid['x_min_m']) /
                           target_cell) - 1)
    c1 = min(shape[1], math.ceil((projected[:, 0].max() - grid['x_min_m']) /
                                 target_cell) + 1)
    r0 = max(0, math.floor((projected[:, 1].min() - grid['z_min_m']) /
                           target_cell) - 1)
    r1 = min(shape[0], math.ceil((projected[:, 1].max() - grid['z_min_m']) /
                                 target_cell) + 1)
    if r1 <= r0 or c1 <= c0:
        return output
    source_states = np.full(source_mask.shape, '已观测', dtype='<U3')
    source_states[source_mask] = '受阻'
    subset_grid = dict(grid, x_min_m=grid['x_min_m'] + c0 * target_cell,
                       z_min_m=grid['z_min_m'] + r0 * target_cell)
    output[r0:r1, c0:c1] = (_target_states(source_states, scope, subset_grid,
                                           (r1-r0, c1-c0), inverse,
                                           translation) == '受阻')
    return output


def _target_subcell_layers(source, scope, grid, shape, inverse, translation):
    """逐目标横向三分格精确SAT：同高度层只收整个子格真实射线正证。"""
    rows, cols = shape
    target_cols = cols * 3
    rz, cx = np.indices((rows, target_cols))
    target_width = grid['cell_m'] / 3
    target_depth = grid['cell_m']
    middle = np.stack((grid['x_min_m'] + (cx + .5) * target_width,
                       grid['z_min_m'] + (rz + .5) * target_depth), axis=-1)
    projected = (middle - translation) @ inverse.T
    edge_x = inverse[:, 0] * target_width
    edge_z = inverse[:, 1] * target_depth
    axes = np.array(((1., 0.), (0., 1.),
                     (-edge_x[1], edge_x[0]), (-edge_z[1], edge_z[0])))
    half_projection = (abs(axes @ edge_x) + abs(axes @ edge_z)) / 2
    lower = np.array((scope['left_m'], scope['near_m']))
    upper = np.array((scope['right_m'], scope['far_m']))
    source_width = scope['cell_m'] / 3
    source_depth = scope['cell_m']
    source_half = np.array((source_width / 2, source_depth / 2))
    scope_center = (lower + upper) / 2
    intersects = np.all(abs((projected - scope_center) @ axes.T) <
                        half_projection + abs(axes) @ ((upper - lower) / 2) - 1e-10,
                        axis=2)
    full = (np.all(projected - half_projection[:2] >= lower - 1e-9, axis=2) &
            np.all(projected + half_projection[:2] <= upper + 1e-9, axis=2))
    source_index = np.floor((projected - lower) / np.array((source_width, source_depth))).astype(int)
    limit = np.ceil(half_projection[:2] / np.array((source_width, source_depth)) + .5 + 1e-8).astype(int)
    sum_radius = half_projection + abs(axes) @ source_half
    touched = np.zeros((rows, target_cols), bool)
    supported = np.ones((rows, target_cols, source.shape[2]), bool)
    for dz in range(-limit[1], limit[1] + 1):
        for dx in range(-limit[0], limit[0] + 1):
            sr = source_index[:, :, 1] + dz
            sc = source_index[:, :, 0] + dx
            eligible = (intersects & (sr >= 0) & (sr < source.shape[0]) &
                        (sc >= 0) & (sc < source.shape[1]))
            if not np.any(eligible):
                continue
            neighbor = lower + (np.stack((sc, sr), axis=-1) + .5) * np.array((source_width, source_depth))
            hit = eligible & np.all(abs((projected - neighbor) @ axes.T) < sum_radius - 1e-10,
                                    axis=2)
            row, col = np.nonzero(hit)
            touched[row, col] = True
            supported[row, col] &= source[sr[row, col], sc[row, col], :]
    supported[~full | ~touched] = False
    return supported.reshape(rows, cols, 3, source.shape[2])


def _ground_outside_depth_fov(spec, grid, shape, inverse, translation):
    """全格四角及中心都明确在深度视锥外，才不拿当前缺测覆盖历史地面。"""
    intr = spec['intrinsics']
    if any(abs(float(value)) > 1e-12 for value in intr.get('coefficients', ())):
        return np.zeros(shape, dtype=bool)
    row, col = np.indices(shape)
    cell = grid['cell_m']
    origin = np.stack((grid['x_min_m'] + col * cell,
                       grid['z_min_m'] + row * cell), axis=-1)
    offsets = np.array(((0., 0.), (1., 0.), (1., 1.), (0., 1.), (.5, .5))) * cell
    source_xz = (origin[:, :, None, :] + offsets - translation) @ inverse.T
    to_depth = np.linalg.inv(np.asarray(spec['camera_to_world']['matrix'], dtype=float))
    points = source_xz @ to_depth[:3, [0, 2]].T + to_depth[:3, 3]
    z = points[:, :, :, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = intr['fx'] * points[:, :, :, 0] / z + intr['cx']
        v = intr['fy'] * points[:, :, :, 1] / z + intr['cy']
    return np.all(z <= 0, axis=2) | (np.all(z > 0, axis=2) &
            ((u.max(axis=2) < -2) | (u.min(axis=2) > intr['width'] + 1) |
             (v.max(axis=2) < -2) | (v.min(axis=2) > intr['height'] + 1)))


class _AxisSearch(SpatialEngine):
    """仅搜索四邻轴向边用积分图判断可走；最终证书仍调用原精确sweep。"""

    def __init__(self):
        super().__init__()
        self.states_ref = None
        self.bad_prefix = None

    def sweep(self, a, b, states, grid, half_width, half_depth, visited=None):
        if visited is not None or (a[0] != b[0] and a[1] != b[1]):
            return super().sweep(a, b, states, grid, half_width, half_depth, visited)
        lo_x, hi_x = min(a[0], b[0]) - half_width, max(a[0], b[0]) + half_width
        lo_z, hi_z = min(a[1], b[1]) - half_depth, max(a[1], b[1]) + half_depth
        if (lo_x < grid['x_min_m'] or hi_x > grid['x_max_m'] or
                lo_z < grid['z_min_m'] or hi_z > grid['z_max_m']):
            return '未知', '身体扫掠触及观察图外'
        if states is not self.states_ref:
            self.states_ref = states
            bad = np.asarray(states != '已观测', dtype=np.int32)
            self.bad_prefix = np.pad(bad.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        cell = grid['cell_m']
        eps = 1e-9
        x0 = max(0, math.floor((lo_x - grid['x_min_m']) / cell - eps))
        x1 = min(states.shape[1], math.floor((hi_x - grid['x_min_m']) / cell + eps) + 1)
        z0 = max(0, math.floor((lo_z - grid['z_min_m']) / cell - eps))
        z1 = min(states.shape[0], math.floor((hi_z - grid['z_min_m']) / cell + eps) + 1)
        prefix = self.bad_prefix
        blocked_or_unknown = (prefix[z1, x1] - prefix[z1, x0] - prefix[z0, x1] + prefix[z0, x0])
        return (('未知', '搜索阶段形体区域未全观测') if blocked_or_unknown else
                ('已观测', '轴向整段扫掠有依据'))


class ConnectedBypassCandidate:
    """本轮候选不接正式播放器；任一未知格不产生路径证书。"""

    def __init__(self, *, monotonic_clock=time.monotonic,
                 native_lib_path=None, native_workers=4, current_boot_id=None):
        self.engine = _AxisSearch()
        self.monotonic_clock = monotonic_clock
        self.current_boot_id = current_boot_id if current_boot_id is not None else _current_boot_id()
        self.inspector, self.inspector_backend = private_inspector(
            native_lib_path, native_workers, channels_only=True)
        sample_library = (Path(native_lib_path) if native_lib_path else
            Path(__file__).with_name('libconnected_bypass_rays.so'))
        self.sample_counter = (make_counter(sample_library, 1)
            if sample_library.is_file() else None)
        self.reset()

    def check(self, spec, base):
        """给provider一次原Z16检查结果；update可接同一checked_frame免双算。"""
        return make_checked_frame(spec, base, inspector=self.inspector,
                                  inspector_backend=self.inspector_backend)

    def fast_check(self, spec, base, *, sample_free=False):
        """锁路快核先只读原端点；失败时update退完整射线检查。"""
        return make_checked_endpoints(spec, base,
            sample_counter=self.sample_counter if sample_free else None)

    def prepare_static_refresh(self, spec, base, pose, task, scene, checked,
                               identity_repr):
        """慢线程只算不可变原层；此处不触碰活动地图。"""
        frame = _checked_result(spec, base, checked, allow_endpoint=True)
        grid = task['map_scope']
        rows, cols = self.engine.grid_shape(task)
        _, mapping, translation = self._axes(spec, pose, task)
        inverse = np.linalg.inv(mapping)
        floor = (np.asarray(frame['floor_returns_per_third'], dtype=np.int32) >= 1)
        if spec['camera_to_world'].get('ground_expansion_mode') == 'controlled_connected_raw':
            floor |= (np.asarray(frame['candidate_floor_returns_per_third'],
                                 dtype=np.int32) >= 1)
        ray_key = ('sampled_ray_counts' if checked.get('schema') ==
                   'checked-spatial-endpoints.v1' else 'ray_counts')
        if ray_key not in frame:
            raise ValueError('静态刷新缺原自由射线；不得用端点伪造free')
        rays = np.asarray(frame[ray_key], dtype=np.int32) >= 1
        source_layers = np.concatenate((floor[:, :, :, None],
                                        np.moveaxis(rays, 0, -1)), axis=3)
        covered = _target_subcell_layers(
            source_layers.reshape(source_layers.shape[0],
                                  source_layers.shape[1] * 3, source_layers.shape[3]),
            spec['scope'], grid, (rows, cols), inverse, translation)
        occupied = np.asarray(frame['obstacle_returns'], dtype=np.int32)
        low = np.asarray(frame['negative_ground_returns'], dtype=np.int32)
        veto = _target_occupied_mask((occupied > 0) | (low > 0),
            spec['scope'], grid, (rows, cols), inverse, translation)
        covered[veto] = False
        return {'covered': covered, 'veto': veto, 'identity_repr': identity_repr,
            'scene_id': scene['id'], 'session_id': spec['session_id'],
            'source_epoch': spec['source_epoch'], 'reference_epoch': pose['reference_epoch'],
            'frame_number': spec['frame_number'], 'frame_id': spec['source_frame_id'],
            'observed_s': spec['frame_monotonic_s'], 'source_max_age_s': spec['max_age_s'],
            'scene_valid_until_s': scene['valid_until_s'],
            'static_floor_ttl_s': task['static_floor_ttl_s'],
            'static_free_ttl_s': task['static_free_ttl_s'],
            'raw_depth_sha256': checked['depth_sha256'],
            'pose_T_anchor_camera': pose['T_anchor_camera'],
            'pose_quality': pose.get('quality')}

    def commit_static_refresh(self, prepared, *, now_s):
        """单写者只续仍有效的旧证层；晚件、疑点、失效层一律不复活。"""
        if (self.static_layer_expiry is None or self.control_broken or
                repr(self.identity) != prepared['identity_repr'] or
                self.last_result is None or
                now_s >= prepared['scene_valid_until_s'] or
                not 0 <= now_s - prepared['observed_s'] <= .8 or
                prepared['frame_number'] > self.last_sequence or
                prepared['covered'].shape != self.static_layer_expiry.shape):
            return 0
        observed = prepared['observed_s']
        source_number = prepared['frame_number']
        complete = np.all(self.static_layer_expiry > now_s, axis=(2, 3))
        eligible = np.zeros(complete.shape, dtype=bool)
        for key, old in self.cells.items():
            if (old.get('state') == '已观测' and
                    old.get('support_kind') == 'controlled_static_free_memory' and
                    old.get('static_free_source_frame_id') and
                    key not in self.pending_sparse_since and
                    complete[key] and not prepared['veto'][key] and
                    key in self.floor_cells and key in self.static_free_cells):
                eligible[key] = True
        writable = (prepared['covered'] & eligible[:, :, None, None] &
            (self.static_layer_last_observed < observed))
        touched = np.any(writable, axis=(2, 3))
        if not np.any(touched):
            return 0
        existing = self.static_layer_source_records.get(source_number)
        if existing is not None and (
                existing.get('frame_id') != prepared['frame_id'] or
                existing.get('raw_depth_sha256') != prepared['raw_depth_sha256'] or
                existing.get('observed_s') != observed or
                existing.get('pose_T_anchor_camera') != prepared['pose_T_anchor_camera']):
            return 0
        self.static_layer_source_records[source_number] = {
            'frame_id': prepared['frame_id'],
            'raw_depth_sha256': prepared['raw_depth_sha256'],
            'pose_T_anchor_camera': prepared['pose_T_anchor_camera'],
            'pose_quality': prepared['pose_quality'],
            'observed_s': observed,
            'original_dynamic_deadline_s': observed + prepared['source_max_age_s']}
        expiry_values = np.where(np.arange(self.static_layer_expiry.shape[3]) == 0,
            min(observed + prepared['static_floor_ttl_s'],
                prepared['scene_valid_until_s']),
            min(observed + prepared['static_free_ttl_s'],
                prepared['scene_valid_until_s']))
        self.static_layer_expiry[writable] = np.broadcast_to(
            expiry_values, self.static_layer_expiry.shape)[writable]
        self.static_layer_source[writable] = source_number
        self.static_layer_last_observed[writable] = observed
        self.static_layer_original_deadline[writable] = (
            observed + prepared['source_max_age_s'])
        latest_sources = self.static_layer_source.max(axis=(2, 3))
        floor_sources = self.static_layer_source[:, :, :, 0].max(axis=2)
        floor_expiries = self.static_layer_expiry[:, :, :, 0].min(axis=2)
        free_expiries = self.static_layer_expiry.min(axis=(2, 3))
        floor_lasts = self.static_layer_last_observed[:, :, :, 0].max(axis=2)
        free_lasts = self.static_layer_last_observed.max(axis=(2, 3))
        old_deadlines = self.static_layer_original_deadline.min(axis=(2, 3))
        count = 0
        for row, col in np.argwhere(touched):
            key = int(row), int(col)
            latest_record = self.static_layer_source_records.get(int(latest_sources[key]))
            floor_record = self.static_layer_source_records.get(int(floor_sources[key]))
            if latest_record is None or floor_record is None:
                continue
            floor = self.floor_cells[key]
            static = self.static_free_cells[key]
            old = self.cells[key]
            floor.update(source_frame_id=floor_record['frame_id'],
                raw_depth_sha256=floor_record['raw_depth_sha256'],
                last_observed_s=float(floor_lasts[key]),
                expires_at_s=float(floor_expiries[key]))
            static.update(source_frame_id=latest_record['frame_id'],
                raw_depth_sha256=latest_record['raw_depth_sha256'],
                last_observed_s=float(free_lasts[key]),
                original_dynamic_deadline_s=float(old_deadlines[key]),
                static_expires_at_s=float(free_expiries[key]),
                capture_pose_frame_id=latest_record['frame_id'],
                capture_pose_T_anchor_camera=latest_record['pose_T_anchor_camera'],
                capture_pose_quality=latest_record['pose_quality'])
            old.update(source_frame_id=latest_record['frame_id'],
                floor_source_frame_id=floor_record['frame_id'],
                floor_raw_depth_sha256=floor_record['raw_depth_sha256'],
                floor_last_observed_s=floor['last_observed_s'],
                floor_expires_at_s=floor['expires_at_s'],
                static_free_source_frame_id=latest_record['frame_id'],
                static_free_raw_depth_sha256=latest_record['raw_depth_sha256'],
                static_free_last_observed_s=static['last_observed_s'],
                static_free_original_dynamic_deadline_s=static['original_dynamic_deadline_s'],
                static_free_capture_pose_frame_id=latest_record['frame_id'],
                static_free_capture_pose_T_anchor_camera=latest_record['pose_T_anchor_camera'],
                static_free_capture_pose_quality=latest_record['pose_quality'],
                static_free_expires_at_s=static['static_expires_at_s'],
                expires_at_s=min(floor['expires_at_s'], static['static_expires_at_s']))
            count += 1
        return count

    def observe_frame(self, spec, base, pose, task, center_bound,
                      checked_frame=None, scene_control=None):
        """无障碍时只把真实地面/全高射线入同锚图；不造椅体或路径。"""
        if not isinstance(spec, dict):
            raise ValueError('原空间帧须为对象')
        try:
            if (not isinstance(pose, dict) or pose.get('tracking') != 'tracking' or
                    pose.get('T_anchor_camera') is None or
                    pose.get('evidence_mode') != spec.get('evaluation_mode') or
                    pose.get('source_capture') != spec.get('source_capture') or
                    pose.get('stream_id') != spec.get('stream_id') or
                    pose.get('source_epoch') != spec.get('source_epoch') or
                    pose.get('frame_id') != spec.get('source_frame_id') or
                    pose.get('depth_frame_id') != spec.get('frame_number') or
                    not isinstance(pose.get('rgb_frame_id'), int) or
                    isinstance(pose.get('rgb_frame_id'), bool) or
                    not isinstance(pose.get('reference_epoch'), int) or
                    isinstance(pose.get('reference_epoch'), bool)):
                raise ValueError('无障碍预观测缺同源有效局部位姿')
            ground = spec.get('camera_to_world')
            extrinsic = spec.get('rgb_from_depth')
            if (not isinstance(ground, dict) or
                    ground.get('source_kind') not in ('wearable_calibrated', 'synthetic_fixture') or
                    not ground.get('version') or
                    (ground['source_kind'] == 'wearable_calibrated' and
                     (not isinstance(ground.get('ground_validity'), dict) or
                      not ground['ground_validity'].get('source'))) or
                    not isinstance(extrinsic, dict) or
                    extrinsic.get('source_kind') not in ('sdk_current_profile', 'synthetic_fixture') or
                    not extrinsic.get('version') or extrinsic.get('matrix') is None):
                raise ValueError('无障碍预观测缺佩戴地面或本次RGB/Z16外参')
            if ground['source_kind'] == 'wearable_calibrated' and not _wearable_ground_binding_valid(
                    ground, spec, pose, task, center_bound, scene_control):
                raise ValueError('无障碍预观测佩戴地面与本会话/epoch/SDK profile未绑定')
            body = spec.get('body')
            if (not isinstance(body, dict) or
                    any(not _number(body.get(k)) for k in ('width_m', 'depth_m', 'height_m', 'clearance_m')) or
                    abs(body['width_m'] - BODY_WIDTH_M) > 1e-6 or
                    abs(body['depth_m'] - BODY_DEPTH_M) > 1e-6 or
                    abs(body['height_m'] - BODY_HEIGHT_M) > 1e-6 or
                    abs(body['clearance_m'] - SIDE_CLEARANCE_M) > 1e-6):
                raise ValueError('无障碍预观测人体试验档案不匹配')
            if (not isinstance(center_bound, dict) or
                    center_bound.get('source_kind') not in ('wearable_measured_bound', 'synthetic_fixture') or
                    not center_bound.get('version') or not center_bound.get('source') or
                    not center_bound.get('valid_scope') or
                    any(not _number(center_bound.get(k)) for k in
                        ('max_offset_m', 'geometry_error_m', 'valid_until_s'))):
                raise ValueError('无障碍预观测缺相机到身体中心偏移上界')
            if (not isinstance(task, dict) or task.get('task_axis_locked') is not True or
                    task.get('reference_epoch') != pose['reference_epoch'] or
                    not task.get('task_id') or not task.get('task_forward_source') or
                    not task.get('goal_source') or not task.get('ground_up_source') or
                    task.get('ground_up_anchor') is None or
                    not _number(task.get('ground_up_tolerance_deg')) or
                    not 0 <= task['ground_up_tolerance_deg'] <= 5 or
                    task.get('static_floor_scope') not in ('controlled_single_chair', 'synthetic_fixture') or
                    not _number(task.get('static_floor_ttl_s')) or
                    not task['static_floor_ttl_s'] > 0 or
                    not task.get('static_floor_ttl_source') or
                    not task.get('static_floor_bounds_source') or
                    not isinstance(task.get('static_floor_bounds_xz_m'), (list, tuple)) or
                    len(task['static_floor_bounds_xz_m']) != 4 or
                    not all(_number(v) for v in task['static_floor_bounds_xz_m']) or
                    not (task['static_floor_bounds_xz_m'][0] < task['static_floor_bounds_xz_m'][1]
                             and task['static_floor_bounds_xz_m'][2] < task['static_floor_bounds_xz_m'][3]) or
                    not _number(task.get('max_pose_step_m')) or
                    not task['max_pose_step_m'] > 0 or
                    not _number(task.get('max_pose_turn_deg')) or
                    not 0 < task['max_pose_turn_deg'] < 90 or
                    not task.get('pose_jump_source')):
                raise ValueError('无障碍预观测缺锁定任务图与静态范围来源')
            synthetic = ground['source_kind'] == 'synthetic_fixture'
            if synthetic:
                if (spec.get('evaluation_mode') != 'offline_replay' or
                        extrinsic['source_kind'] != 'synthetic_fixture' or
                        center_bound['source_kind'] != 'synthetic_fixture'):
                    raise ValueError('无障碍预观测混合真实与夹具来源')
            else:
                depth_record = spec.get('depth')
                if (extrinsic['source_kind'] != 'sdk_current_profile' or
                        center_bound['source_kind'] != 'wearable_measured_bound' or
                        not _center_bound_binding_valid(center_bound, spec, pose) or
                        not isinstance(depth_record, dict) or
                        extrinsic.get('device_serial') != depth_record.get('serial') or
                        extrinsic.get('session_id') != spec.get('session_id') or
                        extrinsic.get('depth_intrinsics_sha256') != intrinsics_fingerprint(spec['intrinsics']) or
                        extrinsic.get('color_intrinsics_sha256') != intrinsics_fingerprint(
                            spec['color_intrinsics'])):
                    raise ValueError('无障碍预观测缺同当前SDK profile的serial/内参绑定')
            mode = spec.get('evaluation_mode')
            domain = spec.get('sdk_timestamp_domain')
            if mode not in ('live', 'offline_replay') or domain not in (SYSTEM_CLOCK, GLOBAL_CLOCK):
                raise ValueError('无障碍预观测时钟模式无效')
            boot_known = (isinstance(spec.get('boot_id'), str) and bool(spec['boot_id']) and
                          spec.get('evaluation_boot_id') == spec['boot_id'])
            recorded = (isinstance(spec.get('recording_context_id'), str) and
                        bool(spec['recording_context_id']) and
                        spec.get('source_boot_id_unknown') is True)
            if (spec.get('evaluation_session_id') != spec.get('session_id') or
                    not (boot_known if mode == 'live' else boot_known or recorded) or
                    (mode == 'live' and spec.get('boot_id') != self.current_boot_id)):
                raise ValueError('无障碍预观测缺同boot或原录制时间上下文')
            observed = spec['frame_monotonic_s']
            now = max(spec['evaluation_monotonic_s'], self.monotonic_clock()) if mode == 'live' else spec['evaluation_monotonic_s']
            if (not all(_number(v) for v in (observed, now, spec.get('max_age_s'),
                                             spec.get('sdk_timestamp_ms'), pose.get('rgb_timestamp_ms'),
                                             pose.get('valid_until_ms'))) or
                    not isinstance(spec.get('frame_number'), int) or
                    isinstance(spec['frame_number'], bool) or
                    not isinstance(spec.get('source_epoch'), int) or
                    isinstance(spec['source_epoch'], bool) or
                    now < observed or now >= observed + spec['max_age_s'] or
                    pose.get('clock') != domain or
                    abs(pose['rgb_timestamp_ms'] - spec['sdk_timestamp_ms']) > 35 or
                    spec.get('age_origin') != ('host_monotonic' if mode == 'live' else 'offline_injected') or
                    center_bound['max_offset_m'] < 0 or center_bound['geometry_error_m'] < 0 or
                    (center_bound['source_kind'] == 'wearable_measured_bound' and
                     (center_bound['max_offset_m'] <= 0 or
                      center_bound['valid_scope'] != 'full_wearable_head_motion')) or
                    now >= center_bound['valid_until_s']):
                raise ValueError('无障碍预观测原帧时间/配对/上界无效')
            pose_remaining = (pose['valid_until_ms'] - spec['sdk_timestamp_ms']) / 1000
            if pose_remaining <= 0 or now >= observed + pose_remaining:
                raise ValueError('无障碍预观测局部位姿已过期')
            if mode == 'live':
                self._live_sdk_time_valid(spec, pose, now, observed)
            if scene_control is not None:
                if not self._controlled_scene_valid(scene_control, spec, None, now):
                    raise ValueError('无障碍预观测受控单椅场景无效')
                free_bounds = task.get('static_free_bounds_xz_m')
                control_bounds = scene_control['bounds_xz_m']
                if (not _number(task.get('static_free_ttl_s')) or
                        not task['static_free_ttl_s'] > 0 or
                        not task.get('static_free_ttl_source') or
                        not _number(task.get('static_structure_ttl_s')) or
                        not task['static_structure_ttl_s'] > 0 or
                        not task.get('static_structure_ttl_source') or
                        not task.get('static_free_bounds_source') or
                        not isinstance(free_bounds, (list, tuple)) or len(free_bounds) != 4 or
                        not all(_number(v) for v in free_bounds) or
                        not (control_bounds[0] <= free_bounds[0] < free_bounds[1] <= control_bounds[1]
                                 and control_bounds[2] <= free_bounds[2] < free_bounds[3] <= control_bounds[3])):
                    raise ValueError('无障碍预观测静态全高记忆范围或期限无效')
            else:
                free_bounds = None
            key = self._map_identity(spec, pose, task, center_bound, scene_control)
            revoked = self.identity is not None and self.identity != key
            if revoked:
                self.reset()
            if (self.last_sequence is not None and
                    (spec['frame_number'] <= self.last_sequence or
                     pose['rgb_frame_id'] <= self.last_rgb_frame_number or
                     observed <= self.last_time_s)):
                raise ValueError('无障碍预观测旧SDK帧或原时间逆序')
            current_pose = rigid(pose['T_anchor_camera'], 'T_anchor_camera')
            if self.last_pose is not None:
                step = float(np.linalg.norm(current_pose[:3, 3] - self.last_pose[:3, 3]))
                relative = self.last_pose[:3, :3].T @ current_pose[:3, :3]
                turn = math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
                if step > task['max_pose_step_m'] or turn > task['max_pose_turn_deg']:
                    raise ValueError('无障碍预观测位姿跳变超界')
            start_center, mapping, translation = self._axes(spec, pose, task)
            grid = task['map_scope']
            self.engine.grid_shape(task)
            if abs(grid['cell_m'] - spec['scope']['cell_m']) > 1e-6:
                raise ValueError('无障碍预观测任务格与原深度格不一致')
            checked = checked_frame if checked_frame is not None else self.check(spec, base)
            frame = _checked_result(spec, base, checked)
            if frame['frame_age_s'] < 0 or (frame['verdict'] == '未知' and '过期' in frame['reason']):
                raise ValueError('无障碍预观测原检查已过期')
            dynamic_expiry = min(observed + spec['max_age_s'], observed + pose_remaining,
                                 center_bound['valid_until_s'],
                                 scene_control['valid_until_s'] if scene_control else math.inf)
            previous_route = bool(self.locked_paths)
            self.last_result = {'source_frame_id': spec['source_frame_id']}
            states = self._fuse(frame, spec, grid, mapping, translation, dynamic_expiry,
                                (task['static_floor_ttl_s'] if scene_control else
                                 min(task['static_floor_ttl_s'], spec['max_age_s'])),
                                task['static_floor_bounds_xz_m'], scene_control,
                                task['static_free_ttl_s'] if scene_control else 0,
                                free_bounds, pose, now, checked.get('depth_sha256'))
            if self.control_broken:
                raise ValueError('无障碍预观测发现受控静态空闲区新增阻挡')
            radius = math.hypot(BODY_WIDTH_M / 2 + SIDE_CLEARANCE_M,
                                BODY_DEPTH_M / 2 + SIDE_CLEARANCE_M) + (
                                    center_bound['max_offset_m'] + center_bound['geometry_error_m'])
            circle_cells = set()
            circle_status, circle_reason = self.engine.sweep(
                start_center, start_center, states, grid, radius, radius, circle_cells)
            unknown_circle = {key for key in circle_cells if states[key] == '未知'}
            blocked_circle = {key for key in circle_cells if states[key] == '受阻'}
            circle_expiry = (min((self.cells[key]['expires_at_s'] for key in circle_cells),
                                 default=None) if circle_status == '已观测' else None)
            if circle_expiry is not None:
                circle_expiry = min(circle_expiry, dynamic_expiry)
            self.identity = key
            self.last_sequence = spec['frame_number']
            self.last_rgb_frame_number = pose['rgb_frame_id']
            self.last_time_s = observed
            self.last_pose = current_pose
            self.locked_paths.clear()
            self.last_obstacle_signature = None
            if mode == 'live':
                final_now = self.monotonic_clock()
                self._live_sdk_time_valid(spec, pose, final_now, observed)
                if final_now >= dynamic_expiry:
                    raise ValueError('无障碍预观测计算完成时原动态依据已过期')
            result = self._unknown(spec, '原帧已入同锚图；无障碍不选左右',
                                   [{'segment': 'all', 'reason': 'obstacle_not_selected',
                                     'xz_range_m': None}], revoke=revoked or previous_route)
            result['status'] = 'observed_only'
            result['reference_epoch'] = pose['reference_epoch']
            result['observed_cells'] = int(np.count_nonzero(states == '已观测'))
            result['static_free_cells'] = len(self.static_free_cells)
            result['start_circle'] = {
                'status': circle_status, 'reason': circle_reason,
                'nominal_center_xz_m': [float(v) for v in start_center],
                'effective_radius_m': radius,
                'swept_cells': len(circle_cells),
                'unknown_xz_range_m': _bounds_for_cells(unknown_circle, grid),
                'blocked_xz_range_m': _bounds_for_cells(blocked_circle, grid),
                'earliest_expiry_s': circle_expiry,
                'conditional_on_controlled_static_scene': any(
                    self.cells[key]['support_kind'] == 'controlled_static_free_memory'
                    for key in circle_cells if key in self.cells),
                'source_frame_ids': sorted({self.cells[key]['source_frame_id']
                                            for key in circle_cells if key in self.cells and
                                            self.cells[key]['source_frame_id'] is not None}),
                'evidence_cells': [
                    {'row': row, 'col': col,
                     'support_kind': self.cells[(row, col)]['support_kind'],
                     'floor_frame_id': self.cells[(row, col)]['floor_source_frame_id'],
                     'floor_raw_depth_sha256': self.cells[(row, col)]['floor_raw_depth_sha256'],
                     'dynamic_frame_id': self.cells[(row, col)]['dynamic_source_frame_id'],
                     'dynamic_raw_depth_sha256': self.cells[(row, col)]['dynamic_raw_depth_sha256'],
                     'static_free_frame_id': self.cells[(row, col)]['static_free_source_frame_id'],
                     'static_free_original_dynamic_deadline_s': self.cells[(row, col)][
                         'static_free_original_dynamic_deadline_s'],
                     'expires_at_s': self.cells[(row, col)]['expires_at_s']}
                    for row, col in sorted(circle_cells) if (row, col) in self.cells],
            }
            result['controlled_scene_id'] = scene_control['id'] if scene_control else None
            result['ground_registration'] = _registration_summary(spec, task)
            result['inspector_backend'] = checked.get('inspector_backend')
            return result
        except (ValueError, KeyError, TypeError, IndexError, OSError,
                np.linalg.LinAlgError) as error:
            self.reset()
            return self._unknown(spec, f'预观测拒绝：{error}',
                                 [{'segment': 'all', 'reason': str(error), 'xz_range_m': None}],
                                 revoke=True)

    def reset(self):
        self.cells = {}
        self.floor_cells = {}
        self.dynamic_cells = {}
        self.static_free_cells = {}
        self.static_layer_expiry = None
        self.static_layer_source = None
        self.static_layer_first_observed = None
        self.static_layer_last_observed = None
        self.static_layer_original_deadline = None
        self.static_layer_source_records = {}
        self.floor_candidate_first_seq = None
        self.floor_candidate_first_time = None
        self.current_suspect_cells = set()
        self.pending_sparse_since = {}
        self.obstacle_record = None
        self.bound_obstacle_id = None
        self.control_broken = False
        self.control_broken_cells = []
        self.last_obstacle_signature = None
        self.last_goal_signature = None
        self.scene_control_expiry = None
        self.locked_paths = {}
        self.identity = None
        self.last_sequence = None
        self.last_rgb_frame_number = None
        self.last_time_s = None
        self.last_pose = None
        self.last_result = None

    def _unknown(self, spec, reason, missing, *, revoke=False):
        side = lambda direction: {'status': 'unknown', 'path_center_xz_m': None,
                                  'segments': {}, 'certificate': None,
                                  'missing': [dict(item, side=direction) for item in missing]}
        result = {'schema': 'local-bypass-evidence.v1', 'status': 'unknown',
                  'session_id': spec.get('session_id'), 'source_epoch': spec.get('source_epoch'),
                  'source_frame_id': spec.get('source_frame_id'), 'sequence': spec.get('frame_number'),
                  'boot_id': spec.get('boot_id'),
                  'recording_context_id': spec.get('recording_context_id'),
                  'source_boot_id_unknown': spec.get('source_boot_id_unknown') is True,
                  'sdk_clock_domain': spec.get('sdk_timestamp_domain'),
                  'deadline_clock_domain': ('host_monotonic_same_boot' if spec.get('evaluation_mode') == 'live'
                                            else 'recorded_monotonic_context'),
                  'observed_at_monotonic_s': spec.get('frame_monotonic_s'),
                  'evaluated_at_monotonic_s': spec.get('evaluation_monotonic_s'),
                  'source_valid_until_monotonic_s': (spec.get('frame_monotonic_s', 0) + spec.get('max_age_s', 0)
                                           if _number(spec.get('frame_monotonic_s')) and _number(spec.get('max_age_s')) else None),
                  'valid_until_monotonic_s': None, 'reference_epoch': None,
                  'coordinate_frame': 'task_ground_x_left_z_forward',
                  'reason': reason, 'left': side('left'), 'right': side('right'),
                  'movement_permission': False, 'revoke_previous': revoke,
                  'evidence_type': ('synthetic_fixture' if
                      spec.get('evaluation_mode') == 'offline_replay' and
                      spec.get('evidence_type') == 'synthetic_first_hit_z16'
                      else 'saved_or_live_depth')}
        self.last_result = result
        return result

    def invalidate(self, now_monotonic_s, *, session_id, source_epoch,
                   boot_id=None, recording_context_id=None):
        """无新帧时仅按同boot的原单调时钟撤销，不借SDK绝对时间续期。"""
        result = self.last_result
        if result is None:
            return None
        same_context = (boot_id == result['boot_id'] if result['boot_id'] is not None else
                        result['recording_context_id'] is not None and
                        recording_context_id == result['recording_context_id'])
        if (not same_context or session_id != result['session_id']
                or source_epoch != result['source_epoch'] or not _number(now_monotonic_s)
                or not _number(result.get('observed_at_monotonic_s'))
                or now_monotonic_s < result['observed_at_monotonic_s']):
            spec = {'session_id': result['session_id'], 'source_epoch': result['source_epoch'],
                    'source_frame_id': result['source_frame_id'], 'frame_number': result['sequence'],
                    'boot_id': result['boot_id'], 'sdk_timestamp_domain': result['sdk_clock_domain'],
                    'recording_context_id': result['recording_context_id'],
                    'source_boot_id_unknown': result['source_boot_id_unknown'],
                    'evaluation_mode': ('live' if result['deadline_clock_domain'] == 'host_monotonic_same_boot'
                                        else 'offline_replay'),
                    'frame_monotonic_s': result['observed_at_monotonic_s']}
            self.reset()
            return self._unknown(spec, '来源或单调时钟改变',
                                 [{'segment': 'all', 'reason': 'source_or_clock_changed', 'xz_range_m': None}], revoke=True)
        if self.scene_control_expiry is not None and now_monotonic_s >= self.scene_control_expiry:
            spec = {'session_id': result['session_id'], 'source_epoch': result['source_epoch'],
                    'source_frame_id': result['source_frame_id'], 'frame_number': result['sequence'],
                    'boot_id': result['boot_id'], 'sdk_timestamp_domain': result['sdk_clock_domain'],
                    'recording_context_id': result['recording_context_id'],
                    'source_boot_id_unknown': result['source_boot_id_unknown'],
                    'evaluation_mode': ('live' if result['deadline_clock_domain'] == 'host_monotonic_same_boot'
                                        else 'offline_replay'),
                    'frame_monotonic_s': result['observed_at_monotonic_s']}
            self.reset()
            return self._unknown(spec, '受控静态场景原期限已过',
                                 [{'segment': 'all', 'reason': 'controlled_scene_expired',
                                   'xz_range_m': None}], revoke=True)
        deadline = (result['valid_until_monotonic_s'] if result['valid_until_monotonic_s'] is not None
                    else result['source_valid_until_monotonic_s'])
        if deadline is not None and now_monotonic_s >= deadline:
            spec = {'session_id': result['session_id'], 'source_epoch': result['source_epoch'],
                    'source_frame_id': result['source_frame_id'], 'frame_number': result['sequence'],
                    'boot_id': result['boot_id'], 'sdk_timestamp_domain': result['sdk_clock_domain'],
                    'recording_context_id': result['recording_context_id'],
                    'source_boot_id_unknown': result['source_boot_id_unknown'],
                    'evaluation_mode': ('live' if result['deadline_clock_domain'] == 'host_monotonic_same_boot'
                                        else 'offline_replay'),
                    'frame_monotonic_s': result['observed_at_monotonic_s']}
            if self.scene_control_expiry is not None:
                # 原动态证书到期即撤；同锚静态原格保留到自身/场景期限，等待新帧重核。
                self.dynamic_cells.clear()
                self.cells.clear()
                result = self._unknown(spec, '当前动态依据已过期，保留有界静态原格待新帧',
                                       [{'segment': 'all', 'reason': 'source_expired',
                                         'xz_range_m': None}], revoke=True)
                result['static_memory_retained_without_permission'] = True
                return result
            self.reset()
            return self._unknown(spec, '原空间依据已过期',
                                 [{'segment': 'all', 'reason': 'source_expired', 'xz_range_m': None}], revoke=True)
        return None

    @staticmethod
    def _axes(spec, pose, task):
        t_anchor_camera = rigid(pose['T_anchor_camera'], 'T_anchor_camera')
        # 位姿以RGB光心为源；原生Z16和地面标定以depth光心为源。
        t_rgb_depth = rigid(spec['rgb_from_depth']['matrix'], 'T_rgb_depth')
        t_anchor_depth = t_anchor_camera @ t_rgb_depth
        t_camera_ground = rigid(spec['camera_to_world']['matrix'], 'camera_to_world')
        t_anchor_ground = t_anchor_depth @ np.linalg.inv(t_camera_ground)
        if spec['camera_to_world'].get('source_kind') == 'wearable_calibrated':
            expected_anchor = rigid(spec['camera_to_world']['anchor_ground_matrix'],
                                    '锁定地面锚')
            if (np.linalg.norm(t_anchor_ground[:3, 3] - expected_anchor[:3, 3]) > 1e-3 or
                    np.linalg.norm(t_anchor_ground[:3, :3] - expected_anchor[:3, :3]) > 1e-3):
                raise ValueError('当前原深度地面变换与锁定地面锚不一致')
        current_up = unit(t_anchor_ground[:3, 1], '当前地面向上')
        up = unit(task['ground_up_anchor'], '锁定地面向上')
        disagreement = math.degrees(math.acos(float(np.clip(np.dot(current_up, up), -1, 1))))
        if disagreement > task['ground_up_tolerance_deg']:
            raise ValueError('当前地面法向与锁定任务地面不一致')
        forward = unit(task['task_forward_anchor'], '任务前向')
        forward = unit(forward - up * np.dot(up, forward), '地面任务前向')
        lateral = unit(np.cross(up, forward), '任务左侧')
        origin = vector(task['origin_anchor_m'], '任务原点')
        camera_position = t_anchor_depth[:3, 3]
        ground_origin = t_anchor_ground[:3, 3]
        camera_foot = camera_position - up * np.dot(camera_position - ground_origin, up)
        offset = camera_foot - origin
        start = (float(np.dot(offset, lateral)), float(np.dot(offset, forward)))
        ground_origin = ground_origin - origin
        mapping = np.array(((np.dot(t_anchor_ground[:3, 0], lateral), np.dot(t_anchor_ground[:3, 2], lateral)),
                            (np.dot(t_anchor_ground[:3, 0], forward), np.dot(t_anchor_ground[:3, 2], forward))))
        if abs(np.linalg.det(mapping)) < .85 or abs(np.linalg.det(mapping)) > 1.15:
            raise ValueError('地面与任务平面的投影不稳定')
        translation = np.array((np.dot(ground_origin, lateral), np.dot(ground_origin, forward)))
        return start, mapping, translation

    @staticmethod
    def _map_identity(spec, pose, task, center_bound, scene_control):
        free_bounds = task['static_free_bounds_xz_m'] if scene_control is not None else None
        ground = spec['camera_to_world']
        anchor = (ground['anchor_ground_matrix'] if ground.get('source_kind') ==
                  'wearable_calibrated' else ground.get('synthetic_mount_identity',
                                                      ground['matrix']))
        return (spec.get('boot_id') or spec.get('recording_context_id'),
                spec.get('session_id'), spec.get('source_epoch'),
                pose['reference_epoch'], spec.get('calibration_version'),
                spec.get('body_profile_version'), task['task_id'],
                spec['sdk_timestamp_domain'], spec['camera_to_world']['version'],
                spec['rgb_from_depth']['version'], center_bound['version'],
                (anchor if isinstance(anchor, str) else
                 tuple(np.asarray(anchor, dtype=float).ravel())),
                ground.get('anchor_ground_source'),
                tuple(np.asarray(spec['rgb_from_depth']['matrix'], dtype=float).ravel()),
                tuple(sorted(task['map_scope'].items())),
                tuple(task['origin_anchor_m']), tuple(task['task_forward_anchor']),
                tuple(task['ground_up_anchor']),
                tuple(task['static_floor_bounds_xz_m']), task['static_floor_ttl_s'],
                scene_control['id'] if scene_control is not None else None,
                tuple(free_bounds) if free_bounds is not None else None,
                task['static_free_ttl_s'] if scene_control is not None else None,
                task['static_structure_ttl_s'] if scene_control is not None else None,
                center_bound['max_offset_m'], center_bound['geometry_error_m'])

    @staticmethod
    def _live_sdk_time_valid(spec, pose, now_s, observed_s):
        """D435i global_time保留原标签，仅用同boot双时钟采样桥评估RGB年龄。"""
        domain = spec['sdk_timestamp_domain']
        rgb_ms = pose['rgb_timestamp_ms']
        depth_ms = spec['sdk_timestamp_ms']
        if abs(rgb_ms - depth_ms) > 35:
            raise ValueError('原RGB/Z16配对超过35ms')
        if domain == GLOBAL_CLOCK:
            bridge = spec.get('global_time_bridge')
            if not isinstance(bridge, dict):
                raise ValueError('live global_time缺同boot双时钟桥')
            fields = ('rgb_sdk_timestamp_ms', 'depth_sdk_timestamp_ms',
                      'host_wall_at_receive_ms', 'host_mono_at_receive_ns',
                      'wall_mono_sample_skew_ns')
            if (bridge.get('sdk_clock_domain') != GLOBAL_CLOCK or
                    bridge.get('boot_id') != spec.get('boot_id') or
                    bridge.get('session_id') != spec.get('session_id') or
                    bridge.get('source_epoch') != spec.get('source_epoch') or
                    bridge.get('source_frame_id') != spec.get('source_frame_id') or
                    bridge.get('source') != 'sdk_global_os_system_to_same_boot_host_wall' or
                    not all(_number(bridge.get(key)) for key in fields) or
                    bridge['rgb_sdk_timestamp_ms'] != rgb_ms or
                    bridge['depth_sdk_timestamp_ms'] != depth_ms or
                    not 0 <= bridge['wall_mono_sample_skew_ns'] <= 5_000_000):
                raise ValueError('global_time桥来源、原时刻或采样误差无效')
            bridge_mono_s = bridge['host_mono_at_receive_ns'] / 1e9
            if bridge_mono_s < observed_s - .05 or bridge_mono_s > observed_s + 1e-6 or (
                    bridge_mono_s > now_s + 1e-6):
                raise ValueError('global_time桥不在原帧到本次评估之间')
            wall_now_ms = bridge['host_wall_at_receive_ms'] + (
                now_s * 1e9 - bridge['host_mono_at_receive_ns']) / 1e6
            skew_ms = bridge['wall_mono_sample_skew_ns'] / 1e6
        elif domain == SYSTEM_CLOCK:
            if (not _number(spec.get('sdk_now_ms')) or
                    spec.get('sdk_now_source') != 'same_boot_sdk_system_time'):
                raise ValueError('live system_time缺同域当前时钟来源')
            wall_now_ms = spec['sdk_now_ms']
            skew_ms = 0.
        else:
            raise ValueError('live SDK时钟域不支持')
        if wall_now_ms - skew_ms < rgb_ms - 50 or wall_now_ms + skew_ms >= rgb_ms + 700:
            raise ValueError('原RGB帧来自未来或已过700ms位姿期限')

    @staticmethod
    def _target_state(target, source_grid, source_scope, transform_inv, translation):
        xmin, xmax, zmin, zmax = target
        corners = np.array(((xmin, zmin), (xmax, zmin), (xmax, zmax), (xmin, zmax)))
        source_polygon = (transform_inv @ (corners - translation).T).T
        left, right = source_scope['left_m'], source_scope['right_m']
        near, far = source_scope['near_m'], source_scope['far_m']
        if not _intersects(source_polygon, (left, right, near, far), closed=False):
            return None
        partial_scope = (np.any(source_polygon[:, 0] < left - 1e-9) or
                         np.any(source_polygon[:, 0] > right + 1e-9) or
                         np.any(source_polygon[:, 1] < near - 1e-9) or
                         np.any(source_polygon[:, 1] > far + 1e-9))
        cell = source_scope['cell_m']
        c0 = max(0, math.floor((source_polygon[:, 0].min() - left) / cell - 1e-8))
        c1 = min(source_grid.shape[1] - 1, math.floor((source_polygon[:, 0].max() - left) / cell + 1e-8))
        r0 = max(0, math.floor((source_polygon[:, 1].min() - near) / cell - 1e-8))
        r1 = min(source_grid.shape[0] - 1, math.floor((source_polygon[:, 1].max() - near) / cell + 1e-8))
        states = []
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                source_cell = (left + col * cell, left + (col + 1) * cell,
                               near + row * cell, near + (row + 1) * cell)
                if _intersects(source_polygon, source_cell):
                    states.append(str(source_grid[row, col]))
        if not states:
            return '未知'
        if '受阻' in states:
            return '受阻'
        if partial_scope:
            return 'partial_scope' if all(state == '已观测' for state in states) else '未知'
        return '已观测' if all(state == '已观测' for state in states) else '未知'

    @staticmethod
    def _ground_visibility(target, transform_inv, translation, spec):
        """只在整格投影明确落到深度视锥外时保留历史地面；边缘一律未知。"""
        intr = spec['intrinsics']
        if any(abs(float(value)) > 1e-12 for value in intr.get('coefficients', ())):
            return 'in_view_or_uncertain'
        xmin, xmax, zmin, zmax = target
        corners = np.array(((xmin, zmin), (xmax, zmin), (xmax, zmax),
                            (xmin, zmax), ((xmin + xmax) / 2, (zmin + zmax) / 2)))
        source_xz = (transform_inv @ (corners - translation).T).T
        ground_points = np.c_[source_xz[:, 0], np.zeros(len(source_xz)), source_xz[:, 1],
                              np.ones(len(source_xz))]
        depth_camera = (np.linalg.inv(np.asarray(spec['camera_to_world']['matrix'])) @ ground_points.T).T
        z = depth_camera[:, 2]
        if np.all(z <= 0):
            return 'outside_depth_fov'
        if np.any(z <= 0):
            return 'in_view_or_uncertain'
        u = intr['fx'] * depth_camera[:, 0] / z + intr['cx']
        v = intr['fy'] * depth_camera[:, 1] / z + intr['cy']
        if (u.max() < -2 or u.min() > intr['width'] + 1 or
                v.max() < -2 or v.min() > intr['height'] + 1):
            return 'outside_depth_fov'
        return 'in_view_or_uncertain'

    @staticmethod
    def _source_channels(frame):
        """地面返回与当前全高射线分别成图；移动椅与人绝不进入静态空闲。"""
        floor = np.asarray(frame['floor_returns_per_third'])
        rays = np.asarray(frame['ray_counts'])
        occupied = np.asarray(frame['obstacle_returns'])
        if (floor.ndim != 3 or floor.shape[2] != 3 or occupied.shape != floor.shape[:2]
                or rays.ndim != 4 or rays.shape[1:3] != floor.shape[:2] or rays.shape[3] != 3):
            raise ValueError('地面、占用和全高射线形状不一致')
        qualified = np.asarray(frame.get('ground_qualified_cells',
                                         np.ones(floor.shape[:2], dtype=bool)))
        if qualified.shape != floor.shape[:2]:
            raise ValueError('地面校准区域形状不一致')
        floor_state = np.full(floor.shape[:2], '未知', dtype='<U3')
        floor_state[np.all(floor >= 1, axis=2) & qualified] = '已观测'
        dynamic_state = np.full(floor.shape[:2], '未知', dtype='<U3')
        dynamic_state[(occupied == 0) & np.all(rays >= 1, axis=(0, 3))] = '已观测'
        dynamic_state[occupied >= 3] = '受阻'
        return floor_state, dynamic_state

    @staticmethod
    def _controlled_scene_valid(scene, spec, obstacle, now):
        if not isinstance(scene, dict) or scene.get('schema') != 'controlled-single-chair.v1':
            return False
        obstacle_id = obstacle.get('id') if isinstance(obstacle, dict) else None
        declared_id = scene.get('obstacle_id')
        binding_valid = ((isinstance(declared_id, str) and bool(declared_id) and
                          (obstacle_id is None or declared_id == obstacle_id)) or
                         (declared_id is None and
                          scene.get('single_obstacle_binding') == 'first_verified_complete_extent' and
                          (obstacle_id is None or isinstance(obstacle_id, str) and bool(obstacle_id))))
        bounds = scene.get('bounds_xz_m')
        return (scene.get('source_kind') == 'verified_controlled_static_single_chair'
                and isinstance(scene.get('source'), str) and bool(scene['source'])
                and isinstance(scene.get('id'), str) and bool(scene['id'])
                and scene.get('session_id') == spec.get('session_id')
                and scene.get('source_epoch') == spec.get('source_epoch')
                and binding_valid
                and scene.get('no_other_movers_verified') is True
                and scene.get('chair_stationary_verified') is True
                and isinstance(bounds, (list, tuple)) and len(bounds) == 4
                and all(_number(value) for value in bounds)
                and bounds[0] < bounds[1] and bounds[2] < bounds[3]
                and _number(scene.get('declared_at_s'))
                and _number(scene.get('valid_until_s'))
                and scene['declared_at_s'] <= now < scene['valid_until_s'])

    @staticmethod
    def _known_chair_occludes(start, target, obstacle, cell):
        if not isinstance(obstacle, dict):
            return False
        xmin, xmax, zmin, zmax = target
        center = ((xmin + xmax) / 2, (zmin + zmax) / 2)
        return (center[1] > obstacle['z_far_m'] + cell and
                start[1] < obstacle['z_near_m'] and
                segment_hits_rect(start, center, obstacle['x_min_m'],
                                  obstacle['x_max_m'], obstacle['z_near_m'],
                                  obstacle['z_far_m']))

    @staticmethod
    def _near_known_obstacle_projection(target, obstacle, cell):
        """仅区分整场变动与椅边格线量化；受阻格本身仍立即否决路径。"""
        if not isinstance(obstacle, dict):
            return False
        xmin, xmax, zmin, zmax = target
        band = 2 * cell
        eps = 1e-8
        return (xmax >= obstacle['x_min_m'] - band - eps and
                xmin <= obstacle['x_max_m'] + band + eps and
                zmax >= obstacle['z_near_m'] - band - eps and
                zmin <= obstacle['z_far_m'] + band + eps)

    def _effective_obstacle(self, incoming, scene, spec):
        """仅同一受控场景允许已见完整椅体范围有限保留，不改原观测截止。"""
        now = spec.get('evaluation_monotonic_s')
        if (isinstance(incoming, dict) and incoming.get('extent_complete') is True
                and incoming.get('source_kind') in ('depth_observed_complete_extent', 'synthetic_fixture')
                and _number(incoming.get('valid_until_s')) and _number(now)
                and now < incoming['valid_until_s']):
            return incoming, 'current_depth_extent'
        record = self.obstacle_record
        if (isinstance(incoming, dict) and
                incoming.get('source_kind') in ('observed_depth_partial_extent', 'synthetic_fixture') and
                incoming.get('extent_complete') is False and
                _number(incoming.get('valid_until_s')) and _number(now) and
                now < incoming['valid_until_s'] and (record is None or scene is None)):
            mode = ('synthetic_partial_observed_segment' if incoming['source_kind'] == 'synthetic_fixture'
                    else 'current_partial_observed_blocking_segment')
            return incoming, mode
        if (scene is None or record is None or not _number(now)
                or now >= record['static_expires_at_s']
                or not self._controlled_scene_valid(scene, spec, record['obstacle'], now)
                or record['scene_id'] != scene['id']):
            if (isinstance(incoming, dict) and
                    incoming.get('source_kind') in ('observed_depth_partial_extent', 'synthetic_fixture') and
                    incoming.get('extent_complete') is False and
                    _number(incoming.get('valid_until_s')) and _number(now) and
                    now < incoming['valid_until_s']):
                mode = ('synthetic_partial_observed_segment' if incoming['source_kind'] == 'synthetic_fixture'
                        else 'current_partial_observed_blocking_segment')
                return incoming, mode
            return incoming, 'unavailable'
        if isinstance(incoming, dict):
            if (incoming.get('id') not in (None, record['obstacle']['id']) or
                    incoming.get('session_id') not in (None, spec.get('session_id')) or
                    incoming.get('source_epoch') not in (None, spec.get('source_epoch'))):
                return incoming, 'conflicting_new_obstacle'
            keys = ('x_min_m', 'x_max_m', 'z_near_m', 'z_far_m')
            if all(_number(incoming.get(key)) for key in keys):
                old = record['obstacle']
                if (incoming['x_min_m'] < old['x_min_m'] or incoming['x_max_m'] > old['x_max_m'] or
                        incoming['z_near_m'] < old['z_near_m'] or
                        incoming['z_far_m'] > old['z_far_m']):
                    return incoming, 'observed_extent_moved_outside_static_record'
        held = dict(record['obstacle'])
        held['source_kind'] = 'controlled_static_obstacle_memory'
        held['original_valid_until_s'] = record['original_valid_until_s']
        held['valid_until_s'] = record['static_expires_at_s']
        return held, 'controlled_static_obstacle_memory'

    def _fuse(self, frame, spec, grid, mapping, translation, dynamic_expiry,
              floor_ttl, floor_bounds, scene_control, static_free_ttl,
              static_free_bounds, pose, now, raw_depth_sha256,
              obstacle=None, current_center=None):
        source_floor, source_dynamic = self._source_channels(frame)
        self.scene_control_expiry = scene_control['valid_until_s'] if scene_control else None
        transform_inv = np.linalg.inv(mapping)
        rows, cols = self.engine.grid_shape({'map_scope': grid})
        source_scope = spec['scope']
        physical_scope = None
        floor_targets = _target_states(source_floor, source_scope, grid,
                                        (rows, cols), transform_inv, translation)
        dynamic_targets = _target_states(source_dynamic, source_scope, grid,
                                          (rows, cols), transform_inv, translation)
        occupied_counts = np.asarray(frame['obstacle_returns'], dtype=np.int32)
        suspected_source = np.full(occupied_counts.shape, '已观测', dtype='<U3')
        suspected_source[(occupied_counts > 0) & (occupied_counts < 3)] = '受阻'
        suspected_targets = _target_states(suspected_source, source_scope, grid,
                                            (rows, cols), transform_inv, translation)
        suspect_mask = suspected_targets == '受阻'
        negative_counts = np.asarray(frame.get('negative_ground_returns',
            np.zeros(source_floor.shape, dtype=np.int32)), dtype=np.int32)
        if negative_counts.shape != source_floor.shape:
            raise ValueError('低地回波与原网格形状不一致')
        negative_strong = _target_occupied_mask(negative_counts >= 3,
            source_scope, grid, (rows, cols), transform_inv, translation)
        negative_weak = _target_occupied_mask(
            (negative_counts > 0) & (negative_counts < 3),
            source_scope, grid, (rows, cols), transform_inv, translation)
        weak_now = suspect_mask | negative_weak
        outside_fov = _ground_outside_depth_fov(spec, grid, (rows, cols),
                                                 transform_inv, translation)
        if scene_control is not None:
            floor_raw = np.asarray(frame['floor_returns_per_third'], dtype=np.int32) >= 1
            rays_raw = np.asarray(frame['ray_counts'], dtype=np.int32) >= 1
            source_layers = np.concatenate((floor_raw[:, :, :, None],
                                            np.moveaxis(rays_raw, 0, -1)), axis=3)
            covered_layers = _target_subcell_layers(
                source_layers.reshape(source_layers.shape[0], source_layers.shape[1] * 3,
                                      source_layers.shape[3]),
                source_scope, grid, (rows, cols), transform_inv, translation)
            covered_layers[suspect_mask | negative_strong | negative_weak] = False
            shape = covered_layers.shape
            if self.static_layer_expiry is None:
                self.static_layer_expiry = np.zeros(shape, dtype=np.float64)
                self.static_layer_source = np.zeros(shape, dtype=np.int32)
                self.static_layer_first_observed = np.zeros(shape, dtype=np.float64)
                self.static_layer_last_observed = np.zeros(shape, dtype=np.float64)
                self.static_layer_original_deadline = np.zeros(shape, dtype=np.float64)
            elif self.static_layer_expiry.shape != shape:
                raise ValueError('同锚静态高度层形状变化')
            x0 = grid['x_min_m'] + np.arange(cols) * grid['cell_m']
            z0 = grid['z_min_m'] + np.arange(rows) * grid['cell_m']
            floor_scope = ((x0 >= floor_bounds[0]) &
                           (x0 + grid['cell_m'] <= floor_bounds[1]))[None, :] & (
                           (z0 >= floor_bounds[2]) &
                           (z0 + grid['cell_m'] <= floor_bounds[3]))[:, None]
            free_scope = ((x0 >= static_free_bounds[0]) &
                          (x0 + grid['cell_m'] <= static_free_bounds[1]))[None, :] & (
                          (z0 >= static_free_bounds[2]) &
                          (z0 + grid['cell_m'] <= static_free_bounds[3]))[:, None]
            original_bounds = spec['camera_to_world'].get('ground_candidate_bounds_xz_m')
            declared_polygon = scene_control.get('bounds_polygon_G_xz_m')
            if original_bounds is not None or declared_polygon is not None:
                # AABB只分配图；每个静态许可格的四角须仍在原G受控多边形内。
                xx, zz = np.meshgrid(x0, z0)
                corners = np.stack((
                    np.stack((xx, zz), axis=-1),
                    np.stack((xx + grid['cell_m'], zz), axis=-1),
                    np.stack((xx, zz + grid['cell_m']), axis=-1),
                    np.stack((xx + grid['cell_m'], zz + grid['cell_m']), axis=-1)), axis=2)
                source_corners = (corners - translation) @ transform_inv.T
                physical = np.ones((rows, cols), dtype=bool)
                if original_bounds is not None:
                    physical &= np.all(
                        (source_corners[..., 0] >= original_bounds[0] - 1e-9) &
                        (source_corners[..., 0] <= original_bounds[1] + 1e-9) &
                        (source_corners[..., 1] >= original_bounds[2] - 1e-9) &
                        (source_corners[..., 1] <= original_bounds[3] + 1e-9), axis=2)
                if declared_polygon is not None:
                    poly = np.asarray(declared_polygon, dtype=float)
                    if poly.shape != (4, 2) or not np.isfinite(poly).all():
                        raise ValueError('受控场地G多边形无效')
                    inside = np.ones(source_corners.shape[:-1], dtype=bool)
                    sign = np.sign(np.cross(poly[1] - poly[0], poly[2] - poly[1]))
                    if sign == 0:
                        raise ValueError('受控场地G多边形退化')
                    for idx in range(4):
                        edge = poly[(idx + 1) % 4] - poly[idx]
                        relative = source_corners - poly[idx]
                        cross = edge[0] * relative[..., 1] - edge[1] * relative[..., 0]
                        inside &= sign * cross >= -1e-9
                    physical &= np.all(inside, axis=2)
                floor_scope &= physical
                free_scope &= physical
            physical_scope = free_scope.copy()
            if (spec['camera_to_world'].get('ground_expansion_mode') ==
                    'controlled_connected_raw'):
                candidate = np.asarray(frame['candidate_floor_returns_per_third'],
                                       dtype=np.int32) >= 1
                if candidate.shape != source_floor.shape + (3,):
                    raise ValueError('新增地面原三分射线形状无效')
                raw_candidate = _target_subcell_layers(
                    candidate.reshape(candidate.shape[0], candidate.shape[1] * 3, 1),
                    source_scope, grid, (rows, cols), transform_inv,
                    translation)[:, :, :, 0]
                pending_mask = np.zeros((rows, cols), bool)
                for row, col in self.pending_sparse_since:
                    pending_mask[row, col] = True
                current_full = (np.all(raw_candidate, axis=2) & floor_scope &
                    ~suspect_mask & ~negative_strong & ~negative_weak & ~pending_mask)
                prior_floor = np.all(self.static_layer_expiry[:, :, :, 0] > now,
                                     axis=2)
                overlap = current_full & prior_floor
                if self.floor_candidate_first_seq is None:
                    self.floor_candidate_first_seq = np.zeros((rows, cols), np.int32)
                    self.floor_candidate_first_time = np.zeros((rows, cols), np.float64)
                if np.any(overlap):
                    _, components = cv2.connectedComponents(
                        current_full.astype(np.uint8), connectivity=4)
                    labels = np.unique(components[overlap])
                    connected = current_full & np.isin(components, labels)
                    new = connected & ~prior_floor
                    old_first = self.floor_candidate_first_seq
                    old_time = self.floor_candidate_first_time
                    confirmed = (new & (old_first > 0) &
                        (old_first < spec['frame_number']) &
                        (spec['frame_monotonic_s'] - old_time <= .7))
                    # 原格只有本帧确实复观才续；初扩需第二独立原帧。
                    refresh = connected & prior_floor
                    covered_layers[:, :, :, 0] |= raw_candidate & (
                        refresh | confirmed)[:, :, None]
                    first = new & ~confirmed
                    old_first[first] = spec['frame_number']
                    old_time[first] = spec['frame_monotonic_s']
            covered_layers[:, :, :, 0] &= floor_scope[:, :, None]
            covered_layers[:, :, :, 1:] &= free_scope[:, :, None, None]
            was_valid = self.static_layer_expiry > now
            newly_seen = covered_layers & ~was_valid
            self.static_layer_first_observed[newly_seen] = spec['frame_monotonic_s']
            self.static_layer_last_observed[covered_layers] = spec['frame_monotonic_s']
            self.static_layer_original_deadline[covered_layers] = (
                spec['frame_monotonic_s'] + spec['max_age_s'])
            self.static_layer_source[covered_layers] = spec['frame_number']
            self.static_layer_expiry[:, :, :, 0][covered_layers[:, :, :, 0]] = min(
                spec['frame_monotonic_s'] + floor_ttl, scene_control['valid_until_s'])
            self.static_layer_expiry[:, :, :, 1:][covered_layers[:, :, :, 1:]] = min(
                spec['frame_monotonic_s'] + static_free_ttl, scene_control['valid_until_s'])
            # 疑点后各子层分别得到更新的真实free才清；暂时出画不能清。
            recovered = [key for key, since in self.pending_sparse_since.items()
                         if np.all(self.static_layer_last_observed[key] > since) and
                         np.all(self.static_layer_expiry[key] > now)]
            for key in recovered:
                self.pending_sparse_since.pop(key, None)
            for row, col in np.argwhere(negative_strong):
                self.static_layer_expiry[int(row), int(col)] = 0.
            self.static_layer_source_records[spec['frame_number']] = {
                'frame_id': spec['source_frame_id'], 'raw_depth_sha256': raw_depth_sha256,
                'pose_T_anchor_camera': np.asarray(pose['T_anchor_camera'], dtype=float).tolist(),
                'pose_quality': pose.get('quality'),
                'observed_s': spec['frame_monotonic_s'],
                'original_dynamic_deadline_s': spec['frame_monotonic_s'] + spec['max_age_s']}
        for row, col in np.argwhere(weak_now):
            self.pending_sparse_since[(int(row), int(col))] = spec['frame_monotonic_s']
        self.current_suspect_cells = set(self.pending_sparse_since)
        local = ((source_scope['left_m'], source_scope['near_m']),
                 (source_scope['right_m'], source_scope['near_m']),
                 (source_scope['right_m'], source_scope['far_m']),
                 (source_scope['left_m'], source_scope['far_m']))
        projected = (mapping @ np.asarray(local).T).T + translation
        cell = grid['cell_m']
        c0 = max(0, math.floor((projected[:, 0].min() - grid['x_min_m']) / cell) - 1)
        c1 = min(cols - 1, math.floor((projected[:, 0].max() - grid['x_min_m']) / cell) + 1)
        r0 = max(0, math.floor((projected[:, 1].min() - grid['z_min_m']) / cell) - 1)
        r1 = min(rows - 1, math.floor((projected[:, 1].max() - grid['z_min_m']) / cell) + 1)
        current_floor_unknown = set()
        current_known_occluded = set()
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                target = _cell_bounds(grid, row, col)
                floor_state = floor_targets[row, col]
                dynamic_state = dynamic_targets[row, col]
                known_occluded = (scene_control is not None and current_center is not None and
                                  self._known_chair_occludes(current_center, target, obstacle, cell))
                if known_occluded:
                    current_known_occluded.add((row, col))
                if floor_state == '已观测':
                    previous = self.floor_cells.get((row, col))
                    xmin, xmax, zmin, zmax = target
                    static_scope = (floor_bounds[0] <= xmin and xmax <= floor_bounds[1]
                                    and floor_bounds[2] <= zmin and zmax <= floor_bounds[3]
                                    and (physical_scope is None or physical_scope[row, col]))
                    ttl = floor_ttl if static_scope else min(floor_ttl, spec['max_age_s'])
                    floor_expiry = spec['frame_monotonic_s'] + ttl
                    if scene_control is not None:
                        floor_expiry = min(floor_expiry, scene_control['valid_until_s'])
                    self.floor_cells[(row, col)] = {
                        'state': '已观测', 'source_frame_id': spec['source_frame_id'],
                        'raw_depth_sha256': raw_depth_sha256,
                        'first_observed_s': (previous['first_observed_s'] if previous else
                                             spec['frame_monotonic_s']),
                        'last_observed_s': spec['frame_monotonic_s'],
                        'expires_at_s': floor_expiry,
                        'static_scope': static_scope}
                elif floor_state not in ('无交集', 'partial_scope'):
                    # 单帧unknown可能只是格角跨出图底：当前不签，但不能抹掉原已核静态格。
                    if not outside_fov[row, col] and not known_occluded:
                        current_floor_unknown.add((row, col))
                if dynamic_state not in ('无交集', 'partial_scope'):
                    self.dynamic_cells[(row, col)] = {
                        'state': dynamic_state, 'source_frame_id': spec['source_frame_id'],
                        'raw_depth_sha256': raw_depth_sha256,
                        'observed_s': spec['frame_monotonic_s'],
                        'expires_at_s': dynamic_expiry}
                    if dynamic_state == '受阻':
                        if self.static_layer_expiry is not None:
                            self.static_layer_expiry[row, col] = 0.
                        if (scene_control is not None and dynamic_state == '受阻'
                                and (row, col) in self.static_free_cells):
                            if not self._near_known_obstacle_projection(target, obstacle, cell):
                                self.control_broken = True
                                self.control_broken_cells.append((row, col, target))
                        self.static_free_cells.pop((row, col), None)
        for row, col in np.argwhere(negative_strong):
            key = int(row), int(col)
            self.floor_cells.pop(key, None)
            self.static_free_cells.pop(key, None)
            current_floor_unknown.add(key)
        self.floor_cells = {key: value for key, value in self.floor_cells.items()
                            if now < value['expires_at_s']}
        self.dynamic_cells = {key: value for key, value in self.dynamic_cells.items()
                              if now < value['expires_at_s']}
        self.static_free_cells = {key: value for key, value in self.static_free_cells.items()
                                  if now < value['static_expires_at_s']}
        if scene_control is not None and self.static_layer_expiry is not None:
            complete = np.all(self.static_layer_expiry > now, axis=(2, 3))
            latest_source = self.static_layer_source.max(axis=(2, 3))
            floor_latest_source = self.static_layer_source[:, :, :, 0].max(axis=2)
            first_seen = self.static_layer_first_observed.min(axis=(2, 3))
            last_seen = self.static_layer_last_observed.max(axis=(2, 3))
            original_deadline = self.static_layer_original_deadline.min(axis=(2, 3))
            static_expiry = self.static_layer_expiry.min(axis=(2, 3))
            floor_first = self.static_layer_first_observed[:, :, :, 0].min(axis=2)
            floor_last = self.static_layer_last_observed[:, :, :, 0].max(axis=2)
            floor_expiry = self.static_layer_expiry[:, :, :, 0].min(axis=2)
            self.static_free_cells = {}
            for row, col in np.argwhere(complete):
                key = int(row), int(col)
                latest_record = self.static_layer_source_records[int(latest_source[row, col])]
                floor_record = self.static_layer_source_records[int(floor_latest_source[row, col])]
                self.floor_cells[key] = {
                    'state': '已观测', 'source_frame_id': floor_record['frame_id'],
                    'raw_depth_sha256': floor_record['raw_depth_sha256'],
                    'first_observed_s': float(floor_first[row, col]),
                    'last_observed_s': float(floor_last[row, col]),
                    'expires_at_s': float(floor_expiry[row, col]), 'static_scope': True}
                self.static_free_cells[key] = {
                    'source_frame_id': latest_record['frame_id'],
                    'raw_depth_sha256': latest_record['raw_depth_sha256'],
                    'first_observed_s': float(first_seen[row, col]),
                    'last_observed_s': float(last_seen[row, col]),
                    'original_dynamic_deadline_s': float(original_deadline[row, col]),
                    'static_expires_at_s': float(static_expiry[row, col]),
                    'capture_pose_frame_id': latest_record['frame_id'],
                    'capture_pose_reference_epoch': pose['reference_epoch'],
                    'capture_pose_T_anchor_camera': latest_record['pose_T_anchor_camera'],
                    'capture_pose_quality': latest_record['pose_quality'],
                    'source_epoch': spec['source_epoch'],
                    'layer_complete': True}
            active_sources = set(np.unique(self.static_layer_source[
                self.static_layer_expiry > now]).tolist())
            self.static_layer_source_records = {
                number: record for number, record in self.static_layer_source_records.items()
                if number in active_sources}
        self.cells = {}
        states = np.full((rows, cols), '未知', dtype='<U3')
        for key in set(self.dynamic_cells) | set(self.static_free_cells):
            dynamic = self.dynamic_cells.get(key)
            floor = self.floor_cells.get(key)
            static = self.static_free_cells.get(key) if scene_control is not None else None
            if dynamic is not None and dynamic['state'] == '受阻':
                state, support = '受阻', 'current_obstacle'
            elif key in self.current_suspect_cells or negative_strong[key]:
                state, support = '未知', 'current_sparse_obstacle_returns'
            elif floor is not None and key not in current_floor_unknown and (
                    dynamic is not None and dynamic['state'] == '已观测'):
                state, support = '已观测', 'current_dynamic'
            elif (floor is not None and static is not None and static.get('layer_complete') is True):
                state, support = '已观测', 'controlled_static_free_memory'
            else:
                state, support = '未知', 'insufficient_current_or_static_evidence'
            row, col = key
            if physical_scope is not None and not physical_scope[row, col]:
                state, support, expiry = '未知', 'outside_controlled_scene', None
            states[row, col] = state
            expiry = (min(floor['expires_at_s'], dynamic['expires_at_s'])
                      if state == '已观测' and support == 'current_dynamic' else
                      min(floor['expires_at_s'], static['static_expires_at_s'])
                      if state == '已观测' and support == 'controlled_static_free_memory' else
                      dynamic['expires_at_s'] if dynamic is not None else None)
            self.cells[key] = {'state': state, 'support_kind': support,
                               'source_frame_id': (dynamic['source_frame_id'] if support == 'current_dynamic'
                                                   else static['source_frame_id'] if static is not None
                                                   else dynamic['source_frame_id'] if dynamic is not None else None),
                               'floor_source_frame_id': floor['source_frame_id'] if floor else None,
                               'floor_raw_depth_sha256': floor['raw_depth_sha256'] if floor else None,
                               'floor_first_observed_s': floor['first_observed_s'] if floor else None,
                               'floor_last_observed_s': floor['last_observed_s'] if floor else None,
                               'floor_expires_at_s': floor['expires_at_s'] if floor else None,
                               'dynamic_source_frame_id': dynamic['source_frame_id'] if dynamic else None,
                               'dynamic_raw_depth_sha256': dynamic['raw_depth_sha256'] if dynamic else None,
                               'dynamic_observed_s': dynamic['observed_s'] if dynamic else None,
                               'static_free_source_frame_id': static['source_frame_id'] if static else None,
                               'static_free_raw_depth_sha256': static['raw_depth_sha256'] if static else None,
                               'static_free_first_observed_s': static['first_observed_s'] if static else None,
                               'static_free_last_observed_s': static['last_observed_s'] if static else None,
                               'static_free_original_dynamic_deadline_s': (
                                   static['original_dynamic_deadline_s'] if static else None),
                               'static_free_capture_pose_frame_id': (
                                   static['capture_pose_frame_id'] if static else None),
                               'static_free_capture_pose_T_anchor_camera': (
                                   static['capture_pose_T_anchor_camera'] if static else None),
                               'static_free_capture_pose_quality': (
                                   static['capture_pose_quality'] if static else None),
                               'static_free_expires_at_s': static['static_expires_at_s'] if static else None,
                               'current_known_chair_occlusion': key in current_known_occluded,
                               'current_suspect_echo': key in self.current_suspect_cells,
                               'expires_at_s': expiry}
        return states

    @staticmethod
    def _axis_sweep(a, b, states, grid, radius, visited):
        """轴向边的闭AABB与原矩形扫掠同域；斜边仍交原engine。"""
        if abs(a[0] - b[0]) > 1e-9 and abs(a[1] - b[1]) > 1e-9:
            return None
        x0, x1 = min(a[0], b[0]) - radius, max(a[0], b[0]) + radius
        z0, z1 = min(a[1], b[1]) - radius, max(a[1], b[1]) + radius
        if (x0 < grid['x_min_m'] or x1 > grid['x_max_m'] or
                z0 < grid['z_min_m'] or z1 > grid['z_max_m']):
            return '未知', '身体扫掠触及观察图外'
        cell = grid['cell_m']
        rows, cols = states.shape
        eps = 1e-9
        first_col = max(0, math.floor((x0 - grid['x_min_m']) / cell - eps))
        last_col = min(cols - 1, math.floor((x1 - grid['x_min_m']) / cell + eps))
        first_row = max(0, math.floor((z0 - grid['z_min_m']) / cell - eps))
        last_row = min(rows - 1, math.floor((z1 - grid['z_min_m']) / cell + eps))
        rr, cc = np.indices((last_row - first_row + 1, last_col - first_col + 1))
        rr += first_row
        cc += first_col
        cell_x = grid['x_min_m'] + cc * cell
        cell_z = grid['z_min_m'] + rr * cell
        hit = ((cell_x <= x1 + 1e-12) & (cell_x + cell >= x0 - 1e-12) &
               (cell_z <= z1 + 1e-12) & (cell_z + cell >= z0 - 1e-12))
        chosen_rows, chosen_cols = rr[hit], cc[hit]
        visited.update(zip(chosen_rows.tolist(), chosen_cols.tolist()))
        selected = states[chosen_rows, chosen_cols]
        if np.any(selected == '受阻'):
            return '受阻', '身体扫掠遇障碍网格'
        if np.any(selected != '已观测'):
            return '未知', '身体扫掠经过未知网格'
        return '已观测', '完整扫掠有依据'

    def _segment(self, name, probes, states, grid, radius, *, fast_axis=False):
        visited = set()
        verdict = '已观测'
        details = []
        for a, b in _merge_collinear_edges(probes):
            fast = (self._axis_sweep(a, b, states, grid, radius, visited)
                    if fast_axis else None)
            state, detail = (fast if fast is not None else
                             self.engine.sweep(a, b, states, grid, radius, radius, visited))
            details.append(detail)
            if state == '受阻':
                verdict = '受阻'
            elif state != '已观测' and verdict != '受阻':
                verdict = '未知'
        unknown = sorted(key for key in visited if states[key] == '未知')
        blocked = sorted(key for key in visited if states[key] == '受阻')
        if not visited and verdict != '已观测':
            missing = [{'segment': name, 'reason': 'outside_observed_map', 'xz_range_m': None}]
        else:
            missing = ([{'segment': name, 'reason': 'blocked_cells', 'xz_range_m': _bounds_for_cells(blocked, grid)}]
                       if blocked else [])
            if unknown:
                missing.append({'segment': name, 'reason': 'unobserved_cells',
                                'xz_range_m': _bounds_for_cells(unknown, grid)})
                sparse = [key for key in unknown if key in self.current_suspect_cells]
                if sparse:
                    missing.append({'segment': name, 'reason': 'sparse_obstacle_returns',
                                    'xz_range_m': _bounds_for_cells(sparse, grid)})
            if verdict == '未知' and not missing:
                missing.append({'segment': name, 'reason': 'outside_observed_map',
                                'xz_range_m': _bounds_for_cells(visited, grid)})
        expiry = min((self.cells[key]['expires_at_s'] for key in visited
                      if key in self.cells and _number(self.cells[key]['expires_at_s'])), default=None)
        return {'status': verdict, 'covered_cells': len(visited) - len(unknown) - len(blocked),
                'unknown_cells': len(unknown), 'blocked_cells': len(blocked),
                'earliest_expiry_s': expiry, 'detail': details[-1] if details else None,
                'missing': missing}, visited

    def _remaining_locked_path(self, side, start, grid, radius):
        locked = self.locked_paths.get(side)
        if locked is None:
            return None
        points = [np.asarray(point, dtype=float) for point in locked['path']]
        distance_along = 0.
        best = None
        for index, (a, b) in enumerate(zip(points, points[1:])):
            edge = b - a
            length = float(np.linalg.norm(edge))
            if length < 1e-9:
                continue
            fraction = float(np.clip(np.dot(np.asarray(start) - a, edge) / length ** 2, 0, 1))
            projection = a + fraction * edge
            distance = float(np.linalg.norm(np.asarray(start) - projection))
            arc = distance_along + fraction * length
            if best is None or distance < best[0]:
                best = (distance, arc, index, projection)
            distance_along += length
        if best is None or best[0] > radius or best[1] < locked['progress_m'] - grid['cell_m']:
            return None
        _, arc, index, projection = best
        remainder = [tuple(start), tuple(float(v) for v in projection)]
        remainder += [tuple(float(v) for v in point) for point in points[index + 1:]]
        return remainder, arc

    def _side(self, side, states, grid, start, goal, obstacle, radius, now,
              *, advice_only=False, fast_axis=False):
        remaining = self._remaining_locked_path(side, start, grid, radius)
        was_locked = side in self.locked_paths
        path = remaining[0] if remaining is not None else None
        progress = remaining[1] if remaining is not None else 0.
        if not was_locked and start[1] < obstacle['z_near_m'] - radius:
            # search 的半格门在浮点边界可能错拒一列；偏移仅用于搜索，
            # 返回路径仍从原中心重新完整扫掠验证。
            search_start = (start[0] + (1e-8 if side == 'right' else -1e-8), start[1])
            path = self.engine.search(states, grid, search_start, goal, radius, radius, side)
            if path:
                path[0] = [float(start[0]), float(start[1])]
        obstacle_box = (obstacle['x_min_m'] - radius, obstacle['x_max_m'] + radius,
                        obstacle['z_near_m'] - radius, obstacle['z_far_m'] + radius)
        if path and any(segment_hits_rect(a, b, *obstacle_box) for a, b in zip(path, path[1:])):
            path = None
        cell = grid['cell_m']
        lane = (obstacle['x_max_m'] + radius + cell if side == 'left' else
                obstacle['x_min_m'] - radius - cell)
        before = obstacle['z_near_m'] - radius - cell
        after = obstacle['z_far_m'] + radius + cell
        probe = [start, (lane, before), (lane, after), goal]
        if path:
            points = [tuple(p) for p in path]
            approach = []; alongside = []; exit_edges = []; turn = []
            for a, b in zip(points, points[1:]):
                middle = (a[1] + b[1]) / 2
                (approach if middle < obstacle['z_near_m'] else
                 exit_edges if middle > obstacle['z_far_m'] else alongside).append((a, b))
            for a, b, c in zip(points, points[1:], points[2:]):
                if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) > 1e-6:
                    turn.append((b, b))
            segments = {'approach': approach, 'alongside': alongside,
                        'turn': turn, 'exit': exit_edges}
            if not was_locked and not all(segments.values()):
                path = None
        if not path:
            segments = {'approach': [(probe[0], probe[1])],
                        'alongside': [(probe[1], probe[2])],
                        'turn': [(probe[1], probe[1]), (probe[2], probe[2])],
                        'exit': [(probe[2], probe[3])]}
        checked = {}
        all_cells = set()
        missing = []
        for name, edges in segments.items():
            if path and was_locked and not edges:
                checked[name] = {'status': 'passed_not_current', 'covered_cells': 0,
                                 'unknown_cells': 0, 'blocked_cells': 0,
                                 'earliest_expiry_s': None, 'detail': '已走过，不作为当前可走依据'}
                continue
            item, cells = self._segment(name, edges, states, grid, radius,
                                        fast_axis=fast_axis)
            checked[name] = {key: value for key, value in item.items() if key != 'missing'}
            all_cells.update(cells)
            missing.extend(dict(part, side=side) for part in item['missing'])
        if path and all(item['status'] in ('已观测', 'passed_not_current') for item in checked.values()):
            if not any(self.cells[key]['source_frame_id'] == self.last_result['source_frame_id']
                       for key in all_cells if key in self.cells):
                missing.append({'segment': 'all', 'side': side,
                                'reason': 'no_current_frame_support', 'xz_range_m': None})
            if not missing:
                sources = sorted({self.cells[key]['source_frame_id'] for key in all_cells})
                expiry = min(self.cells[key]['expires_at_s'] for key in all_cells)
                static_pose_records = {}
                for key in all_cells:
                    cell_record = self.cells[key]
                    if cell_record['support_kind'] == 'controlled_static_free_memory':
                        static_pose_records[cell_record['static_free_source_frame_id']] = {
                            'T_anchor_camera': cell_record['static_free_capture_pose_T_anchor_camera'],
                            'quality': cell_record['static_free_capture_pose_quality'],
                            'raw_depth_sha256': cell_record['static_free_raw_depth_sha256'],
                            'original_dynamic_deadline_s': cell_record[
                                'static_free_original_dynamic_deadline_s']}
                certificate = {'swept_cells': [{'row': row, 'col': col,
                                                'support_kind': self.cells[(row, col)]['support_kind'],
                                                'floor_source_frame_id': self.cells[(row, col)]['floor_source_frame_id'],
                                                'floor_raw_depth_sha256': self.cells[(row, col)]['floor_raw_depth_sha256'],
                                                'floor_first_observed_s': self.cells[(row, col)]['floor_first_observed_s'],
                                                'floor_last_observed_s': self.cells[(row, col)]['floor_last_observed_s'],
                                                'floor_expires_at_s': self.cells[(row, col)]['floor_expires_at_s'],
                                                'dynamic_source_frame_id': self.cells[(row, col)]['dynamic_source_frame_id'],
                                                'dynamic_raw_depth_sha256': self.cells[(row, col)]['dynamic_raw_depth_sha256'],
                                                'dynamic_observed_s': self.cells[(row, col)]['dynamic_observed_s'],
                                                'static_free_source_frame_id': self.cells[(row, col)]['static_free_source_frame_id'],
                                                'static_free_raw_depth_sha256': self.cells[(row, col)]['static_free_raw_depth_sha256'],
                                                'static_free_first_observed_s': self.cells[(row, col)]['static_free_first_observed_s'],
                                                'static_free_last_observed_s': self.cells[(row, col)]['static_free_last_observed_s'],
                                                'static_free_original_dynamic_deadline_s': self.cells[(row, col)]['static_free_original_dynamic_deadline_s'],
                                                'static_free_capture_pose_frame_id': self.cells[(row, col)]['static_free_capture_pose_frame_id'],
                                                'static_free_capture_pose_quality': self.cells[(row, col)]['static_free_capture_pose_quality'],
                                                'static_free_expires_at_s': self.cells[(row, col)]['static_free_expires_at_s'],
                                                'current_known_chair_occlusion': self.cells[(row, col)][
                                                    'current_known_chair_occlusion'],
                                                'expires_at_s': self.cells[(row, col)]['expires_at_s']}
                                               for row, col in sorted(all_cells)],
                               'source_frame_ids': sources, 'earliest_expiry_s': expiry,
                               'static_capture_pose_records': static_pose_records,
                               'turn_envelope': 'axis_aligned_square_enclosing_body_circumcircle',
                               'effective_radius_m': round(radius, 6),
                               'conditional_on_controlled_static_scene': any(
                                   self.cells[key]['support_kind'] == 'controlled_static_free_memory'
                                   for key in all_cells),
                               'known_chair_occluded_cells': sum(
                                   self.cells[key]['current_known_chair_occlusion'] for key in all_cells),
                               'advice_only': advice_only,
                               'completion_eligible': False,
                               'completion_requires_independent_rear_and_motion': True,
                               'remaining_only': was_locked, 'progress_along_locked_path_m': round(progress, 3),
                               'obstacle_rear_cleared_geom_only': (
                                   not advice_only and start[1] > obstacle['z_far_m'] + radius)}
                if was_locked:
                    self.locked_paths[side]['progress_m'] = max(self.locked_paths[side]['progress_m'], progress)
                else:
                    self.locked_paths[side] = {'path': path, 'progress_m': 0.}
                return {'status': 'certified_observed', 'path_center_xz_m': path,
                        'target_center_xz_m': list(goal),
                        'segments': checked, 'certificate': certificate, 'missing': []}
        # 名义探路一处受阻不能证明整侧均被封死；仅已锁路径新受阻才报blocked。
        status = ('blocked' if was_locked and path and
                  any(item['status'] == '受阻' for item in checked.values()) else 'unknown')
        if not missing:
            missing = [{'segment': 'all', 'side': side, 'reason': 'no_connected_path',
                        'xz_range_m': _bounds_for_cells(all_cells, grid)}]
        if was_locked and remaining is None:
            self.locked_paths.pop(side, None)
            missing.insert(0, {'segment': 'all', 'side': side, 'reason': 'off_locked_path_or_reverse',
                               'xz_range_m': None})
        elif not was_locked and start[1] >= obstacle['z_near_m'] - radius:
            missing.insert(0, {'segment': 'approach', 'side': side,
                               'reason': 'no_prior_approach_certificate', 'xz_range_m': None})
        return {'status': status, 'path_center_xz_m': None,
                'target_center_xz_m': list(goal), 'segments': checked,
                'certificate': None, 'missing': missing}

    def _choose_side(self, side, states, grid, start, goal_z, minimum_lateral,
                     obstacle, radius, now, *, advice_only, distance_cells):
        """只在首次未锁路线时比较同侧真实可用出口；每条仍须原扫掠全证。"""
        old_failure = None
        if side in self.locked_paths:
            locked_goal = tuple(self.locked_paths[side]['path'][-1])
            result = self._side(side, states, grid, start, locked_goal, obstacle,
                                radius, now, advice_only=advice_only)
            if result['certificate'] is not None:
                self._attach_width_margin(result, distance_cells, grid)
                return result
            # 旧折线失效只撤那条几何；同一侧允许在本帧原格全核一条新路。
            old_failure = result
            self.locked_paths.pop(side, None)
        cell = grid['cell_m']
        bound = (obstacle['x_max_m'] + radius + cell if side == 'left' else
                 obstacle['x_min_m'] - radius - cell)
        if side == 'left':
            threshold = max(bound, minimum_lateral)
            candidate_x = [grid['x_min_m'] + (col + .5) * cell for col in
                           range(round((grid['x_max_m'] - grid['x_min_m']) / cell))
                           if threshold - 1e-9 <= grid['x_min_m'] + (col + .5) * cell
                           <= grid['x_max_m'] - radius]
        else:
            threshold = min(bound, -minimum_lateral)
            candidate_x = [grid['x_min_m'] + (col + .5) * cell for col in
                           range(round((grid['x_max_m'] - grid['x_min_m']) / cell))
                           if grid['x_min_m'] + radius <= grid['x_min_m'] + (col + .5) * cell
                           <= threshold + 1e-9]
        if not candidate_x:
            return self._side(side, states, grid, start, (threshold, goal_z),
                              obstacle, radius, now, advice_only=advice_only)
        ranked = []
        blocked_box = (obstacle['x_min_m'] - radius,
                       obstacle['x_max_m'] + radius,
                       obstacle['z_near_m'] - radius,
                       obstacle['z_far_m'] + radius)
        goals = [(x, goal_z) for x in candidate_x]
        paths = self._goal_paths(states, grid, start, goals, radius, side)
        for x in candidate_x:
            candidate_path = paths.get((x, goal_z))
            if candidate_path is None or any(segment_hits_rect(a, b, *blocked_box)
                                             for a, b in zip(candidate_path,
                                                             candidate_path[1:])):
                continue
            cells = [self.engine.cell_of(point, grid, *states.shape)
                     for point in candidate_path]
            estimate = min(float(distance_cells[key]) for key in cells if key is not None)
            length = sum(math.dist(a, b) for a, b in zip(candidate_path,
                                                          candidate_path[1:]))
            ranked.append(((estimate, -length), x))
        for _, x in sorted(ranked, reverse=True):
            result = self._side(side, states, grid, start, (x, goal_z),
                                obstacle, radius, now, advice_only=advice_only)
            if result['certificate'] is not None:
                self._attach_width_margin(result, distance_cells, grid)
                if old_failure is not None:
                    result['certificate']['same_side_replanned'] = True
                    result['certificate']['old_path_rejected_on_current_frame'] = True
                return result
        return old_failure or self._side(side, states, grid, start,
                                          (threshold, goal_z), obstacle, radius, now,
                                          advice_only=advice_only)

    def _goal_paths(self, states, grid, start, goals, radius, side):
        """同一起点同侧一次BFS，保留原search的邻接顺序和每条终点连接门。"""
        rows, cols = states.shape
        search_start = (start[0] + (1e-8 if side == 'right' else -1e-8), start[1])
        start_cell = self.engine.cell_of(search_start, grid, rows, cols)
        if start_cell is None:
            return {}
        start_center = self.engine.center(*start_cell, grid)
        if self.engine.sweep(search_start, start_center, states, grid,
                             radius, radius)[0] != '已观测':
            return {}
        allowed_goals = {}
        for goal in goals:
            cell = self.engine.cell_of(goal, grid, rows, cols)
            if cell is not None and self.engine.sweep(
                    self.engine.center(*cell, grid), goal, states, grid,
                    radius, radius)[0] == '已观测':
                allowed_goals[goal] = cell
        queue = deque([start_cell])
        previous = {start_cell: None}
        while queue:
            current = queue.popleft()
            for dr, dc in ((1, 0), (0, 1), (0, -1), (-1, 0)):
                neighbor = current[0] + dr, current[1] + dc
                if (neighbor in previous or not 0 <= neighbor[0] < rows or
                        not 0 <= neighbor[1] < cols):
                    continue
                point = self.engine.center(*neighbor, grid)
                if ((side == 'left' and point[0] < search_start[0] - grid['cell_m'] / 2) or
                        (side == 'right' and point[0] > search_start[0] + grid['cell_m'] / 2)):
                    continue
                if self.engine.sweep(self.engine.center(*current, grid), point,
                                     states, grid, radius, radius)[0] == '已观测':
                    previous[neighbor] = current
                    queue.append(neighbor)
        output = {}
        for goal, cell in allowed_goals.items():
            if cell not in previous:
                continue
            chain = []
            current = cell
            while current is not None:
                chain.append(self.engine.center(*current, grid))
                current = previous[current]
            path = [search_start] + chain[::-1] + [goal]
            extreme = (max(point[0] - search_start[0] for point in path) if side == 'left'
                       else min(point[0] - search_start[0] for point in path))
            if (side == 'left' and extreme < grid['cell_m'] or
                    side == 'right' and extreme > -grid['cell_m']):
                continue
            output[goal] = [[round(value, 3) for value in point] for point in path]
        return output

    @staticmethod
    def _attach_width_margin(side_result, distance_cells, grid):
        certificate = side_result['certificate']
        if certificate is None:
            return
        nearest = min(distance_cells[cell['row'], cell['col']]
                      for cell in certificate['swept_cells'])
        certificate['width_margin_m'] = max(0.,
            (float(nearest) - math.sqrt(2)) * grid['cell_m'])
        certificate['width_margin_source'] = 'OpenCV precise distanceTransform on current observed grid'
        side_result['width_margin_m'] = certificate['width_margin_m']
        side_result['width_margin_source'] = certificate['width_margin_source']

    def _verify_locked_on_current_frame(self, spec, pose, task, obstacle, center_bound,
                                        scene_control, checked, frame, side, start,
                                        mapping, translation, radius, now, expiry,
                                        obstacle_support, advice_only):
        """锁侧快复核：旧57层只按原期限使用，当前原帧必须碰到剩余扫掠。"""
        if (side not in ('left', 'right') or side not in self.locked_paths or
                scene_control is None or self.static_layer_expiry is None or
                self.control_broken or
                self.last_result is None or self.last_result.get('status') not in
                ('candidate', 'advice_candidate') or
                self.last_result.get(side, {}).get('status') != 'certified_observed' or
                self.identity != self._map_identity(spec, pose, task, center_bound,
                                                     scene_control)):
            return None
        grid = task['map_scope']
        rows, cols = self.engine.grid_shape(task)
        if self.static_layer_expiry.shape[:2] != (rows, cols):
            return None
        complete = np.all(self.static_layer_expiry > now, axis=(2, 3))
        inverse = np.linalg.inv(mapping)
        occupied = np.asarray(frame['obstacle_returns'], dtype=np.int32)
        if occupied.shape != np.asarray(frame['floor_returns_per_third']).shape[:2]:
            return None
        strong = _target_occupied_mask(occupied >= 3, spec['scope'], grid,
                                       (rows, cols), inverse, translation)
        suspect = _target_occupied_mask((occupied > 0) & (occupied < 3),
                                        spec['scope'], grid, (rows, cols),
                                        inverse, translation)
        negative_counts = np.asarray(frame.get('negative_ground_returns',
            np.zeros(occupied.shape, dtype=np.int32)), dtype=np.int32)
        if negative_counts.shape != occupied.shape:
            return None
        ground_strong = _target_occupied_mask(negative_counts >= 3,
            spec['scope'], grid, (rows, cols), inverse, translation)
        ground_weak = _target_occupied_mask(
            (negative_counts > 0) & (negative_counts < 3), spec['scope'],
            grid, (rows, cols), inverse, translation)
        pending = np.zeros((rows, cols), bool)
        for row, col in self.pending_sparse_since:
            pending[row, col] = True
        # 旧静态区出现椅体量化带以外的新强回波，不能再沿用受控场景。
        for row, col in np.argwhere(strong & complete):
            if not self._near_known_obstacle_projection(
                    _cell_bounds(grid, int(row), int(col)), obstacle, grid['cell_m']):
                return None
        states = np.where(complete, '已观测', '未知').astype('<U3')
        states[suspect | ground_weak | ground_strong | pending] = '未知'
        states[strong] = '受阻'
        visited_start = set()
        if self.engine.sweep(start, start, states, grid, radius, radius,
                             visited_start)[0] != '已观测':
            return None
        # 仅对旧证剩余段的外接格做精确SAT；完整目标图无需每帧重投影57层。
        old_certificate = self.last_result[side].get('certificate') or {}
        relevant = [
            (cell['row'], cell['col']) for cell in old_certificate.get('swept_cells', [])
            if _cell_bounds(grid, cell['row'], cell['col'])[3] >= start[1] - radius]
        relevant.extend(visited_start)
        if not relevant:
            return None
        r0 = max(0, min(row for row, _ in relevant) - 1)
        r1 = min(rows, max(row for row, _ in relevant) + 2)
        c0 = max(0, min(col for _, col in relevant) - 1)
        c1 = min(cols, max(col for _, col in relevant) + 2)
        subset_grid = dict(grid, x_min_m=grid['x_min_m'] + c0 * grid['cell_m'],
                           z_min_m=grid['z_min_m'] + r0 * grid['cell_m'])
        # 真正新原始地面/全高射线至少支持当前剩余扫掠中的一处；无关新帧不能续音。
        floor = np.asarray(frame['floor_returns_per_third'], dtype=np.int32) >= 1
        endpoint_only = checked.get('schema') == 'checked-spatial-endpoints.v1'
        if endpoint_only:
            if (spec['camera_to_world'].get('ground_expansion_mode') ==
                    'controlled_connected_raw'):
                floor |= (np.asarray(frame['candidate_floor_returns_per_third'],
                                     dtype=np.int32) >= 1)
            layers = floor[:, :, :, None]
        else:
            rays = np.asarray(frame['ray_counts'], dtype=np.int32) >= 1
            layers = np.concatenate((floor[:, :, :, None], np.moveaxis(rays, 0, -1)), axis=3)
        supported_subset = _target_subcell_layers(
            layers.reshape(layers.shape[0], layers.shape[1] * 3, layers.shape[3]),
            spec['scope'], subset_grid, (r1 - r0, c1 - c0), inverse, translation)
        current_positive = np.zeros((rows, cols), bool)
        current_positive[r0:r1, c0:c1] = (
            np.all(supported_subset[:, :, :, 0], axis=2) if endpoint_only else
            np.any(supported_subset, axis=(2, 3)))
        current_positive &= complete & ~strong & ~suspect & ~ground_weak & ~ground_strong & ~pending
        if not np.any(current_positive):
            return None
        prior_cells, prior_result = self.cells, self.last_result
        prior_path = dict(self.locked_paths[side])
        succeeded = False
        try:
            fast_cells = {}
            static_deadline = self.static_layer_expiry.min(axis=(2, 3))
            for row, col in np.argwhere(complete & ~strong & ~suspect &
                                        ~ground_strong & ~ground_weak & ~pending):
                key = int(row), int(col)
                old = prior_cells.get(key)
                if (old is None or not old.get('static_free_source_frame_id') or
                        not old.get('floor_source_frame_id')):
                    continue
                record = dict(old)
                record['state'] = '已观测'
                record['support_kind'] = 'controlled_static_free_memory'
                record['expires_at_s'] = min(float(static_deadline[key]),
                                             scene_control['valid_until_s'])
                if current_positive[key]:
                    record['source_frame_id'] = spec['source_frame_id']
                else:
                    record['source_frame_id'] = record['static_free_source_frame_id']
                fast_cells[key] = record
            self.cells = fast_cells
            self.last_result = {'source_frame_id': spec['source_frame_id']}
            locked_goal = tuple(self.locked_paths[side]['path'][-1])
            selected = self._side(side, states, grid, start, locked_goal, obstacle,
                                  radius, now, advice_only=advice_only,
                                  fast_axis=True)
            certificate = selected.get('certificate')
            if certificate is None:
                return None
            hit_count = sum(current_positive[cell['row'], cell['col']]
                            for cell in certificate['swept_cells'])
            if not hit_count:
                return None
            self._attach_width_margin(selected, cv2.distanceTransform(
                np.pad((states == '已观测').astype(np.uint8), 1),
                cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1], grid)
            certificate['current_revalidation'] = {
                'source_frame_id': spec['source_frame_id'],
                'raw_depth_sha256': checked.get('depth_sha256'),
                'current_support_kind': ('original_floor_three_thirds_only_no_new_free'
                    if endpoint_only else 'original_floor_or_ray_layers'),
                'positive_swept_cells': int(hit_count),
                'observed_at_monotonic_s': spec['frame_monotonic_s'],
                'no_new_strong_or_sparse_echo_on_remaining_path': True}
            certificate['earliest_expiry_s'] = min(certificate['earliest_expiry_s'], expiry)
            for segment in selected['segments'].values():
                if segment.get('earliest_expiry_s') is not None:
                    segment['earliest_expiry_s'] = min(segment['earliest_expiry_s'], expiry)
            final_now = self.monotonic_clock() if spec['evaluation_mode'] == 'live' else now
            if (final_now >= certificate['earliest_expiry_s'] or
                    final_now >= spec['frame_monotonic_s'] + spec['max_age_s']):
                return None
            if spec['evaluation_mode'] == 'live':
                self._live_sdk_time_valid(spec, pose, final_now,
                                          spec['frame_monotonic_s'])
            other = 'right' if side == 'left' else 'left'
            result = dict(prior_result)
            result.update({'status': 'advice_candidate' if advice_only else 'candidate',
                           'source_frame_id': spec['source_frame_id'],
                           'sequence': spec['frame_number'],
                           'observed_at_monotonic_s': spec['frame_monotonic_s'],
                           'evaluated_at_monotonic_s': final_now,
                           'source_valid_until_monotonic_s':
                               spec['frame_monotonic_s'] + spec['max_age_s'],
                           'valid_until_monotonic_s': certificate['earliest_expiry_s'],
                           'ground_source': spec['camera_to_world']['source'],
                           'ground_registration': _registration_summary(spec, task),
                           'inspector_backend': checked.get('inspector_backend'),
                           'start_center_xz_m': list(start),
                           'obstacle_support': {
                               'mode': obstacle_support,
                               'source_frame_id': obstacle['source_frame_id'],
                               'original_valid_until_s': obstacle.get(
                                   'original_valid_until_s', obstacle['valid_until_s']),
                               'effective_valid_until_s': obstacle['valid_until_s'],
                               'full_rear_known': not advice_only,
                               'measured_blocking_segment_far_m': obstacle['z_far_m']},
                           side: selected,
                           other: {'status': 'unknown', 'path_center_xz_m': None,
                                   'segments': {}, 'certificate': None,
                                   'missing': [{'side': other, 'segment': 'all',
                                                'reason': 'fast_locked_side_only'}]},
                           'revoke_previous': False, 'revoke_sides': [],
                           'current_frame_fast_revalidated': True})
            self.last_sequence = spec['frame_number']
            self.last_rgb_frame_number = pose['rgb_frame_id']
            self.last_time_s = spec['frame_monotonic_s']
            self.last_pose = rigid(pose['T_anchor_camera'], 'T_anchor_camera')
            for row, col in np.argwhere(suspect | ground_weak):
                self.pending_sparse_since[(int(row), int(col))] = spec['frame_monotonic_s']
            self.current_suspect_cells = set(self.pending_sparse_since)
            # 当前强回波永久撤销对应旧静态层，离开视野后也不能复活。
            self.static_layer_expiry[strong | ground_strong] = 0.
            for row, col in np.argwhere(strong | ground_strong):
                self.static_free_cells.pop((int(row), int(col)), None)
                if ground_strong[row, col]:
                    self.floor_cells.pop((int(row), int(col)), None)
            self.last_result = result
            succeeded = True
            return result
        finally:
            if not succeeded:
                self.cells = prior_cells
                self.last_result = prior_result
                self.locked_paths[side] = prior_path

    def update(self, spec, base, pose, task, obstacle, center_bound,
               checked_frame=None, scene_control=None, preferred_side=None):
        """仅返回候选证据；真实行动许可仍由上层独立合同判定。"""
        if not isinstance(spec, dict):
            raise ValueError('原空间帧须为对象')
        incoming_obstacle = obstacle
        obstacle, obstacle_support = self._effective_obstacle(incoming_obstacle, scene_control, spec)
        missing = []
        def need(condition, reason):
            if not condition:
                missing.append({'segment': 'all', 'reason': reason, 'xz_range_m': None})

        need(isinstance(pose, dict) and pose.get('tracking') == 'tracking'
             and pose.get('T_anchor_camera') is not None, 'pose_not_tracking')
        need(isinstance(pose, dict) and pose.get('evidence_mode') == spec.get('evaluation_mode')
             and pose.get('source_capture') == spec.get('source_capture')
             and pose.get('stream_id') == spec.get('stream_id')
             and pose.get('source_epoch') == spec.get('source_epoch')
             and pose.get('depth_frame_id') == spec.get('frame_number')
             and isinstance(pose.get('rgb_frame_id'), int)
             and not isinstance(pose.get('rgb_frame_id'), bool),
             'pose_depth_source_identity_missing_or_mixed')
        need(isinstance(spec.get('camera_to_world'), dict) and
             spec['camera_to_world'].get('source_kind') in ('wearable_calibrated', 'synthetic_fixture')
             and spec['camera_to_world'].get('version'), 'wearable_ground_transform_missing')
        if (isinstance(spec.get('camera_to_world'), dict) and
                spec['camera_to_world'].get('source_kind') == 'wearable_calibrated'):
            validity = spec['camera_to_world'].get('ground_validity')
            need(isinstance(validity, dict) and validity.get('source'),
                 'wearable_ground_valid_scope_missing')
            need(_wearable_ground_binding_valid(spec['camera_to_world'], spec, pose,
                                                task, center_bound, scene_control),
                 'wearable_ground_source_binding_missing')
        need(isinstance(spec.get('rgb_from_depth'), dict) and
             spec['rgb_from_depth'].get('source_kind') in ('sdk_current_profile', 'synthetic_fixture')
             and spec['rgb_from_depth'].get('version') and
             spec['rgb_from_depth'].get('matrix') is not None,
             'rgb_depth_extrinsic_missing')
        need(isinstance(center_bound, dict) and
             center_bound.get('source_kind') in ('wearable_measured_bound', 'synthetic_fixture')
             and center_bound.get('version') and center_bound.get('source') and
             center_bound.get('valid_scope') and
             _number(center_bound.get('max_offset_m')) and
             _number(center_bound.get('geometry_error_m')) and
             _number(center_bound.get('valid_until_s')),
             'camera_foot_to_body_center_bound_missing')
        need(isinstance(task, dict) and all(task.get(k) is not None for k in
             ('map_scope', 'origin_anchor_m', 'task_forward_anchor', 'goal_center_xz_m', 'task_id',
              'task_forward_source', 'goal_source', 'static_floor_ttl_source',
              'static_floor_bounds_source', 'ground_up_source', 'reference_epoch')) and
             task.get('task_axis_locked') is True and
             isinstance(pose, dict) and task['reference_epoch'] == pose.get('reference_epoch') and
             task.get('ground_up_anchor') is not None and
             _number(task.get('ground_up_tolerance_deg')) and
             0 <= task['ground_up_tolerance_deg'] <= 5 and
             task.get('static_floor_scope') in ('controlled_single_chair', 'synthetic_fixture') and
             isinstance(task.get('static_floor_bounds_xz_m'), (list, tuple)) and
             len(task['static_floor_bounds_xz_m']) == 4 and
             all(_number(v) for v in task['static_floor_bounds_xz_m']) and
             task['static_floor_bounds_xz_m'][0] < task['static_floor_bounds_xz_m'][1] and
             task['static_floor_bounds_xz_m'][2] < task['static_floor_bounds_xz_m'][3] and
             _number(task.get('static_floor_ttl_s')) and task['static_floor_ttl_s'] > 0 and
             _number(task.get('max_pose_step_m')) and task['max_pose_step_m'] > 0 and
             _number(task.get('max_pose_turn_deg')) and 0 < task['max_pose_turn_deg'] < 90 and
             task.get('pose_jump_source'),
             'locked_task_axis_goal_or_map_missing')
        need(isinstance(obstacle, dict) and all(obstacle.get(k) is not None for k in
             ('id', 'session_id', 'source_epoch', 'source_frame_id', 'source_kind',
              'valid_until_s', 'x_min_m', 'x_max_m', 'z_near_m', 'z_far_m', 'extent_complete')),
             'obstacle_extent_missing')
        body = spec.get('body', {})
        need(isinstance(body, dict) and all(_number(body.get(k)) for k in
             ('width_m', 'depth_m', 'height_m', 'clearance_m')) and
             abs(body['width_m'] - BODY_WIDTH_M) < 1e-6 and
             abs(body['depth_m'] - BODY_DEPTH_M) < 1e-6 and
             abs(body['height_m'] - BODY_HEIGHT_M) < 1e-6 and
             abs(body['clearance_m'] - SIDE_CLEARANCE_M) < 1e-6,
             'trial_body_profile_missing_or_changed')
        need(spec.get('evaluation_mode') in ('live', 'offline_replay') and
             ((spec.get('evaluation_mode') == 'live' and
               spec.get('sdk_timestamp_domain') in (SYSTEM_CLOCK, GLOBAL_CLOCK))
              or (spec.get('evaluation_mode') == 'offline_replay' and
                  spec.get('sdk_timestamp_domain') in (SYSTEM_CLOCK, GLOBAL_CLOCK))),
             'unsupported_clock_domain')
        boot_known = (isinstance(spec.get('boot_id'), str) and bool(spec['boot_id']) and
                      spec.get('evaluation_boot_id') == spec.get('boot_id'))
        recorded_context = (isinstance(spec.get('recording_context_id'), str) and
                            bool(spec['recording_context_id']) and
                            spec.get('source_boot_id_unknown') is True)
        need(spec.get('evaluation_session_id') == spec.get('session_id') and
             (boot_known if spec.get('evaluation_mode') == 'live' else
              boot_known or recorded_context),
             'live_boot_or_offline_recording_context_missing')
        if spec.get('evaluation_mode') == 'live':
            need(bool(self.current_boot_id) and spec.get('boot_id') == self.current_boot_id,
                 'current_os_boot_id_mismatch')
        if not missing:
            kinds = (spec['camera_to_world']['source_kind'], spec['rgb_from_depth']['source_kind'],
                     center_bound['source_kind'], obstacle['source_kind'])
            synthetic = any(kind == 'synthetic_fixture' for kind in kinds)
            if synthetic:
                consistent_kinds = (spec['evaluation_mode'] == 'offline_replay'
                                    and kinds[:3] == ('synthetic_fixture',) * 3
                                    and kinds[3] in ('synthetic_fixture',
                                                     'controlled_static_obstacle_memory'))
            else:
                consistent_kinds = (kinds[:3] == ('wearable_calibrated', 'sdk_current_profile',
                                                  'wearable_measured_bound')
                                    and kinds[3] in ('depth_observed_complete_extent',
                                                     'observed_depth_partial_extent',
                                                     'controlled_static_obstacle_memory'))
            need(consistent_kinds, 'synthetic_real_source_mixed_or_live')
            if not synthetic:
                depth_record = spec.get('depth')
                depth_serial = depth_record.get('serial') if isinstance(depth_record, dict) else None
                extrinsic = spec['rgb_from_depth']
                try:
                    intrinsics_match = (
                        extrinsic.get('depth_intrinsics_sha256') == intrinsics_fingerprint(spec['intrinsics'])
                        and extrinsic.get('color_intrinsics_sha256') == intrinsics_fingerprint(
                            spec['color_intrinsics']))
                except (ValueError, KeyError, TypeError):
                    intrinsics_match = False
                need(isinstance(depth_serial, str) and bool(depth_serial) and
                     extrinsic.get('device_serial') == depth_serial and
                     extrinsic.get('session_id') == spec.get('session_id') and
                     isinstance(extrinsic.get('source'), str) and bool(extrinsic['source']) and
                     intrinsics_match, 'current_sdk_profile_extrinsic_binding_missing')
                need(_center_bound_binding_valid(center_bound, spec, pose),
                     'wearable_center_bound_source_binding_missing')
        if missing:
            self.reset()
            return self._unknown(spec, '缺少同源全身连续绕行依据', missing, revoke=True)
        try:
            now = (max(spec['evaluation_monotonic_s'], self.monotonic_clock())
                   if spec['evaluation_mode'] == 'live' else spec['evaluation_monotonic_s'])
            observed = spec['frame_monotonic_s']
            sequence = spec['frame_number']
            epoch = spec['source_epoch']
            if (not all(_number(x) for x in (now, observed, spec['max_age_s'], spec['sdk_timestamp_ms'],
                                             pose.get('rgb_timestamp_ms'), pose.get('valid_until_ms')))
                    or not isinstance(sequence, int) or isinstance(sequence, bool)
                    or not isinstance(epoch, int) or isinstance(epoch, bool)
                    or now < observed or now >= observed + spec['max_age_s']
                    or spec.get('age_origin') != ('host_monotonic' if spec['evaluation_mode'] == 'live'
                                                   else 'offline_injected')
                    or pose.get('session_id') != spec.get('session_id')
                    or pose.get('frame_id') != spec.get('source_frame_id')
                    or not isinstance(pose.get('reference_epoch'), int)
                    or isinstance(pose.get('reference_epoch'), bool)
                    or pose.get('clock') != spec.get('sdk_timestamp_domain')
                    or abs(pose['rgb_timestamp_ms'] - spec['sdk_timestamp_ms']) > 35
                    or obstacle['session_id'] != spec['session_id']
                    or obstacle['source_epoch'] != epoch
                    or not ((obstacle['source_kind'] in ('depth_observed_complete_extent',
                                                        'synthetic_fixture',
                                                        'controlled_static_obstacle_memory') and
                             obstacle['extent_complete'] is True) or
                            (obstacle['source_kind'] == 'observed_depth_partial_extent' and
                             obstacle['extent_complete'] is False and
                             obstacle_support == 'current_partial_observed_blocking_segment') or
                            (spec['evaluation_mode'] == 'offline_replay' and
                             obstacle['source_kind'] == 'synthetic_fixture' and
                             obstacle['extent_complete'] is False and
                             obstacle_support == 'synthetic_partial_observed_segment'))
                    or not _number(obstacle['valid_until_s'])
                    or center_bound['max_offset_m'] < 0 or center_bound['geometry_error_m'] < 0
                    or (center_bound['source_kind'] == 'wearable_measured_bound' and
                        (center_bound['max_offset_m'] <= 0 or
                         center_bound['valid_scope'] != 'full_wearable_head_motion'))
                    or now >= obstacle['valid_until_s'] or now >= center_bound['valid_until_s']):
                raise ValueError('来源、时钟、完整障碍边界或原期限无效')
            pose_remaining = (pose['valid_until_ms'] - spec['sdk_timestamp_ms']) / 1000
            if pose_remaining <= 0 or now >= observed + pose_remaining:
                raise ValueError('局部位姿原期限已过')
            if spec['evaluation_mode'] == 'live':
                self._live_sdk_time_valid(spec, pose, now, observed)
            if scene_control is not None:
                if not self._controlled_scene_valid(scene_control, spec, obstacle, now):
                    raise ValueError('受控静态单椅场景来源或期限无效')
                if self.bound_obstacle_id is not None and obstacle['id'] != self.bound_obstacle_id:
                    raise ValueError('受控单椅首次绑定ID改变')
                free_bounds = task.get('static_free_bounds_xz_m')
                control_bounds = scene_control['bounds_xz_m']
                if (not _number(task.get('static_free_ttl_s')) or
                        not task['static_free_ttl_s'] > 0 or
                        not isinstance(task.get('static_free_ttl_source'), str) or
                        not task['static_free_ttl_source'] or
                        not _number(task.get('static_structure_ttl_s')) or
                        not task['static_structure_ttl_s'] > 0 or
                        not isinstance(task.get('static_structure_ttl_source'), str) or
                        not task['static_structure_ttl_source'] or
                        not isinstance(task.get('static_free_bounds_source'), str) or
                        not task['static_free_bounds_source'] or
                        not isinstance(free_bounds, (list, tuple)) or len(free_bounds) != 4 or
                        not all(_number(value) for value in free_bounds) or
                        not (control_bounds[0] <= free_bounds[0] < free_bounds[1] <= control_bounds[1]
                                 and control_bounds[2] <= free_bounds[2] < free_bounds[3] <= control_bounds[3])):
                    raise ValueError('静态全高空闲记忆缺有界范围或试验期限来源')
                if (self.obstacle_record is not None and obstacle_support == 'current_depth_extent'
                        and self.obstacle_record['scene_id'] == scene_control['id']):
                    old = self.obstacle_record['obstacle']
                    if any(abs(obstacle[k] - old[k]) > task['map_scope']['cell_m'] for k in
                           ('x_min_m', 'x_max_m', 'z_near_m', 'z_far_m')):
                        raise ValueError('受控椅体完整边界变化，静态场景已失效')
            else:
                free_bounds = None
            key = self._map_identity(spec, pose, task, center_bound, scene_control)
            revoked = self.identity is not None and self.identity != key
            if revoked:
                self.reset()
            obstacle_signature = ((obstacle['id'], 'partial_observed') if
                                  obstacle_support in ('current_partial_observed_blocking_segment',
                                                       'synthetic_partial_observed_segment') else
                                  (obstacle['id'], *(obstacle[k] for k in
                                      ('x_min_m', 'x_max_m', 'z_near_m', 'z_far_m'))))
            if self.last_obstacle_signature is not None and obstacle_signature != self.last_obstacle_signature:
                self.locked_paths.clear()
                revoked = True
            if self.last_sequence is not None and (sequence <= self.last_sequence or
                                                   pose['rgb_frame_id'] <= self.last_rgb_frame_number or
                                                   observed <= self.last_time_s):
                self.reset()
                return self._unknown(spec, '旧帧或原始时间逆序',
                                     [{'segment': 'all', 'reason': 'stale_source', 'xz_range_m': None}], revoke=True)
            current_pose = rigid(pose['T_anchor_camera'], 'T_anchor_camera')
            if self.last_pose is not None:
                step = float(np.linalg.norm(current_pose[:3, 3] - self.last_pose[:3, 3]))
                relative = self.last_pose[:3, :3].T @ current_pose[:3, :3]
                turn = math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
                if step > task['max_pose_step_m'] or turn > task['max_pose_turn_deg']:
                    raise ValueError('位姿跳变超出已声明来源界')
            start, mapping, translation = self._axes(spec, pose, task)
            goal = tuple(float(x) for x in task['goal_center_xz_m'])
            if len(goal) != 2 or not all(_number(x) for x in goal):
                raise ValueError('终点身体中心无效')
            if not all(_number(obstacle[k]) for k in
                       ('x_min_m', 'x_max_m', 'z_near_m', 'z_far_m')):
                raise ValueError('障碍范围非数值')
            if (obstacle['x_min_m'] >= obstacle['x_max_m'] or
                    obstacle['z_near_m'] >= obstacle['z_far_m']):
                raise ValueError('障碍范围无效')
            grid = task['map_scope']
            self.engine.grid_shape(task)
            if abs(grid['cell_m'] - spec['scope']['cell_m']) > 1e-6:
                raise ValueError('来源与任务网格分辨率不一致')
            advice_only = obstacle_support in ('current_partial_observed_blocking_segment',
                                               'synthetic_partial_observed_segment')
            if self.last_goal_signature is not None and tuple(goal) != self.last_goal_signature:
                self.locked_paths.clear()
                revoked = True
            body_radius = math.hypot(BODY_WIDTH_M / 2 + SIDE_CLEARANCE_M,
                                     BODY_DEPTH_M / 2 + SIDE_CLEARANCE_M)
            radius = body_radius + center_bound['max_offset_m'] + center_bound['geometry_error_m']
            continuation = task.get('forward_continuation_m')
            if (not _number(continuation) or continuation <= 0 or
                    not isinstance(task.get('forward_continuation_source'), str) or
                    not task['forward_continuation_source']):
                raise ValueError('局部旁路缺前向接续和停步余量来源')
            if goal[1] + 1e-9 < obstacle['z_far_m'] + radius + continuation or start[1] >= goal[1]:
                raise ValueError('椅后出口或当前位置不在当前任务范围')
            # 本模块是局部旁路，不擅自要求回到保存路线x=0；需路线复位时交RouteNavigator。
            requested_lateral = abs(goal[0])
            left_goal = (max(obstacle['x_max_m'] + radius + grid['cell_m'],
                             requested_lateral), goal[1])
            right_goal = (min(obstacle['x_min_m'] - radius - grid['cell_m'],
                              -requested_lateral), goal[1])
            expiry = min(observed + spec['max_age_s'], observed + pose_remaining,
                         obstacle['valid_until_s'], center_bound['valid_until_s'],
                         scene_control['valid_until_s'] if scene_control else math.inf)
            previous_sides = ({side for side in ('left', 'right')
                               if isinstance(self.last_result, dict) and
                               isinstance(self.last_result.get(side), dict) and
                               self.last_result[side].get('status') == 'certified_observed'})
            checked = checked_frame if checked_frame is not None else self.check(spec, base)
            frame = _checked_result(spec, base, checked, allow_endpoint=True)
            if frame['frame_age_s'] < 0 or frame['verdict'] == '未知' and '过期' in frame['reason']:
                raise ValueError('原深度检查已过期')
            if (preferred_side in ('left', 'right') and not revoked and
                    self.last_goal_signature == tuple(goal) and
                    self.last_obstacle_signature == obstacle_signature):
                fast = self._verify_locked_on_current_frame(
                    spec, pose, task, obstacle, center_bound, scene_control,
                    checked, frame, preferred_side, start, mapping, translation,
                    radius, now, expiry, obstacle_support, advice_only)
                if fast is not None:
                    return fast
            if checked.get('schema') == 'checked-spatial-endpoints.v1':
                checked = self.check(spec, base)
                frame = _checked_result(spec, base, checked)
            self.last_result = {'source_frame_id': spec['source_frame_id']}
            states = self._fuse(frame, spec, grid, mapping, translation, expiry,
                                (task['static_floor_ttl_s'] if scene_control is not None else
                                 min(task['static_floor_ttl_s'], spec['max_age_s'])),
                                task['static_floor_bounds_xz_m'],
                                scene_control, task['static_free_ttl_s'] if scene_control else 0,
                                free_bounds, pose, now, checked.get('depth_sha256'),
                                obstacle=obstacle, current_center=start)
            if self.control_broken:
                raise ValueError(f'受控静态空闲区出现新阻挡，旧记忆已失效：{self.control_broken_cells[:3]}')
            if scene_control is not None and obstacle_support == 'current_depth_extent':
                if self.bound_obstacle_id is None:
                    self.bound_obstacle_id = obstacle['id']
                self.obstacle_record = {
                    'scene_id': scene_control['id'], 'obstacle': dict(obstacle),
                    'source_frame_id': obstacle['source_frame_id'],
                    'original_valid_until_s': obstacle['valid_until_s'],
                    'static_expires_at_s': min(observed + task['static_structure_ttl_s'],
                                               scene_control['valid_until_s']),
                    'capture_pose_frame_id': pose['frame_id'],
                    'capture_pose_quality': pose.get('quality')}
            elif scene_control is not None and advice_only and self.bound_obstacle_id is None:
                self.bound_obstacle_id = obstacle['id']
            self.identity = key
            self.last_sequence = sequence
            self.last_rgb_frame_number = pose['rgb_frame_id']
            self.last_time_s = observed
            self.last_pose = current_pose
            self.last_obstacle_signature = obstacle_signature
            self.last_goal_signature = tuple(goal)
            distance_cells = cv2.distanceTransform(
                np.pad((states == '已观测').astype(np.uint8), 1),
                cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
            left = self._choose_side('left', states, grid, start, goal[1],
                                     requested_lateral, obstacle, radius, now,
                                     advice_only=advice_only,
                                     distance_cells=distance_cells)
            right = self._choose_side('right', states, grid, start, goal[1],
                                      requested_lateral, obstacle, radius, now,
                                      advice_only=advice_only,
                                      distance_cells=distance_cells)
            for side in (left, right):
                for segment in side['segments'].values():
                    if segment['earliest_expiry_s'] is not None:
                        segment['earliest_expiry_s'] = min(segment['earliest_expiry_s'], expiry)
                if side['certificate'] is not None:
                    side['certificate']['earliest_expiry_s'] = min(
                        side['certificate']['earliest_expiry_s'], expiry)
            certs = [side['certificate']['earliest_expiry_s'] for side in (left, right)
                     if side['certificate'] is not None]
            current_sides = {side for side, value in (('left', left), ('right', right))
                             if value['status'] == 'certified_observed'}
            revoked_sides = sorted(previous_sides - current_sides)
            if spec['evaluation_mode'] == 'live':
                final_now = self.monotonic_clock()
                self._live_sdk_time_valid(spec, pose, final_now, observed)
                if (final_now >= observed + spec['max_age_s'] or
                        final_now >= observed + pose_remaining or
                        final_now >= min(obstacle['valid_until_s'], center_bound['valid_until_s'],
                                         scene_control['valid_until_s'] if scene_control else math.inf) or
                        (certs and final_now >= min(certs))):
                    raise ValueError('计算完成时原帧、当前位姿或路径格已过期')
                now = final_now
            result = {'schema': 'local-bypass-evidence.v1',
                      'status': ('advice_candidate' if advice_only else 'candidate') if certs else 'unknown',
                      'boot_id': spec.get('boot_id'),
                      'recording_context_id': spec.get('recording_context_id'),
                      'source_boot_id_unknown': spec.get('source_boot_id_unknown') is True,
                      'session_id': spec['session_id'], 'source_epoch': epoch,
                      'source_frame_id': spec['source_frame_id'], 'sequence': sequence,
                      'sdk_clock_domain': spec['sdk_timestamp_domain'],
                      'deadline_clock_domain': ('host_monotonic_same_boot' if spec['evaluation_mode'] == 'live'
                                                else 'recorded_monotonic_context'),
                      'observed_at_monotonic_s': observed,
                      'evaluated_at_monotonic_s': now,
                      'source_valid_until_monotonic_s': observed + spec['max_age_s'],
                      'valid_until_monotonic_s': min(certs) if certs else None,
                      'reference_epoch': pose['reference_epoch'],
                      'coordinate_frame': 'task_ground_x_left_z_forward',
                      'body': {'width_m': BODY_WIDTH_M, 'depth_m': BODY_DEPTH_M,
                               'height_m': BODY_HEIGHT_M, 'clearance_each_side_m': SIDE_CLEARANCE_M,
                               'profile_source': body['source']},
                      'envelope': {'body_radius_m': body_radius,
                                   'camera_foot_to_body_center_bound_m': center_bound['max_offset_m'],
                                   'geometry_error_bound_m': center_bound['geometry_error_m'],
                                   'effective_radius_m': radius,
                                   'offset_bound_source': center_bound['source'],
                                   'valid_scope': center_bound['valid_scope']},
                      'static_floor': {'ttl_s': task['static_floor_ttl_s'],
                                       'scope': task['static_floor_scope'],
                                       'bounds_xz_m': task['static_floor_bounds_xz_m'],
                                       'bounds_source': task['static_floor_bounds_source'],
                                       'ttl_source': task['static_floor_ttl_source'],
                                       'old_floor_does_not_extend_dynamic_clearance': True},
                      'controlled_static_free': ({'scene_id': scene_control['id'],
                                                  'bound_obstacle_id': self.bound_obstacle_id,
                                                  'scene_source': scene_control['source'],
                                                  'scene_valid_until_s': scene_control['valid_until_s'],
                                                  'ttl_s': task['static_free_ttl_s'],
                                                  'ttl_source': task['static_free_ttl_source'],
                                                  'bounds_xz_m': free_bounds,
                                                  'bounds_source': task['static_free_bounds_source']}
                                                 if scene_control is not None else None),
                      'task_forward_source': task['task_forward_source'],
                      'ground_source': spec['camera_to_world']['source'],
                      'ground_registration': _registration_summary(spec, task),
                      'inspector_backend': checked.get('inspector_backend'),
                      'obstacle_id': obstacle['id'], 'start_center_xz_m': list(start),
                      'obstacle_support': {'mode': obstacle_support,
                                           'source_frame_id': obstacle['source_frame_id'],
                                           'original_valid_until_s': obstacle.get('original_valid_until_s',
                                                                                  obstacle['valid_until_s']),
                                           'effective_valid_until_s': obstacle['valid_until_s'],
                                           'full_rear_known': not advice_only,
                                           'measured_blocking_segment_far_m': obstacle['z_far_m']},
                      'goal_center_xz_m': list(goal), 'left': left, 'right': right,
                      'movement_permission': False,
                      'revoke_previous': revoked or bool(revoked_sides),
                      'revoke_sides': revoked_sides,
                      'evidence_type': 'synthetic_fixture' if synthetic else 'saved_or_live_depth'}
            self.last_result = result
            return result
        except (ValueError, KeyError, TypeError, IndexError, OSError,
                np.linalg.LinAlgError) as error:
            self.reset()
            return self._unknown(spec, f'输入或几何依据无效：{error}',
                                 [{'segment': 'all', 'reason': str(error), 'xz_range_m': None}], revoke=True)

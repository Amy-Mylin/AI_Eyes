"""候选专用原Z16地面/占用/全高射线通道；不生成展示、量宽或动作许可。"""

import math

import numpy as np

from check import read_input


def inspect_channels(spec, base, *, ray_counter, input_reader=read_input,
                     array_channels=False, include_rays=True,
                     sample_free_phase=None):
    """使用原check的输入门及射线判据，提前返回绕行所需计数。"""
    raw, scale, intr, pose, scope, body, path = input_reader(spec, base)
    body_ready = all(body.get(key) is not None for key in
                     ('width_m', 'height_m', 'depth_m', 'clearance_m'))
    body_ready &= all(isinstance(body.get(key), str) and '待' not in body[key]
                      for key in ('width_source', 'height_source',
                                  'depth_source', 'clearance_source'))
    analysis_height = body['height_m'] if body_ready else scope['measurement_height_m']
    depth = raw.astype(np.float64) * scale
    valid = (raw != 0) & (raw != 65535) & (depth > .1) & (depth < 8)
    yy, xx = np.indices(raw.shape)
    camera = np.stack(((xx[valid] - intr['cx']) * depth[valid] / intr['fx'],
                       (yy[valid] - intr['cy']) * depth[valid] / intr['fy'],
                       depth[valid]), axis=0)
    world = pose[:3, :3] @ camera + pose[:3, 3:4]
    x, y, z = world
    rows = round((scope['far_m'] - scope['near_m']) / scope['cell_m'])
    cols = round((scope['right_m'] - scope['left_m']) / scope['cell_m'])
    shape = rows, cols
    cell = scope['cell_m']
    floor_tolerance = min(.04, cell / 2)
    grid_col = np.floor((x - scope['left_m']) / cell).astype(int)
    grid_row = np.floor((z - scope['near_m']) / cell).astype(int)
    inside_grid = ((grid_col >= 0) & (grid_col < cols) &
                   (grid_row >= 0) & (grid_row < rows))
    ground = (np.abs(y) <= floor_tolerance) & inside_grid
    candidate_bounds = spec['camera_to_world'].get('ground_candidate_bounds_xz_m')
    candidate_floor = np.zeros(shape + (3,), dtype=np.int32)
    if candidate_bounds is not None:
        if (spec['camera_to_world'].get('ground_expansion_mode') !=
                'controlled_connected_raw' or
                not isinstance(candidate_bounds, (list, tuple)) or
                len(candidate_bounds) != 4 or
                not all(isinstance(v, (int, float)) and math.isfinite(v)
                        for v in candidate_bounds) or
                not (candidate_bounds[0] < candidate_bounds[1] and
                     candidate_bounds[2] < candidate_bounds[3])):
            raise ValueError('受控地面新候选范围无效')
        candidate = (ground & (x >= candidate_bounds[0]) &
                     (x < candidate_bounds[1]) &
                     (z >= candidate_bounds[2]) &
                     (z < candidate_bounds[3]))
        cr, cc = grid_row[candidate], grid_col[candidate]
        thirds = np.minimum(2, np.floor(
            ((x[candidate] - scope['left_m']) / cell % 1) * 3).astype(int))
        candidate_floor = np.bincount((cr * cols + cc) * 3 + thirds,
            minlength=rows * cols * 3).reshape(rows, cols, 3).astype(np.int32)
    ground_validity = spec['camera_to_world'].get('ground_validity')
    qualified = np.ones(shape, dtype=bool)
    if ground_validity is not None:
        ground &= ((x >= ground_validity['x_min_m']) & (x < ground_validity['x_max_m']) &
                   (z >= ground_validity['z_near_m']) & (z < ground_validity['z_far_m']))
        x0 = scope['left_m'] + np.arange(cols) * cell
        z0 = scope['near_m'] + np.arange(rows) * cell
        from check import calibration_edge_tolerance
        edge = {key: calibration_edge_tolerance(ground_validity[key], cell)
                for key in ('x_min_m', 'x_max_m', 'z_near_m', 'z_far_m')}
        qualified = ((x0 >= ground_validity['x_min_m'] - edge['x_min_m']) &
                     (x0 + cell <= ground_validity['x_max_m'] + edge['x_max_m']))[None, :] & (
                     (z0 >= ground_validity['z_near_m'] - edge['z_near_m']) &
                     (z0 + cell <= ground_validity['z_far_m'] + edge['z_far_m']))[:, None]
    rr, cc = grid_row[ground], grid_col[ground]
    ground_x = x[ground]
    thirds = np.minimum(2, np.floor(((ground_x - scope['left_m']) / cell % 1) * 3).astype(int))
    floor = np.bincount(((rr * cols + cc) * 3 + thirds),
                        minlength=rows * cols * 3).reshape(rows, cols, 3).astype(np.int32)
    floor[~qualified] = 0
    bound = spec['camera_to_world'].get('ground_contradiction_bound_m')
    if bound is None and spec.get('evaluation_mode') == 'offline_replay' and (
            spec['camera_to_world'].get('source_kind') == 'synthetic_fixture'):
        bound = 2 * floor_tolerance
    if (not isinstance(bound, (int, float)) or not math.isfinite(bound) or
            bound < 2 * floor_tolerance or bound > .5):
        raise ValueError('地面低回波反证缺本次有来源的垂直误差界')
    camera_y = float(pose[1, 3])
    if not math.isfinite(camera_y) or camera_y <= bound:
        raise ValueError('当前深度光心高度不足以核低地回波')
    low = y < -bound
    negative_ground = np.zeros(shape, dtype=np.int32)
    if np.any(low):
        # 原深度点低于已核平面时，射线穿旧平面处和端点均为原地面的反证。
        factor = camera_y / (camera_y - y[low])
        plane_x = pose[0, 3] + factor * (x[low] - pose[0, 3])
        plane_z = pose[2, 3] + factor * (z[low] - pose[2, 3])
        def counts(xx, zz):
            row = np.floor((zz - scope['near_m']) / cell).astype(int)
            col = np.floor((xx - scope['left_m']) / cell).astype(int)
            in_range = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
            bounds = candidate_bounds if candidate_bounds is not None else (
                [ground_validity['x_min_m'], ground_validity['x_max_m'],
                 ground_validity['z_near_m'], ground_validity['z_far_m']]
                if ground_validity is not None else None)
            if bounds is not None:
                in_range &= ((xx >= bounds[0]) & (xx < bounds[1]) &
                             (zz >= bounds[2]) & (zz < bounds[3]))
            return np.bincount(row[in_range] * cols + col[in_range],
                               minlength=rows * cols).reshape(shape).astype(np.int32)
        negative_ground = np.maximum(counts(plane_x, plane_z),
                                     counts(x[low], z[low]))
        if candidate_bounds is None:
            negative_ground[~qualified] = 0
    obstacle = (y >= min(.06, cell)) & (y <= analysis_height)
    keep = obstacle & inside_grid
    rr, cc = grid_row[keep], grid_col[keep]
    occupied = np.bincount(rr * cols + cc,
                           minlength=rows * cols).reshape(rows, cols).astype(np.int32)
    rays = (ray_counter(x, y, z, valid, pose, intr, scope, analysis_height, rows, cols)
            if include_rays else None)
    sampled_rays = None
    if not include_rays and sample_free_phase is not None:
        if (ray_counter is None or not isinstance(sample_free_phase, tuple) or
                len(sample_free_phase) != 2 or
                not all(type(v) is int and 0 <= v < 4 for v in sample_free_phase)):
            raise ValueError('稀疏原自由射线采样相位无效')
        phase_mask = np.zeros(valid.shape, dtype=bool)
        phase_mask[sample_free_phase[1]::4, sample_free_phase[0]::4] = True
        selected = phase_mask[valid]
        sampled_rays = ray_counter(x[selected], y[selected], z[selected],
            np.ones(int(selected.sum()), dtype=bool), pose, intr, scope,
            analysis_height, rows, cols)
    observed = (np.all(floor >= 1, axis=2) & np.all(rays >= 1, axis=(0, 3))
                if include_rays else np.zeros(shape, dtype=bool))
    state = np.full(shape, '未知', dtype='<U3')
    state[observed] = '已观测'
    state[occupied >= 3] = '受阻'
    state[(occupied > 0) & (occupied < 3)] = '未知'
    age = spec['evaluation_monotonic_s'] - spec['frame_monotonic_s']
    fresh = 0 <= age <= spec['max_age_s']
    if not fresh:
        state[:] = '未知'
    synthetic = spec.get('evidence_type') == 'synthetic_first_hit_z16'
    return {
        'schema': ('spatial-check-channels.v1' if include_rays else
                   'spatial-check-endpoints.v1'),
        'evidence': 'synthetic-depth-derived' if synthetic else 'depth-derived',
        'synthetic': synthetic,
        'boot_id': spec.get('boot_id'), 'session_id': spec.get('session_id'),
        'evaluation_boot_id': spec.get('evaluation_boot_id'),
        'evaluation_session_id': spec.get('evaluation_session_id'),
        'frame_number': spec.get('frame_number'),
        'sdk_timestamp_ms': spec.get('sdk_timestamp_ms'),
        'sdk_timestamp_domain': spec.get('sdk_timestamp_domain'),
        'frame_monotonic_s': spec['frame_monotonic_s'],
        'evaluation_monotonic_s': spec['evaluation_monotonic_s'],
        'evaluation_mode': spec['evaluation_mode'], 'age_origin': spec['age_origin'],
        'max_age_s': spec['max_age_s'], 'frame_age_s': round(age, 3),
        'verdict': '通道已检' if fresh else '未知',
        'reason': ('地面和全高射线计数已检，非行动许可' if include_rays else
                   '仅当前原深度端点/地面反证已检；没有全高空闲射线')
                  if fresh else '深度帧过期或时间无效',
        'movement_permission': False,
        'analysis_height_m': analysis_height,
        'grid': state if array_channels else state.tolist(),
        'floor_returns_per_third': floor if array_channels else floor.tolist(),
        'candidate_floor_returns_per_third': (candidate_floor if array_channels else
                                              candidate_floor.tolist()),
        'obstacle_returns': occupied if array_channels else occupied.tolist(),
        'negative_ground_returns': (negative_ground if array_channels else
                                    negative_ground.tolist()),
        'ground_qualified_cells': qualified if array_channels else qualified.tolist(),
        'scope': scope, 'body': body,
        'sources': {'depth': spec['depth']['source'], 'depth_file': str(path),
                    'intrinsics': intr['source'],
                    'camera_to_world': spec['camera_to_world']['source']},
        **({'ray_counts': rays if array_channels else rays.tolist()}
           if include_rays else {}),
        **({'sampled_ray_counts': sampled_rays if array_channels else
            sampled_rays.tolist(), 'sampled_phase_xy': list(sample_free_phase)}
           if sampled_rays is not None else {}),
    }

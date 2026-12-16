"""固定机位单帧直带摘要；仅比较空间证据，不生成移动许可。"""

from __future__ import annotations

import math


_STATES = {'已观测', '受阻', '未知'}
_EPS_M = 1e-9  # 只抵消十进制网格边界的二进制表示误差。
_FIXED_HEIGHT_M = 1.78


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须为有限数字')
    return float(value)


def _runs(columns):
    start = None
    for index, usable in enumerate([*columns, False]):
        if usable and start is None:
            start = index
        elif not usable and start is not None:
            yield start, index  # 左闭右开列号。
            start = None


def _band(start, end, left, cell):
    x0, x1 = left + start * cell, left + end * cell
    return {'left_x_m': round(x0, 6), 'right_x_m': round(x1, 6),
            'width_m': round(x1 - x0, 6), 'column_range': [start, end]}


def _nearest_center(runs, left, cell, required):
    """从全部合格直带选离镜头中心最近的身体中心，不限于最宽带。"""
    choices = []
    half = required / 2
    for start, end in runs:
        x0, x1 = left + start * cell, left + end * cell
        if x1 - x0 + _EPS_M < required:
            continue
        center_min, center_max = x0 + half, x1 - half
        if center_min > center_max:  # 仅可能是浮点误差。
            center_min = center_max = (x0 + x1) / 2
        offset = min(max(0.0, center_min), center_max)
        choices.append((abs(offset), offset, start, end, center_min, center_max))
    if not choices:
        return None
    _, offset, start, end, center_min, center_max = min(choices)
    return {'body_center_x_range_m': [round(center_min, 6), round(center_max, 6)],
            'nearest_zero_offset_m': round(offset, 6),
            'support_band': _band(start, end, left, cell)}


def summarize_lanes(result):
    """摘要 check.inspect 的同一帧全高网格。

    每列必须在 [near_m, far_m) 的每一纵深格均合格；该范围不覆盖镜头到
    near_m 之间，也不推导从当前站位到候选直带的侧移轨迹。人体中心的 z
    几何区间为 [near_m + depth_m/2, far_m - depth_m/2]，仅表示人体全长
    留在检查窗内；右端检查边界及窗外空间没有观测依据。
    """
    if not isinstance(result, dict) or result.get('schema') != 'spatial-check-result.v2':
        raise ValueError('需要 check.inspect 的本帧结果')
    scope = result.get('scope')
    if not isinstance(scope, dict):
        raise ValueError('缺少检查窗')
    left, right, near, far, cell = (_finite(scope.get(k), k) for k in
                                    ('left_m', 'right_m', 'near_m', 'far_m', 'cell_m'))
    if not (left < 0 < right and 0 < near < far and cell > 0):
        raise ValueError('检查窗或网格尺寸无效')
    cols = round((right - left) / cell)
    rows = round((far - near) / cell)
    if (not 1 <= cols <= 100 or not 1 <= rows <= 100
            or abs(left + cols * cell - right) > 1e-6
            or abs(near + rows * cell - far) > 1e-6):
        raise ValueError('检查窗与网格不一致')
    grid = result.get('grid')
    if (not isinstance(grid, list) or len(grid) != rows
            or any(not isinstance(row, list) or len(row) != cols
                   or any(state not in _STATES for state in row) for row in grid)):
        raise ValueError('网格尺寸或状态无效')
    if abs(_finite(result.get('analysis_height_m'), 'analysis_height_m') - _FIXED_HEIGHT_M) > 1e-6:
        raise ValueError('本摘要仅接受同帧 1.78 米全高网格')

    body = result.get('body')
    if not isinstance(body, dict):
        raise ValueError('缺少人体参数')
    if result.get('body_parameters_status') not in ('complete_provisional', 'pending'):
        raise ValueError('人体参数状态无效')
    body_complete = result.get('body_parameters_status') == 'complete_provisional'
    required = result.get('required_width_m')
    if body_complete:
        width, height, depth, clearance = (_finite(body.get(k), k) for k in
                                           ('width_m', 'height_m', 'depth_m', 'clearance_m'))
        if (width <= 0 or height <= 0 or depth <= 0 or clearance < 0
                or depth >= far - near):
            raise ValueError('人体参数无效')
        if any(not isinstance(body.get(k), str) or not body[k].strip() or '待' in body[k]
               for k in ('width_source', 'height_source', 'depth_source', 'clearance_source')):
            raise ValueError('人体参数来源未完成')
        required = _finite(required, 'required_width_m')
        if (required <= 0 or required > right - left + _EPS_M
                or abs(required - (width + 2 * clearance)) > 0.000501
                or abs(_FIXED_HEIGHT_M - height) > 1e-6):
            raise ValueError('人体宽高与当前网格分析不一致')
    elif required is not None:
        raise ValueError('人体未完成时不得声明所需宽度')

    observed_at = _finite(result.get('frame_monotonic_s'), 'frame_monotonic_s')
    evaluated_at = _finite(result.get('evaluation_monotonic_s'), 'evaluation_monotonic_s')
    max_age = _finite(result.get('max_age_s'), 'max_age_s')
    if max_age <= 0:
        raise ValueError('最大帧龄无效')
    mode = result.get('evaluation_mode')
    if mode not in ('live', 'offline_replay'):
        raise ValueError('帧模式无效')
    clock_ok = (result.get('age_origin') == ('host_monotonic' if mode == 'live' else 'offline_injected'))
    if mode == 'live':
        clock_ok &= (result.get('boot_id') == result.get('evaluation_boot_id')
                     and result.get('session_id') == result.get('evaluation_session_id')
                     and bool(result.get('boot_id')) and bool(result.get('session_id')))
    fresh = clock_ok and 0 <= evaluated_at - observed_at <= max_age
    original = result.get('verdict')
    if original not in ('通过候选', '空间不足', '未知'):
        raise ValueError('中心直行结论无效')
    centered = original if fresh and body_complete else '未知'
    if centered == '通过候选':
        half = required / 2
        centered_columns = [col for col in range(cols)
                            if left + col * cell < half - _EPS_M
                            and left + (col + 1) * cell > -half + _EPS_M]
        if not centered_columns or any(grid[row][col] != '已观测'
                                       for row in range(rows) for col in centered_columns):
            centered = '未知'
    # 原检查结论只可维持或撤销，不由侧边几何反推升级。
    if not fresh:
        observed_runs, possible_runs = [], []
    else:
        observed_runs = list(_runs([all(row[col] == '已观测' for row in grid)
                                    for col in range(cols)]))
        possible_runs = list(_runs([all(row[col] != '受阻' for row in grid)
                                    for col in range(cols)]))

    def widest(runs):
        if not runs:
            return None
        start, end = min(runs, key=lambda pair: (-(pair[1] - pair[0]),
                                                  abs(left + (pair[0] + pair[1]) * cell / 2)))
        return _band(start, end, left, cell)

    body_z = ([round(near + depth / 2, 6), round(far - depth / 2, 6)]
              if body_complete else None)
    return {
        'schema': 'fixed-lane-summary.v1',
        'synthetic': result.get('synthetic'),
        'session_id': result.get('session_id'),
        'frame_number': result.get('frame_number'),
        'frame_monotonic_s': observed_at,
        'evaluation_monotonic_s': evaluated_at,
        'centered_verdict': centered,
        'centered_source_verdict': original,
        'frame_status': 'fresh' if fresh else 'expired_or_invalid_clock',
        'body_status': 'complete_provisional' if body_complete else 'pending',
        'required_width_m': required if body_complete else None,
        'checked_z_range_m': [near, far],
        'checked_z_semantics': '[near_m, far_m) 每一纵深格同一横向列；镜头至近端未检查',
        'body_center_z_range_m': body_z,
        'body_z_semantics': '人体全长位于检查窗内的几何中心区间；远端边界及窗外未检查',
        'widest_fully_observed_band': widest(observed_runs),
        'widest_unblocked_pending_band': widest(possible_runs),
        'nearest_fully_observed_body_center': (
            _nearest_center(observed_runs, left, cell, required) if fresh and body_complete else None),
        'nearest_unblocked_pending_body_center': (
            _nearest_center(possible_runs, left, cell, required) if fresh and body_complete else None),
        'fully_observed_band_meaning': '全高同帧网格几何候选；测距、姿态和边缘误差界未知',
        'unblocked_pending_meaning': '仅排除已受阻格；未知格仍须核查，不能签通过',
        'movement_permission': False,
    }

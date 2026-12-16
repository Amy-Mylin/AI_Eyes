"""连续局部空间引擎：单帧证据入图，全身固定朝向扫掠，失效即撤销动作。"""

import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from check import inspect, reject_nonfinite


def vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'{name} 需要有限三维向量')
    return result


def unit(value, name):
    result = vector(value, name)
    norm = np.linalg.norm(result)
    if norm < 1e-6:
        raise ValueError(f'{name} 方向长度为零')
    return result / norm


def rigid(value, name):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f'{name} 需要有限 4×4 矩阵')
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3)
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9)):
        raise ValueError(f'{name} 不是刚体变换')
    return matrix


def segment_hits_rect(a, b, xmin, xmax, zmin, zmax):
    """二维线段与闭矩形相交；用于精确覆盖平移身体的扫掠面积。"""
    # 端点恰好落在闭边界时，浮点减法可把交点参数算成 1+数个 ULP。
    # 容差受坐标 ULP 与矩形格尺度共同约束，远小于一格，不放宽可见范围。
    magnitude = max(1.0, *(abs(value) for value in
                            (a[0], a[1], b[0], b[1], xmin, xmax, zmin, zmax)))
    tolerance = min(32 * math.ulp(magnitude), min(xmax - xmin, zmax - zmin) * 1e-8)
    low, high = 0.0, 1.0
    for origin, delta, minimum, maximum in (
            (a[0], b[0] - a[0], xmin, xmax),
            (a[1], b[1] - a[1], zmin, zmax)):
        if delta == 0:
            if origin < minimum - tolerance or origin > maximum + tolerance:
                return False
            continue
        if abs(delta) <= tolerance:
            end = origin + delta
            if max(origin, end) < minimum - tolerance or min(origin, end) > maximum + tolerance:
                return False
            if min(origin, end) >= minimum - tolerance and max(origin, end) <= maximum + tolerance:
                continue
        t0, t1 = (minimum - tolerance - origin) / delta, (maximum + tolerance - origin) / delta
        low, high = max(low, min(t0, t1)), min(high, max(t0, t1))
        if low > high:
            return False
    return True


class SpatialEngine:
    """单会话、单参考 epoch 的有限局部图；调用者顺序提交原始帧。"""

    def __init__(self):
        self.cells = {}
        self.identity = None
        self.last_sequence = None
        self.last_time = None
        self.last_pose = None
        self.last_frame_id = None
        self.pending_person_conflict = None
        self.person_clearance_expiry = None
        self.person_session = None

    def reset(self):
        self.cells.clear()
        self.identity = self.last_sequence = self.last_time = self.last_pose = self.last_frame_id = None
        # 同一会话的行人冲突不因位姿丢失或地图清空而自动解除。

    @staticmethod
    def grid_shape(task):
        grid = task['map_scope']
        for key in ('x_min_m', 'x_max_m', 'z_min_m', 'z_max_m', 'cell_m'):
            if isinstance(grid.get(key), bool) or not isinstance(grid.get(key), (int, float)) or not math.isfinite(grid[key]):
                raise ValueError(f'map_scope.{key} 缺少有限数值')
        if not all(isinstance(grid.get(key), str) and grid[key].strip() for key in ('source', 'cell_source')):
            raise ValueError('map_scope 缺少来源')
        cell = grid['cell_m']
        if not (cell > 0 and grid['x_min_m'] < grid['x_max_m'] and grid['z_min_m'] < grid['z_max_m']):
            raise ValueError('map_scope 边界无效')
        cols = round((grid['x_max_m'] - grid['x_min_m']) / cell)
        rows = round((grid['z_max_m'] - grid['z_min_m']) / cell)
        if (not 1 <= rows <= 100 or not 1 <= cols <= 100
                or abs(grid['x_min_m'] + cols * cell - grid['x_max_m']) > 1e-6
                or abs(grid['z_min_m'] + rows * cell - grid['z_max_m']) > 1e-6):
            raise ValueError('map_scope 网格无效')
        return rows, cols

    @staticmethod
    def frame_axes(spec, pose, task):
        t_anchor_camera = rigid(pose['T_anchor_camera'], 'T_anchor_camera')
        t_ground_camera = rigid(spec['camera_to_world']['matrix'], 'camera_to_world')
        t_anchor_ground = t_anchor_camera @ np.linalg.inv(t_ground_camera)
        up = unit(t_anchor_ground[:3, 1], '地面向上')
        forward = unit(task['task_forward_anchor'], '任务前向')
        forward = forward - up * np.dot(up, forward)
        forward = unit(forward, '地面任务前向')
        lateral = unit(np.cross(up, forward), '镜头左侧方向')
        body_forward = unit(task['body_forward_anchor'], '身体前向')
        body_forward = body_forward - up * np.dot(up, body_forward)
        body_forward = unit(body_forward, '地面身体前向')
        angle = math.degrees(math.acos(float(np.clip(np.dot(forward, body_forward), -1, 1))))
        tolerance = task.get('body_heading_tolerance_deg')
        if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
                or not math.isfinite(tolerance) or not 0 <= tolerance < 90
                or not task.get('body_heading_tolerance_source')):
            raise ValueError('身体方向容差及来源缺失')
        if angle > min(tolerance, 0.1):
            raise ValueError('身体方向与任务前向不一致；固定矩形暂不覆盖转身')
        origin = vector(task['origin_anchor_m'], '任务原点')
        return t_anchor_ground, origin, lateral, forward, angle

    @staticmethod
    def task_point(point, origin, lateral, forward):
        offset = vector(point, '任务点') - origin
        return (float(np.dot(offset, lateral)), float(np.dot(offset, forward)))

    @staticmethod
    def cell_of(point, grid, rows, cols):
        col = math.floor((point[0] - grid['x_min_m']) / grid['cell_m'])
        row = math.floor((point[1] - grid['z_min_m']) / grid['cell_m'])
        return (row, col) if 0 <= row < rows and 0 <= col < cols else None

    @staticmethod
    def center(row, col, grid):
        cell = grid['cell_m']
        return (grid['x_min_m'] + (col + .5) * cell,
                grid['z_min_m'] + (row + .5) * cell)

    @staticmethod
    def sweep(a, b, states, grid, half_width, half_depth, visited=None):
        """穿过未知或图外也失败；矩形身体始终沿任务轴固定朝向。"""
        rows, cols = states.shape
        xmin, xmax = min(a[0], b[0]) - half_width, max(a[0], b[0]) + half_width
        zmin, zmax = min(a[1], b[1]) - half_depth, max(a[1], b[1]) + half_depth
        if (xmin < grid['x_min_m'] or xmax > grid['x_max_m']
                or zmin < grid['z_min_m'] or zmax > grid['z_max_m']):
            return '未知', '身体扫掠触及观察图外'
        cell = grid['cell_m']
        # 闭边界：身体边缘正好压在格线时，两侧格都纳入来源和期限。
        eps = 1e-9
        first_col = max(0, math.floor((xmin - grid['x_min_m']) / cell - eps))
        last_col = min(cols - 1, math.floor((xmax - grid['x_min_m']) / cell + eps))
        first_row = max(0, math.floor((zmin - grid['z_min_m']) / cell - eps))
        last_row = min(rows - 1, math.floor((zmax - grid['z_min_m']) / cell + eps))
        seen_unknown = False
        for row in range(first_row, last_row + 1):
            rz0 = grid['z_min_m'] + row * cell
            for col in range(first_col, last_col + 1):
                rx0 = grid['x_min_m'] + col * cell
                if not segment_hits_rect(a, b, rx0 - half_width, rx0 + cell + half_width,
                                         rz0 - half_depth, rz0 + cell + half_depth):
                    continue
                if visited is not None:
                    visited.add((row, col))
                if states[row, col] == '受阻':
                    return '受阻', f'身体扫掠遇障碍网格 row={row} col={col}'
                if states[row, col] != '已观测':
                    seen_unknown = True
        return ('未知', '身体扫掠经过未知网格') if seen_unknown else ('已观测', '完整扫掠有依据')

    def search(self, states, grid, start, goal, half_width, half_depth, side):
        rows, cols = states.shape
        start_cell = self.cell_of(start, grid, rows, cols)
        goal_cell = self.cell_of(goal, grid, rows, cols)
        if start_cell is None or goal_cell is None:
            return None
        start_center = self.center(*start_cell, grid)
        goal_center = self.center(*goal_cell, grid)
        if (self.sweep(start, start_center, states, grid, half_width, half_depth)[0] != '已观测'
                or self.sweep(goal_center, goal, states, grid, half_width, half_depth)[0] != '已观测'):
            return None
        queue = deque([start_cell])
        previous = {start_cell: None}
        while queue:
            current = queue.popleft()
            if current == goal_cell:
                path = []
                while current is not None:
                    path.append(self.center(*current, grid))
                    current = previous[current]
                path = [start] + path[::-1] + [goal]
                extreme = max(point[0] - start[0] for point in path) if side == 'left' else min(point[0] - start[0] for point in path)
                if (side == 'left' and extreme < grid['cell_m'] or
                        side == 'right' and extreme > -grid['cell_m']):
                    return None
                return [[round(v, 3) for v in point] for point in path]
            for dr, dc in ((1, 0), (0, 1), (0, -1), (-1, 0)):
                neighbor = (current[0] + dr, current[1] + dc)
                if (neighbor in previous or not 0 <= neighbor[0] < rows or not 0 <= neighbor[1] < cols):
                    continue
                point = self.center(*neighbor, grid)
                if ((side == 'left' and point[0] < start[0] - grid['cell_m'] / 2)
                        or (side == 'right' and point[0] > start[0] + grid['cell_m'] / 2)):
                    continue
                if self.sweep(self.center(*current, grid), point, states, grid,
                              half_width, half_depth)[0] == '已观测':
                    previous[neighbor] = current
                    queue.append(neighbor)
        return None

    def decide_grid(self, states, grid, start, goal, half_width, half_depth):
        """对有来源的局部图计算候选；调用者负责证明每格来源和时效。"""
        straight, straight_reason = self.sweep(start, goal, states, grid, half_width, half_depth)
        if straight == '已观测':
            return ('STRAIGHT', '通过候选', [[round(v, 3) for v in start],
                                          [round(v, 3) for v in goal]],
                    '固定朝向全身直行扫掠连续已观测', straight, straight_reason)
        left_path = self.search(states, grid, start, goal, half_width, half_depth, 'left')
        if left_path is not None:
            return ('DETOUR_LEFT', '绕行候选', left_path,
                    '左侧及两端连接段的固定朝向全身扫掠连续已观测', straight, straight_reason)
        right_path = self.search(states, grid, start, goal, half_width, half_depth, 'right')
        if right_path is not None:
            return ('DETOUR_RIGHT', '绕行候选', right_path,
                    '右侧及两端连接段的固定朝向全身扫掠连续已观测', straight, straight_reason)
        return ('OBSERVE', '未知', None,
                f'直行{straight_reason}；左右连接未形成完整已观测路径', straight, straight_reason)

    def unknown(self, spec, reason, *, reset=False):
        if reset:
            self.reset()
        return {'schema': 'spatial-check-result.v2', 'engine_schema': 'spatial-local-engine.v1',
                'verdict': '未知', 'action_candidate': 'OBSERVE', 'reason': reason,
                'movement_permission': False, 'candidate_path_xz_m': None,
                'development_decision': {
                    'schema': 'spatial-development-decision.v1', 'synthetic': False,
                    'action': 'observe', 'candidate_path_xz_m': None,
                    'actionable_in_replay': False, 'reason': reason,
                    'spatial_source_frame_id': spec.get('source_frame_id'),
                    'session_id': spec.get('session_id'), 'reference_epoch': None,
                    'valid_until_monotonic_s': None},
                'map_grid': None, 'map_status': 'invalidated' if reset else 'unavailable',
                'session_id': spec.get('session_id'), 'source_frame_id': spec.get('source_frame_id'),
                'frame_monotonic_s': spec.get('frame_monotonic_s'),
                'evaluation_mode': spec.get('evaluation_mode'), 'evidence': 'insufficient'}

    def update(self, spec, base, pose, task, person_conflict=None):
        """每次只反投影一帧。失败返回未知并撤销动作，不借旧帧续期。"""
        try:
            reject_nonfinite({'spec': spec, 'pose': pose, 'task': task, 'person': person_conflict})
            if not isinstance(pose, dict) or pose.get('tracking') != 'tracking' or pose.get('T_anchor_camera') is None:
                return self.unknown(spec, '位姿丢失或尚未跟踪', reset=True)
            missing = []
            if not isinstance(spec.get('camera_to_world'), dict):
                missing.append('已核地面安装变换')
            body_input = spec.get('body')
            if not isinstance(body_input, dict) or any(body_input.get(k) is None for k in
                                                      ('width_m', 'height_m', 'depth_m', 'clearance_m')):
                missing.append('人体占用及余量')
            if not isinstance(task, dict) or any(task.get(k) is None for k in
                                                 ('task_forward_anchor', 'body_forward_anchor',
                                                  'start_anchor_m', 'goal_anchor_m')):
                missing.append('身体及任务方向/起终点')
            if missing:
                return self.unknown(spec, '缺少' + '、'.join(missing), reset=True)
            if self.person_session is not None and spec.get('session_id') != self.person_session:
                self.pending_person_conflict = self.person_clearance_expiry = None
            self.person_session = spec.get('session_id')
            if not isinstance(spec.get('source_frame_id'), str) or spec.get('source_frame_id') != pose.get('frame_id'):
                return self.unknown(spec, '位姿与深度来源帧不一致', reset=True)
            if pose.get('session_id') != spec.get('session_id') or pose.get('reference_epoch') is None:
                return self.unknown(spec, '位姿会话或局部参考 epoch 缺失', reset=True)
            if (not isinstance(spec.get('sdk_timestamp_ms'), (int, float))
                    or pose.get('valid_until_ms') is None
                    or spec['sdk_timestamp_ms'] > pose['valid_until_ms']
                    or pose.get('clock') != spec.get('sdk_timestamp_domain')):
                return self.unknown(spec, '位姿时间域或有效期不匹配', reset=True)
            skew_limit = task.get('max_pose_frame_skew_ms')
            pose_stamp = pose.get('rgb_timestamp_ms')
            if (not isinstance(skew_limit, (int, float)) or not math.isfinite(skew_limit) or skew_limit < 0
                    or not task.get('pose_frame_skew_source') or not isinstance(pose_stamp, (int, float))
                    or abs(pose_stamp - spec['sdk_timestamp_ms']) > skew_limit):
                return self.unknown(spec, '位姿与深度采集时刻不匹配', reset=True)
            if not 0 <= spec['evaluation_monotonic_s'] - spec['frame_monotonic_s'] <= spec['max_age_s']:
                return self.unknown(spec, '深度帧过期或来自未来；旧动作已撤销', reset=True)
            sequence = spec.get('frame_number')
            if isinstance(sequence, bool) or not isinstance(sequence, int):
                return self.unknown(spec, '缺少深度帧序号', reset=True)
            if not isinstance(spec.get('calibration_version'), str) or not spec['calibration_version']:
                return self.unknown(spec, '缺少地面/相机标定版本', reset=True)
            if not isinstance(spec.get('body_profile_version'), str) or not spec['body_profile_version']:
                return self.unknown(spec, '缺少人体档案版本', reset=True)
            identity = (spec.get('boot_id'), spec.get('session_id'), pose['reference_epoch'],
                        spec['calibration_version'], spec['body_profile_version'],
                        json.dumps(spec.get('camera_to_world', {}).get('ground_validity'),
                                   sort_keys=True, ensure_ascii=False),
                        tuple(sorted(task.get('map_scope', {}).items())),
                        json.dumps(spec.get('body'), sort_keys=True, ensure_ascii=False),
                        task.get('task_id'), tuple(task.get('task_forward_anchor', ())),
                        tuple(task.get('body_forward_anchor', ())),
                        tuple(task.get('origin_anchor_m', ())))
            if self.identity is not None and identity != self.identity:
                return self.unknown(spec, '会话、参考 epoch 或任务方向改变；旧地图已撤销', reset=True)
            if self.last_sequence is not None and (sequence <= self.last_sequence or
                                                     spec['frame_monotonic_s'] <= self.last_time or
                                                     spec['source_frame_id'] == self.last_frame_id):
                return self.unknown(spec, '旧帧或时间逆序；不续期旧地图')
            t_pose = rigid(pose['T_anchor_camera'], 'T_anchor_camera')
            max_step = task.get('max_pose_step_m')
            max_turn = task.get('max_pose_turn_deg')
            if (not isinstance(max_step, (int, float)) or not math.isfinite(max_step) or max_step <= 0
                    or not isinstance(max_turn, (int, float)) or not math.isfinite(max_turn) or max_turn <= 0
                    or not task.get('pose_jump_source')):
                raise ValueError('位姿跳变界及来源缺失')
            if self.last_pose is not None:
                translation = np.linalg.norm(t_pose[:3, 3] - self.last_pose[:3, 3])
                delta = self.last_pose[:3, :3].T @ t_pose[:3, :3]
                turn = math.degrees(math.acos(float(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
                if translation > max_step or turn > max_turn:
                    return self.unknown(spec, '位姿重定位跳变；旧地图已撤销', reset=True)
            rows, cols = self.grid_shape(task)
            grid = task['map_scope']
            if abs(grid['cell_m'] - spec['scope']['cell_m']) > 1e-6:
                raise ValueError('局部图与单帧网格分辨率须一致')
            t_ground, origin, lateral, forward, heading_error = self.frame_axes(spec, pose, task)
            start = self.task_point(task['start_anchor_m'], origin, lateral, forward)
            goal = self.task_point(task['goal_anchor_m'], origin, lateral, forward)
            if goal[1] <= start[1] or abs(goal[0] - start[0]) > grid['cell_m'] / 2:
                raise ValueError('首版须给同一任务直行轴上的有限前方目标')
            body = spec.get('body', {})
            if any(body.get(key) is None for key in ('width_m', 'height_m', 'depth_m', 'clearance_m')):
                return self.unknown(spec, '身体尺寸或行动余量缺项', reset=True)
            if not all(body.get(key) and '待' not in body[key] for key in
                       ('width_source', 'height_source', 'depth_source', 'clearance_source')):
                return self.unknown(spec, '身体尺寸来源未确认', reset=True)
            if (not task.get('task_source') or not task.get('body_direction_source')
                    or not task.get('start_source') or not task.get('goal_source')):
                raise ValueError('任务、身体方向或起终点缺少来源')
            frame = inspect(spec, base)
            if not any(state == '已观测' for line in frame['grid'] for state in line):
                return self.unknown(spec, '本帧无可信全身地面与高度支持；旧动作已撤销', reset=True)
            now = spec['evaluation_monotonic_s']
            ttl = task.get('map_ttl_s')
            if (not isinstance(ttl, (int, float)) or not math.isfinite(ttl)
                    or not 0 < ttl <= spec['max_age_s'] or not task.get('map_ttl_source')):
                raise ValueError('局部图有效期及来源缺失')
            pose_remaining_s = (pose['valid_until_ms'] - spec['sdk_timestamp_ms']) / 1000
            if pose_remaining_s <= 0:
                return self.unknown(spec, '当前位姿已经过期', reset=True)
            evidence_expiry = min(spec['frame_monotonic_s'] + ttl,
                                  spec['frame_monotonic_s'] + spec['max_age_s'],
                                  spec['frame_monotonic_s'] + pose_remaining_s)
            if now >= evidence_expiry:
                return self.unknown(spec, '本帧空间/位姿依据到期', reset=True)
            self.cells = {key: item for key, item in self.cells.items() if now < item['expires_at_s']}
            same_view = (self.last_pose is None or
                         np.linalg.norm(t_pose[:3, 3] - self.last_pose[:3, 3]) <= grid['cell_m'] / 2)
            local_grid = np.asarray(frame['grid'])
            projected = {}
            for row in range(local_grid.shape[0]):
                for col in range(local_grid.shape[1]):
                    x0 = spec['scope']['left_m'] + col * grid['cell_m']
                    z0 = spec['scope']['near_m'] + row * grid['cell_m']
                    corners = [self.task_point((t_ground @ np.array([x0 + dx, 0, z0 + dz, 1]))[:3],
                                               origin, lateral, forward)
                               for dx, dz in ((0, 0), (grid['cell_m'], 0),
                                              (0, grid['cell_m']), (grid['cell_m'], grid['cell_m']))]
                    eps = 1e-8
                    c0 = math.floor((min(p[0] for p in corners) + eps - grid['x_min_m']) / grid['cell_m'])
                    c1 = math.floor((max(p[0] for p in corners) - eps - grid['x_min_m']) / grid['cell_m'])
                    r0 = math.floor((min(p[1] for p in corners) + eps - grid['z_min_m']) / grid['cell_m'])
                    r1 = math.floor((max(p[1] for p in corners) - eps - grid['z_min_m']) / grid['cell_m'])
                    state = str(local_grid[row, col])
                    if state == '已观测' and (r0 != r1 or c0 != c1):
                        # 旋转/错格时单个源格不足以证明目标整格空闲。
                        continue
                    priority = {'已观测': 0, '未知': 1, '受阻': 2}[state]
                    for target_row in range(max(0, r0), min(rows - 1, r1) + 1):
                        for target_col in range(max(0, c0), min(cols - 1, c1) + 1):
                            key = target_row, target_col
                            previous = projected.get(key)
                            if previous is None or priority > previous[0]:
                                projected[key] = (priority, state)
            for target, (_, state) in projected.items():
                    current = self.cells.get(target)
                    if state == '未知' and current is not None and current['state'] == '已观测' and not same_view:
                        continue
                    if current is None or current['time_s'] < spec['frame_monotonic_s'] or state == '受阻':
                        self.cells[target] = {'state': state, 'time_s': spec['frame_monotonic_s'],
                                              'expires_at_s': evidence_expiry,
                                              'frame_id': spec['source_frame_id']}
                    elif (current['time_s'] == spec['frame_monotonic_s'] and state == '未知'
                          and current['state'] != '受阻'):
                        self.cells[target] = {'state': '未知', 'time_s': spec['frame_monotonic_s'],
                                              'expires_at_s': evidence_expiry,
                                              'frame_id': spec['source_frame_id']}
            self.identity, self.last_sequence, self.last_time, self.last_pose, self.last_frame_id = (
                identity, sequence, spec['frame_monotonic_s'], t_pose, spec['source_frame_id'])
            states = np.full((rows, cols), '未知', dtype='<U3')
            for (row, col), item in self.cells.items():
                states[row, col] = item['state']
            half_width = body['width_m'] / 2 + body['clearance_m']
            half_depth = body['depth_m'] / 2 + body['clearance_m']
            action, verdict, path, reason, straight, straight_reason = self.decide_grid(
                states, grid, start, goal, half_width, half_depth)
            path_cells = set()
            if path is not None:
                for a, b in zip(path, path[1:]):
                    status, detail = self.sweep(a, b, states, grid, half_width, half_depth, path_cells)
                    if status != '已观测':
                        action, verdict, path, reason = 'OBSERVE', '未知', None, f'返回路径再核失败：{detail}'
                        path_cells.clear()
                        break
            if path is not None and not any(self.cells[key]['frame_id'] == spec['source_frame_id'] for key in path_cells):
                action, verdict, path, reason = 'OBSERVE', '未知', None, '本帧没有支持候选路径的当前空间格'
                path_cells.clear()
            path_expiry = min([evidence_expiry] + [self.cells[key]['expires_at_s'] for key in path_cells]) if path_cells else None
            if person_conflict is not None:
                same_source = (person_conflict.get('source_frame_id') == spec['source_frame_id']
                               and person_conflict.get('reference_epoch') == pose['reference_epoch']
                               and person_conflict.get('coordinate_frame') == 'anchor'
                               and person_conflict.get('session_id') == spec['session_id'])
                valid = (same_source and person_conflict.get('evidence_type') == 'observed_person_motion'
                         and person_conflict.get('valid_until_monotonic_s', -math.inf) > now)
                if valid and person_conflict.get('conflict') is True:
                    self.pending_person_conflict = spec['source_frame_id']
                    self.person_clearance_expiry = None
                    action, verdict, path, reason = 'WAIT', '暂停', None, '同帧同坐标的行人运动冲突证据'
                elif (valid and person_conflict.get('conflict') is False
                      and self.pending_person_conflict is not None
                      and spec['source_frame_id'] != self.pending_person_conflict):
                    self.pending_person_conflict = None
                    self.person_clearance_expiry = person_conflict['valid_until_monotonic_s']
                elif not valid:
                    action, verdict, path, reason = 'OBSERVE', '未知', None, '行人输入缺同帧同坐标有效依据'
            if self.pending_person_conflict is not None and action != 'WAIT':
                action, verdict, path, reason = 'OBSERVE', '未知', None, '行人冲突未获同域新帧明确解除'
            if self.person_clearance_expiry is not None:
                if now >= self.person_clearance_expiry:
                    action, verdict, path, reason = 'OBSERVE', '未知', None, '行人冲突解除依据已过期'
                elif path_expiry is not None:
                    path_expiry = min(path_expiry, self.person_clearance_expiry)
            if path is None:
                path_expiry = None
            action_names = {'STRAIGHT': 'advance', 'DETOUR_LEFT': 'detour_left',
                            'DETOUR_RIGHT': 'detour_right', 'WAIT': 'wait', 'OBSERVE': 'observe'}
            actionable = bool(frame['synthetic'] and spec.get('development_fixture') is True
                              and spec.get('evaluation_mode') == 'offline_replay'
                              and spec.get('age_origin') == 'offline_injected'
                              and action in ('STRAIGHT', 'DETOUR_LEFT', 'DETOUR_RIGHT')
                              and path is not None and path_expiry is not None and now < path_expiry)
            development_decision = {
                'schema': 'spatial-development-decision.v1', 'synthetic': bool(frame['synthetic']),
                'action': action_names[action], 'candidate_path_xz_m': path,
                'actionable_in_replay': actionable,
                'reason': reason, 'spatial_source_frame_id': spec['source_frame_id'],
                'session_id': spec['session_id'], 'reference_epoch': pose['reference_epoch'],
                'valid_until_monotonic_s': path_expiry if actionable else None,
                'age_origin': spec['age_origin'], 'coordinate_frame': 'task_ground_x_left_z_forward',
                'task_source': task['task_source'], 'body_source': body['source'],
                'ground_source': spec['camera_to_world']['source'],
                'pose_source_frame_id': pose['frame_id'],
            }
            return {**frame, 'engine_schema': 'spatial-local-engine.v1',
                    'action_candidate': action, 'verdict': verdict, 'reason': reason,
                    'candidate_path_xz_m': path, 'straight_status': straight,
                    'straight_reason': straight_reason,
                    'map_grid': states.tolist(), 'map_scope': grid,
                    'map_reference_epoch': pose['reference_epoch'], 'map_status': 'current',
                    'path_evidence_valid_until_monotonic_s': path_expiry,
                    'path_evidence_cells': [{'row': row, 'col': col,
                                             'source_frame_id': self.cells[(row, col)]['frame_id'],
                                             'expires_at_s': self.cells[(row, col)]['expires_at_s']}
                                            for row, col in sorted(path_cells)] if path is not None else [],
                    'task_heading_error_deg': round(heading_error, 3),
                    'pose_source_frame_id': pose['frame_id'],
                    'development_decision': development_decision,
                    'movement_permission': False}
        except (ValueError, KeyError, TypeError, IndexError) as error:
            return self.unknown(spec, f'输入或几何依据无效：{error}', reset=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path, help='每行含 spatial_input、pose、task 及可选 person_conflict')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    engine = SpatialEngine()
    with args.events.open(encoding='utf-8') as source, args.out.open('w', encoding='utf-8') as target:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            event = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'非法数字 {value}')))
            spec = event['spatial_input']
            result = engine.update(spec, args.events.parent, event.get('pose'), event.get('task'), event.get('person_conflict'))
            result['event_line'] = line_number
            target.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
            print(line_number, result['action_candidate'], result['reason'])


if __name__ == '__main__':
    main()

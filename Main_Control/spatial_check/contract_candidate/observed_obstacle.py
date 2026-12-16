"""从当前深度检查受阻格提取有限障碍段；不凭空补齐遮挡后的范围。"""

import math

import cv2
import numpy as np


def _iou(a, b):
    x0, x1 = max(a[0], b[0]), min(a[1], b[1])
    z0, z1 = max(a[2], b[2]), min(a[3], b[3])
    overlap = max(0., x1 - x0) * max(0., z1 - z0)
    area_a = (a[1] - a[0]) * (a[3] - a[2])
    area_b = (b[1] - b[0]) * (b[3] - b[2])
    return overlap / (area_a + area_b - overlap) if area_a + area_b > overlap else 0.


class ObservedObstacle:
    def __init__(self, *, min_cells=3, stable_iou=.25, one_gap_s=.8):
        self.min_cells, self.stable_iou = min_cells, stable_iou
        self.one_gap_s = one_gap_s
        self.reference_epoch = None
        self.previous = None
        self.serial = 0

    def reset(self):
        self.reference_epoch = None
        self.previous = None

    @staticmethod
    def _point_signature(raw_depth, intrinsics, scale_m, depth_to_task, bounds):
        """从同张原Z16取物体局部三维占用；不从格框位置猜对象身份。"""
        if raw_depth is None or depth_to_task is None or not isinstance(intrinsics, dict):
            return set(), (0., 0.)
        raw = np.asarray(raw_depth)
        transform = np.asarray(depth_to_task, dtype=float)
        if (raw.ndim != 2 or raw.dtype != np.uint16 or transform.shape != (4, 4) or
                not np.isfinite(transform).all() or not 0 < scale_m < .02):
            raise ValueError('同源原Z16或物体任务变换无效')
        yy, xx = np.nonzero(raw)
        z = raw[yy, xx].astype(float) * scale_m
        good = (z >= .3) & (z <= 8.)
        xx, yy, z = xx[good], yy[good], z[good]
        if not len(z):
            return set(), (0., 0.)
        xyz = np.column_stack(((xx-intrinsics['cx'])*z/intrinsics['fx'],
                               (yy-intrinsics['cy'])*z/intrinsics['fy'], z))
        task = xyz @ transform[:3, :3].T + transform[:3, 3]
        selected = task[(task[:, 0] >= bounds[0] - .01) &
                        (task[:, 0] <= bounds[1] + .01) &
                        (task[:, 2] >= bounds[2] - .01) &
                        (task[:, 2] <= bounds[3] + .01) &
                        (task[:, 1] >= .05) & (task[:, 1] <= 1.9)]
        if len(selected) < 50:
            return set(), (0., 0.)
        extent = float(np.ptp(selected[:, 0])), float(np.ptp(selected[:, 1]))
        voxels = np.floor(selected / .01).astype(np.int64)
        if np.any((voxels < -8191) | (voxels > 8190)):
            raise ValueError('原物体占用超出有界体素编码范围')
        keys = ((voxels[:, 0] + 8192) << 28) | (
            (voxels[:, 1] + 8192) << 14) | (voxels[:, 2] + 8192)
        return set(map(int, np.unique(keys))), extent

    @staticmethod
    def _same_raw_points(old, current, extent):
        if len(current) < 50 or len(old) < 50 or min(extent) < .2:
            return False
        shared = 0
        offsets = [(dx << 28) + (dy << 14) + dz for dx in (-1, 0, 1)
                   for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
        for key in current:
            if any(key + offset in old for offset in offsets):
                shared += 1
        return shared / len(current) >= .75

    def update(self, checked, spec, *, reference_epoch, to_task=None,
               effective_radius_m=None, current_center_xz_m=None,
               remaining_path_xz_m=None, controlled_single_chair=False,
               raw_depth=None, depth_to_task=None,
               controlled_scene_bounds=None):
        grid = np.asarray(checked.get('grid'))
        scope = checked.get('scope') or spec.get('scope') or {}
        if grid.ndim != 2 or not all(k in scope for k in
                ('left_m','near_m','cell_m')):
            self.previous = None
            return None
        if self.reference_epoch != reference_epoch:
            self.previous = None
            self.reference_epoch = reference_epoch
        if self.previous is not None and (
                self.previous['session_id'] != spec.get('session_id') or
                self.previous['source_epoch'] != spec.get('source_epoch') or
                self.previous['boot_id'] != spec.get('boot_id') or
                not isinstance(spec.get('frame_monotonic_s'), (int, float)) or
                spec['frame_monotonic_s'] <= self.previous['observed_s'] or
                spec['frame_monotonic_s'] - self.previous['observed_s'] > self.one_gap_s):
            self.previous = None
        mask = (grid == '受阻').astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        candidates = []
        cell = scope['cell_m']
        for index in range(1, count):
            col, row, width, height, area = [int(x) for x in stats[index]]
            if area < self.min_cells:
                continue
            camera_bounds = [scope['left_m'] + col * cell,
                scope['left_m'] + (col + width) * cell,
                scope['near_m'] + row * cell,
                scope['near_m'] + (row + height) * cell]
            if to_task is not None:
                corners = np.array([[camera_bounds[x], camera_bounds[z]]
                    for x in (0,1) for z in (2,3)], dtype=float)
                points = np.asarray([to_task(point) for point in corners])
                bounds = [float(points[:,0].min()), float(points[:,0].max()),
                          float(points[:,1].min()), float(points[:,1].max())]
            else:
                bounds = camera_bounds
            if controlled_scene_bounds is not None and (
                    bounds[1] <= controlled_scene_bounds[0] or
                    bounds[0] >= controlled_scene_bounds[1] or
                    bounds[3] <= controlled_scene_bounds[2] or
                    bounds[2] >= controlled_scene_bounds[3]):
                # 区外原强占用仍由空间层处理，但不能抢受控单椅对象ID。
                continue
            before = row - 1
            after = row + height
            extent_complete = (before >= 0 and after < grid.shape[0]
                and col > 0 and col + width < grid.shape[1]
                and np.all(grid[before, col-1:col+width+1] == '已观测')
                and np.all(grid[after, col-1:col+width+1] == '已观测')
                and np.all(grid[row:after, col-1] == '已观测')
                and np.all(grid[row:after, col+width] == '已观测'))
            intersects_forward = False
            if effective_radius_m is not None and current_center_xz_m is not None:
                center_x, center_z = current_center_xz_m
                intersects_forward = (bounds[0] <= center_x + effective_radius_m
                    and bounds[1] >= center_x - effective_radius_m
                    and bounds[3] >= center_z and bounds[2] <= center_z + 3.)
            if remaining_path_xz_m and effective_radius_m is not None:
                intersects_forward = any(
                    bounds[0] - effective_radius_m <= point[0] <= bounds[1] + effective_radius_m
                    and bounds[2] - effective_radius_m <= point[1] <= bounds[3] + effective_radius_m
                    for point in remaining_path_xz_m)
            candidates.append((not intersects_forward, bounds[2], -area,
                               bounds, extent_complete, area))
        if not candidates:
            # 一张原深度整帧失证不续空间许可；仅保同源对象ID待下一真实组件匹配。
            if self.previous is not None:
                self.previous['missing_frames'] += 1
                if self.previous['missing_frames'] > 1:
                    self.previous = None
            return None
        _, _, _, bounds, complete, area = min(candidates)
        old = self.previous
        same = old and _iou(old['bounds'], bounds) >= self.stable_iou
        # 移动Q的近界扫过同一椅尾时，窄薄片IoU会降低；只在受控单椅、
        # 本帧仍与上一片实际相交且未超出原已见物理簇时保留身份。
        if old and not same and controlled_single_chair:
            prior = old.get('source_envelope', old['bounds'])
            overlap_x = max(0., min(old['bounds'][1], bounds[1]) -
                            max(old['bounds'][0], bounds[0]))
            overlap_z = max(0., min(old['bounds'][3], bounds[3]) -
                            max(old['bounds'][2], bounds[2]))
            minimum_width = min(old['bounds'][1]-old['bounds'][0], bounds[1]-bounds[0])
            plausible = (minimum_width > 0 and overlap_x >= .8 * minimum_width and
                    overlap_z > 1e-6 and area <= old.get('max_component_area', area) and
                    bounds[0] >= prior[0] - cell and bounds[1] <= prior[1] + cell and
                    bounds[2] >= prior[2] - cell and bounds[3] <= prior[3] + cell)
            if plausible:
                old_signature, _ = self._point_signature(
                    old.get('raw_depth'), old.get('intrinsics'),
                    old.get('depth_scale_m'), old.get('depth_to_task'),
                    old['bounds'])
                signature, extent = self._point_signature(raw_depth,
                    spec.get('intrinsics'), spec.get('depth', {}).get('scale_m'),
                    depth_to_task, bounds)
                same = self._same_raw_points(old_signature, signature, extent)
        if same:
            obstacle_id = old['id']
            envelope = [min(old.get('source_envelope', old['bounds'])[0], bounds[0]),
                max(old.get('source_envelope', old['bounds'])[1], bounds[1]),
                min(old.get('source_envelope', old['bounds'])[2], bounds[2]),
                max(old.get('source_envelope', old['bounds'])[3], bounds[3])]
            max_area = max(old.get('max_component_area', area), area)
        else:
            self.serial += 1
            obstacle_id = f"{spec['session_id']}:ref{reference_epoch}:obstacle{self.serial}"
            envelope, max_area = list(bounds), area
        self.previous = {'id': obstacle_id, 'bounds': bounds,
            'source_envelope': envelope, 'max_component_area': max_area,
            'raw_depth': raw_depth, 'depth_to_task': depth_to_task,
            'intrinsics': spec.get('intrinsics'),
            'depth_scale_m': spec.get('depth', {}).get('scale_m'),
            'observed_s': spec['frame_monotonic_s'],
            'session_id': spec['session_id'],
            'source_epoch': spec['source_epoch'],
            'boot_id': spec.get('boot_id'),
            'missing_frames': 0}
        return {'id': obstacle_id, 'session_id': spec['session_id'],
                'source_epoch': spec['source_epoch'],
                'source_frame_id': spec['source_frame_id'],
                'source_kind': ('depth_observed_complete_extent' if complete
                                else 'observed_depth_partial_extent'),
                'valid_until_s': spec['frame_monotonic_s'] + spec['max_age_s'],
                'x_min_m': bounds[0], 'x_max_m': bounds[1],
                'z_near_m': bounds[2], 'z_far_m': bounds[3],
                'extent_complete': bool(complete),
                'observed_blocked_cells': area,
                'task_frame_verified': to_task is not None,
                'intersects_forward_sweep': bool(intersects_forward)}

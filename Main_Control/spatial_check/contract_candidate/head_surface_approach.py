"""同锚真实近表面闭合候选；只给短停，不推断身体中心或可走路线。"""

from collections import deque
import math

import cv2
import numpy as np


class HeadSurfaceApproach:
    """用原Z16与逐帧位姿，排除纯转头和静止侧物触发。"""

    def __init__(self):
        self.samples = deque(maxlen=16)
        self.identity = None
        self.active = False
        self.active_surface = None

    def reset(self):
        self.samples.clear()
        self.identity = None
        self.active = False
        self.active_surface = None

    @staticmethod
    def _surface_points(raw, mask, intrinsics, scale):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8)
        candidates = [index for index in range(1, count) if
                      stats[index, cv2.CC_STAT_AREA] >= 572 and
                      stats[index, cv2.CC_STAT_WIDTH] >= 12 and
                      stats[index, cv2.CC_STAT_HEIGHT] >= 12]
        if not candidates:
            return None
        index = max(candidates, key=lambda value: stats[value, cv2.CC_STAT_AREA])
        y, x = np.nonzero(labels == index)
        if len(x) > 2000:
            selected = np.linspace(0, len(x) - 1, 2000, dtype=int)
            x, y = x[selected], y[selected]
        x, y = x + 280, y + 110
        z = raw[y, x].astype(float) * scale
        valid = (z >= .30) & (z <= 1.20)
        if np.count_nonzero(valid) < 572:
            return None
        x, y, z = x[valid], y[valid], z[valid]
        points = np.column_stack(((x - intrinsics['cx']) * z / intrinsics['fx'],
                                  (y - intrinsics['cy']) * z / intrinsics['fy'], z))
        return points

    @staticmethod
    def _compare(points, current, previous, intrinsics, scale):
        current_pose, old_pose = current['T_anchor_depth'], previous['T_anchor_depth']
        anchored = points @ current_pose[:3, :3].T + current_pose[:3, 3]
        old_xyz = (anchored - old_pose[:3, 3]) @ old_pose[:3, :3]
        old_z = old_xyz[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = np.rint(old_xyz[:, 0] * intrinsics['fx'] / old_z + intrinsics['cx'])
            v = np.rint(old_xyz[:, 1] * intrinsics['fy'] / old_z + intrinsics['cy'])
        inside = ((old_z > .30) & np.isfinite(u) & np.isfinite(v) &
                  (u >= 0) & (u < previous['raw'].shape[1]) &
                  (v >= 0) & (v < previous['raw'].shape[0]))
        old_depth = np.zeros(len(points), dtype=float)
        old_depth[inside] = previous['raw'][v[inside].astype(int),
                                             u[inside].astype(int)] * scale
        associated = inside & (old_depth >= .30) & (old_depth < 8.) & (
            np.abs(old_depth - old_z) <= .06)
        closure = np.linalg.norm(old_xyz, axis=1) - np.linalg.norm(points, axis=1)
        return {'closure_m': float(np.median(closure[associated])) if np.any(associated) else None,
                'surface_agreement': float(np.mean(associated)),
                'matched_points': int(np.count_nonzero(associated)),
                'span_ms': (current['observed_ns'] - previous['observed_ns']) / 1e6}

    def observe(self, raw, front, pose, calibration, *, observed_ns, source_epoch):
        result = {'status': 'unknown', 'imminent': False,
                  'source_ref': front.get('sourceRef'),
                  'observed_ns': observed_ns,
                  'deadline_ns': observed_ns + 500_000_000,
                  'meaning': '仅同锚镜头向当前可见近表面闭合，不代表人体通行许可'}
        identity = (front.get('session'), source_epoch, pose.get('reference_epoch'))
        if self.identity != identity:
            self.reset()
            self.identity = identity
        if (front.get('sourceEpoch') != source_epoch or
                front.get('observedNs') != observed_ns or
                pose.get('tracking') != 'tracking' or
                pose.get('source_epoch') != source_epoch or
                pose.get('frame_id') != front.get('sourceRef') or
                not isinstance(raw, np.ndarray) or raw.dtype != np.uint16 or
                raw.shape != (480, 640)):
            self.active = False
            result['status'] = 'not_current_blocked_surface_or_pose'
            return result
        try:
            rgb = np.asarray(pose['T_anchor_camera'], dtype=float)
            rgb_depth = np.asarray(calibration['depth_to_color_matrix'], dtype=float)
            intrinsic = calibration['depth']
            scale = calibration['depth_scale_m']
            if (rgb.shape != (4, 4) or rgb_depth.shape != (4, 4) or
                    not np.isfinite(rgb).all() or not np.isfinite(rgb_depth).all() or
                    not all(math.isfinite(intrinsic[k]) and intrinsic[k] > 0
                            for k in ('fx', 'fy')) or
                    not math.isfinite(scale) or scale <= 0):
                raise ValueError('原位姿、SDK外参或内参无效')
            current = {'observed_ns': observed_ns, 'raw': raw.copy(),
                       'T_anchor_depth': rgb @ rgb_depth}
            if self.samples and observed_ns <= self.samples[-1]['observed_ns']:
                raise ValueError('原观测倒序')
            self.samples.append(current)
            if front.get('status') != 'blocked':
                self.active = False
                self.active_surface = None
                result['status'] = 'no_current_near_surface'
                return result
            history = front.get('_overlap_mask')
            if history is None:
                raise ValueError('三帧近表面原mask缺失')
            points = self._surface_points(raw, history, intrinsic, scale)
            if points is None:
                raise ValueError('原近表面成片支持不足')
            if self.active:
                previous = self.active_surface
                if (previous is None or
                        not 0 < observed_ns - previous['observed_ns'] < 500_000_000):
                    self.active = False
                    self.active_surface = None
                    result['status'] = 'near_surface_identity_gap'
                    return result
                same = self._compare(points, current, previous, intrinsic, scale)
                result['same_surface'] = same
                if same['surface_agreement'] < .85:
                    self.active = False
                    self.active_surface = None
                    result['status'] = 'near_surface_identity_changed'
                    return result
                self.active_surface = current
                result.update(status='same_near_surface_still_current', imminent=True)
                return result
            def prior(low_ms, high_ms, target_ms):
                choices = [item for item in self.samples if
                           low_ms <= (observed_ns - item['observed_ns']) / 1e6 <= high_ms]
                return min(choices, key=lambda item: abs(
                    (observed_ns - item['observed_ns']) / 1e6 - target_ms)) if choices else None
            long_prior = prior(350, 500, 425)
            short_prior = prior(100, 300, 200)
            if long_prior is None or short_prior is None:
                result['status'] = 'awaiting_two_motion_windows'
                return result
            long = self._compare(points, current, long_prior, intrinsic, scale)
            short = self._compare(points, current, short_prior, intrinsic, scale)
            result.update(long_window=long, short_window=short)
            self.active = (long['closure_m'] is not None and
                           long['closure_m'] / (long['span_ms'] / 1000) >= .075 and
                           short['closure_m'] is not None and
                           short['closure_m'] / (short['span_ms'] / 1000) >= .05
                           and long['surface_agreement'] >= .85
                           and short['surface_agreement'] >= .85)
            self.active_surface = current if self.active else None
            result.update(status='approaching_near_surface' if self.active else
                          'near_surface_without_verified_approach', imminent=self.active)
            return result
        except (KeyError, TypeError, ValueError, IndexError) as error:
            self.active = False
            self.active_surface = None
            result['status'] = f'invalid_motion_evidence:{error}'
            return result

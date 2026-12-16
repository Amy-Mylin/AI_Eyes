"""仅供测试：同锚静止障碍点短时记忆，不生成身体通路或行动许可。"""

import math

import numpy as np


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _rigid(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6) or
            not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=.02) or
            abs(np.linalg.det(matrix[:3, :3])-1.) > .02):
        raise ValueError('T_anchor_camera不是有效刚体变换')
    return matrix


class ObstacleMemory:
    """一时只跟一个object_id；全部阈值为开发选值，无物理置信保证。"""

    def __init__(self, *, max_memory_age_s=1.5, max_pose_age_s=.25,
                 max_frame_age_s=.25, max_pair_skew_s=.06,
                 max_gap_frames=3, max_pose_step_m=1.5,
                 max_pose_turn_deg=150., max_static_residual_m=.25,
                 max_estimate_uncertainty_m=.30, drift_m_per_s=.08,
                 pose_motion_uncertainty_ratio=.05, stop_distance_m=1.2):
        values = (max_memory_age_s, max_pose_age_s, max_frame_age_s,
                  max_pair_skew_s, max_pose_step_m, max_pose_turn_deg,
                  max_static_residual_m, max_estimate_uncertainty_m,
                  drift_m_per_s, pose_motion_uncertainty_ratio, stop_distance_m)
        if (not all(_finite_number(x) and x > 0 for x in values) or
                type(max_gap_frames) is not int or max_gap_frames < 1):
            raise ValueError('开发期限、几何或不确定性阈值无效')
        self.max_memory_age_s = max_memory_age_s
        self.max_pose_age_s = max_pose_age_s
        self.max_frame_age_s = max_frame_age_s
        self.max_pair_skew_s = max_pair_skew_s
        self.max_gap_frames = max_gap_frames
        self.max_pose_step_m = max_pose_step_m
        self.max_pose_turn_deg = max_pose_turn_deg
        self.max_static_residual_m = max_static_residual_m
        self.max_estimate_uncertainty_m = max_estimate_uncertainty_m
        self.drift_m_per_s = drift_m_per_s
        self.pose_motion_uncertainty_ratio = pose_motion_uncertainty_ratio
        self.stop_distance_m = stop_distance_m
        self.reset()

    def reset(self):
        self.identity = None
        self.retired_identities = set()
        self.last_sequence = None
        self.last_time_s = None
        self.last_pose = None
        self.anchor_point = None
        self.source_frame_id = None
        self.source_observed_s = None
        self.source_uncertainty_m = None
        self.source_pose = None
        self.movement_latched = False

    def _discard_point(self):
        # 失效仅撤点，不清同轮水位；迟到旧帧不得把点重新带回来。
        self.anchor_point = None
        self.source_frame_id = None
        self.source_observed_s = None
        self.source_uncertainty_m = None
        self.source_pose = None

    def _mark_frame(self, sequence, observed_s, pose=None):
        self.last_sequence = sequence
        self.last_time_s = observed_s
        self.last_pose = pose.copy() if pose is not None else None

    def _result(self, state, reason, *, identity, frame_id, sequence,
                observed_s, now_s, camera=None, uncertainty=None,
                observed_anchor=None, stored=False, had_memory=False):
        distance = float(np.linalg.norm(camera)) if camera is not None else None
        suggested = (state == 'unknown' or (distance is not None and
                      distance - (uncertainty or 0.) <= self.stop_distance_m))
        return {'schema': 'obstacle-memory-probe.v1',
            'state': state, 'reason': reason,
            'session_id': identity[0], 'source_epoch': identity[1],
            'reference_epoch': identity[2], 'clock_id': identity[3],
            'calibration_id': identity[4], 'object_id': identity[5],
            'frame_id': frame_id, 'sequence': sequence,
            'observed_s': observed_s, 'evaluated_s': now_s,
            'frame_age_s': now_s-observed_s,
            'camera_relative_m': camera.tolist() if camera is not None else None,
            'distance_m': distance,
            'anchor_point_m': (observed_anchor.tolist() if state == 'observed'
                               and observed_anchor is not None else
                               self.anchor_point.tolist() if state == 'estimated'
                               and self.anchor_point is not None else None),
            'body_relative': None,
            'body_relative_m': None,
            'estimated_uncertainty_m': uncertainty,
            'uncertainty_basis': 'development_assumption_not_physical_confidence',
            'memory_source_frame_id': (self.source_frame_id if state == 'estimated'
                                       else frame_id if state == 'observed' and stored else None),
            'memory_source_observed_s': (self.source_observed_s if state == 'estimated'
                                         else observed_s if state == 'observed' and stored else None),
            'memory_age_s': (now_s-self.source_observed_s if state == 'estimated'
                             else 0. if state == 'observed' and stored else None),
            'source_age_s': (now_s-self.source_observed_s if state == 'estimated'
                             else now_s-observed_s if state == 'observed' and stored else None),
            'memory_valid_until_s': (self.source_observed_s+self.max_memory_age_s
                if state == 'estimated' and self.anchor_point is not None else None),
            'stop_suggested': bool(suggested),
            'stop_basis': ('unknown_no_distance_or_body_evidence' if state == 'unknown'
                           else 'camera_distance_development_threshold' if suggested else None),
            'movement_permission': False}

    def update(self, *, session_id, source_epoch, reference_epoch, clock_id,
               calibration_id, frame_id, sequence, observed_s, pose_observed_s,
               pose_valid_until_s, now_s, T_anchor_camera,
               point_in_camera_m=None, tracking=True, obstacle_motion='unknown',
               motion_contradiction=False, object_id='target',
               point_uncertainty_m=.05, pose_uncertainty_m=.05):
        identity = (session_id, source_epoch, reference_epoch,
                    clock_id, calibration_id, object_id)
        if (not all(isinstance(x, str) and x for x in
                    (session_id, clock_id, calibration_id, frame_id, object_id)) or
                type(source_epoch) is not int or source_epoch < 0 or
                type(reference_epoch) is not int or reference_epoch < 0 or
                type(sequence) is not int or sequence < 0 or
                obstacle_motion not in ('unknown', 'stationary', 'moving') or
                not all(_finite_number(x) for x in
                    (observed_s, pose_observed_s, pose_valid_until_s, now_s,
                     point_uncertainty_m, pose_uncertainty_m)) or
                point_uncertainty_m < 0 or pose_uncertainty_m < 0):
            raise ValueError('输入身份、同域时刻或不确定性无效')
        had_memory = self.anchor_point is not None
        if identity in self.retired_identities:
            return self._result('unknown', 'retired_identity_requires_new_epoch',
                identity=identity, frame_id=frame_id, sequence=sequence,
                observed_s=observed_s, now_s=now_s, had_memory=had_memory)
        previous_identity = self.identity
        source_changed = previous_identity is not None and identity != previous_identity
        if source_changed:
            self.retired_identities.add(previous_identity)
            self._discard_point()
            self.last_pose = None
            self.last_sequence = None
            self.last_time_s = None
            self.movement_latched = False
        self.identity = identity
        changed_field = (next((name for name, before, after in zip(
            ('session', 'source_epoch', 'reference_epoch', 'clock',
             'calibration', 'object'), previous_identity, identity)
            if before != after), None) if source_changed else None)
        point = None
        if point_in_camera_m is not None:
            point = np.asarray(point_in_camera_m, dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError('当前相机点不是有限三维坐标')
        if self.last_sequence is not None and (
                sequence <= self.last_sequence or observed_s <= self.last_time_s):
            return self._result('unknown', 'out_of_order', identity=identity,
                frame_id=frame_id, sequence=sequence, observed_s=observed_s,
                now_s=now_s, had_memory=had_memory)
        if source_changed and point is None:
            self._mark_frame(sequence, observed_s)
            return self._result('unknown',
                f'{changed_field}_changed_requires_new_observation',
                identity=identity, frame_id=frame_id, sequence=sequence,
                observed_s=observed_s, now_s=now_s, had_memory=had_memory)
        gap = (self.last_sequence is not None and
               sequence-self.last_sequence > self.max_gap_frames)
        if gap:
            self._discard_point()
        if not tracking:
            self._discard_point()
            self._mark_frame(sequence, observed_s)
            return self._result('unknown', 'tracking_lost', identity=identity,
                frame_id=frame_id, sequence=sequence, observed_s=observed_s,
                now_s=now_s, had_memory=had_memory)
        try:
            pose = _rigid(T_anchor_camera)
        except (ValueError, TypeError):
            self._discard_point()
            self._mark_frame(sequence, observed_s)
            return self._result('unknown', 'invalid_pose', identity=identity,
                frame_id=frame_id, sequence=sequence, observed_s=observed_s,
                now_s=now_s, had_memory=had_memory)
        if (not observed_s <= now_s < observed_s+self.max_frame_age_s or
                not pose_observed_s <= now_s < pose_valid_until_s or
                now_s-pose_observed_s > self.max_pose_age_s or
                abs(pose_observed_s-observed_s) > self.max_pair_skew_s):
            self._discard_point()
            self._mark_frame(sequence, observed_s)
            return self._result('unknown', 'source_or_pose_expired_or_unpaired',
                identity=identity, frame_id=frame_id, sequence=sequence,
                observed_s=observed_s, now_s=now_s, had_memory=had_memory)
        if self.last_pose is not None:
            step = float(np.linalg.norm(pose[:3, 3]-self.last_pose[:3, 3]))
            relative = self.last_pose[:3, :3].T @ pose[:3, :3]
            turn = math.degrees(math.acos(float(np.clip(
                (np.trace(relative)-1)/2, -1, 1))))
            if step > self.max_pose_step_m or turn > self.max_pose_turn_deg:
                self._discard_point()
                self._mark_frame(sequence, observed_s)
                return self._result('unknown', 'pose_jump', identity=identity,
                    frame_id=frame_id, sequence=sequence, observed_s=observed_s,
                    now_s=now_s, had_memory=had_memory)
        self._mark_frame(sequence, observed_s, pose)
        if point is not None and point[2] <= 0:
            self._discard_point()
            return self._result('unknown', 'nonpositive_observed_depth',
                identity=identity, frame_id=frame_id, sequence=sequence,
                observed_s=observed_s, now_s=now_s, had_memory=had_memory)
        if motion_contradiction or obstacle_motion == 'moving':
            self._discard_point()
            self.movement_latched = True
        if point is not None:
            anchor = pose[:3, :3] @ point + pose[:3, 3]
            if (point_uncertainty_m+pose_uncertainty_m >
                    self.max_estimate_uncertainty_m):
                self._discard_point()
                return self._result('unknown',
                    'current_observation_uncertainty_exceeded',
                    identity=identity, frame_id=frame_id, sequence=sequence,
                    observed_s=observed_s, now_s=now_s, had_memory=had_memory)
            residual_conflict = False
            if (self.anchor_point is not None and
                    np.linalg.norm(anchor-self.anchor_point) >
                    self.max_static_residual_m):
                self._discard_point()
                self.movement_latched = True
                residual_conflict = True
            stored = False
            if (not (motion_contradiction or obstacle_motion == 'moving' or
                     residual_conflict) and
                    (not self.movement_latched or obstacle_motion == 'stationary')):
                self.anchor_point = anchor
                self.source_frame_id = frame_id
                self.source_observed_s = observed_s
                self.source_uncertainty_m = point_uncertainty_m+pose_uncertainty_m
                self.source_pose = pose.copy()
                self.movement_latched = False
                stored = True
            elif not stored:
                self._discard_point()
            return self._result('observed',
                ('current_point_movement_invalidated_memory' if
                 motion_contradiction or obstacle_motion == 'moving' or
                 residual_conflict or self.movement_latched
                 else 'current_point_new_source' if source_changed else 'current_point'),
                identity=identity,
                frame_id=frame_id, sequence=sequence, observed_s=observed_s,
                now_s=now_s, camera=point, observed_anchor=anchor,
                stored=stored,
                uncertainty=point_uncertainty_m+pose_uncertainty_m)
        if gap:
            return self._result('unknown', 'frame_gap', identity=identity,
                frame_id=frame_id, sequence=sequence, observed_s=observed_s,
                now_s=now_s, had_memory=had_memory)
        if self.movement_latched:
            return self._result('unknown', 'known_or_contradicted_motion',
                identity=identity, frame_id=frame_id, sequence=sequence,
                observed_s=observed_s, now_s=now_s, had_memory=had_memory)
        if self.anchor_point is None:
            return self._result('unknown',
                f'{changed_field}_changed_requires_new_observation' if source_changed else
                'no_current_or_retained_point',
                identity=identity, frame_id=frame_id, sequence=sequence,
                observed_s=observed_s, now_s=now_s, had_memory=had_memory)
        age = now_s-self.source_observed_s
        if age >= self.max_memory_age_s:
            self._discard_point()
            return self._result('unknown', 'memory_expired', identity=identity,
                frame_id=frame_id, sequence=sequence, observed_s=observed_s,
                now_s=now_s, had_memory=True)
        movement = float(np.linalg.norm(pose[:3, 3]-self.source_pose[:3, 3]))
        uncertainty = (self.source_uncertainty_m+pose_uncertainty_m+
                       age*self.drift_m_per_s+
                       movement*self.pose_motion_uncertainty_ratio)
        if uncertainty > self.max_estimate_uncertainty_m:
            self._discard_point()
            return self._result('unknown', 'uncertainty_exceeded',
                identity=identity, frame_id=frame_id, sequence=sequence,
                observed_s=observed_s, now_s=now_s, had_memory=True)
        camera = np.linalg.inv(pose)[:3, :3] @ (
            self.anchor_point-pose[:3, 3])
        return self._result('estimated', 'stationary_assumption',
            identity=identity, frame_id=frame_id, sequence=sequence,
            observed_s=observed_s, now_s=now_s, camera=camera,
            uncertainty=uncertainty)

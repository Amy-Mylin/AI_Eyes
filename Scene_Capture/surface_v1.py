"""固定参考相机的三态表面内核；只接收已核验同一坐标系的深度。"""
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Update:
    current: np.ndarray
    historical_unknown: np.ndarray
    cleared: np.ndarray
    clear_events: list
    reason: str


class SurfaceV1:
    """每像素只维护最近表面。清空仅限旧深度至新深度间的旧占用。"""

    def __init__(self, shape, confirmations=3, max_gap_s=1.0):
        self.shape = tuple(shape)
        if confirmations != 3:
            raise ValueError('v1 固定使用三次不同帧确认')
        self.confirmations = confirmations
        self.max_gap_s = max_gap_s
        self.epoch = 0
        self.reset()

    def reset(self, advance_epoch=True):
        if advance_epoch:
            self.epoch += 1
        self.surface = np.zeros(self.shape, np.float32)
        self.current = np.zeros(self.shape, bool)
        self.color = np.zeros((*self.shape, 3), np.uint8)
        self.candidate = np.zeros(self.shape, np.float32)
        self.votes = np.zeros(self.shape, np.uint8)
        self.near_candidate = np.zeros(self.shape, np.float32)
        self.near_votes = np.zeros(self.shape, np.uint8)
        self.proof_first_frame = np.zeros(self.shape, np.int32)
        self.proof_second_frame = np.zeros(self.shape, np.int32)
        self.proof_first_raw_ms = np.zeros(self.shape, np.float64)
        self.proof_second_raw_ms = np.zeros(self.shape, np.float64)
        self.proof_first_raw_depth = np.zeros(self.shape, np.float32)
        self.proof_second_raw_depth = np.zeros(self.shape, np.float32)
        self.last_vote_time = None
        self.last_input_time = None
        self.last_input_frame = None
        self.last_input_raw_time_ms = None
        self.depth_history = []
        self.last_filtered_depth = np.zeros(self.shape, np.float32)
        self.last_frame = None
        self.last_timestamp = np.zeros(self.shape, np.float64)
        self.last_raw_timestamp_ms = np.zeros(self.shape, np.float64)
        self.cleared = np.zeros(self.shape, bool)
        self.current_clear_start_m = np.zeros(self.shape, np.float32)
        self.current_clear_end_m = np.zeros(self.shape, np.float32)
        self.old_depth = np.zeros(self.shape, np.float32)
        self.new_depth = np.zeros(self.shape, np.float32)
        self.events = []

    def freeze(self, reason='pose_invalid'):
        self.current.fill(False)
        self.candidate.fill(0)
        self.votes.fill(0)
        self.near_votes.fill(0)
        self.last_vote_time = None
        self.depth_history.clear()
        self.last_filtered_depth.fill(0)
        self.cleared.fill(False)
        self.current_clear_start_m.fill(0)
        self.current_clear_end_m.fill(0)
        return Update(self.current.copy(), self.surface > 0, self.cleared.copy(), [], reason)

    def update(self, depth, color, *, frame_id, timestamp_s, raw_timestamp_ms=None, pose_valid=True,
               reason='fixed_reference_valid', source=None):
        z = np.asarray(depth, dtype=np.float32)
        c = np.asarray(color, dtype=np.uint8)
        if z.shape != self.shape or c.shape != (*self.shape, 3):
            raise ValueError('深度和彩色尺寸不一致')
        if not pose_valid:
            return self.freeze(reason)
        if not np.isfinite(timestamp_s) or not isinstance(frame_id, (int, np.integer)):
            return self.freeze('invalid_time_or_frame')
        if self.last_input_time is not None and (timestamp_s <= self.last_input_time or frame_id <= self.last_input_frame):
            return self.freeze('non_monotonic_time_or_frame')
        if raw_timestamp_ms is not None:
            if not np.isfinite(raw_timestamp_ms):
                return self.freeze('invalid_raw_timestamp')
            if self.last_input_raw_time_ms is not None and raw_timestamp_ms <= self.last_input_raw_time_ms:
                return self.freeze('non_monotonic_raw_timestamp')
            self.last_input_raw_time_ms = raw_timestamp_ms
        self.last_input_time, self.last_input_frame = timestamp_s, frame_id
        raw_z = z.copy()
        raw_valid = np.isfinite(raw_z) & (raw_z > .15) & (raw_z < 6)
        if min(self.shape) >= 5:
            filtered = cv2.medianBlur(np.where(np.isfinite(z), z, 0).astype(np.float32), 5)
            self.depth_history.append(filtered)
            self.depth_history = self.depth_history[-3:]
            z = np.median(np.stack(self.depth_history), axis=0).astype(np.float32)
        valid = raw_valid & (z > .15) & (z < 6) & (abs(raw_z - z) <= .025 + .005 * raw_z)
        self.last_filtered_depth = np.where(valid,z,0).astype(np.float32)
        known = self.surface > 0
        tol = .04 + .01 * self.surface * self.surface
        near = valid & known & (z < self.surface - tol)
        farther = valid & known & (z > self.surface + tol)
        stable = valid & known & ~(near | farther)
        gap_ok = self.last_vote_time is not None and 0 < timestamp_s - self.last_vote_time <= self.max_gap_s
        farther_with_raw_time = farther & (raw_timestamp_ms is not None)
        consistent = farther_with_raw_time & gap_ok & (abs(z - self.candidate) <= .025 + .005 * z)
        self.votes = np.where(farther_with_raw_time, np.where(consistent, np.minimum(self.votes.astype(np.int16) + 1, 255), 1), 0).astype(np.uint8)
        self.candidate = np.where(farther_with_raw_time, z, 0)
        near_consistent = near & gap_ok & (abs(z - self.near_candidate) <= .025 + .005 * z)
        self.near_votes = np.where(near, np.where(near_consistent, np.minimum(self.near_votes.astype(np.int16) + 1, 255), 1), 0).astype(np.uint8)
        self.near_candidate = np.where(near, z, 0)
        self.last_vote_time = timestamp_s
        # 两侧各留误差边界，清空区间不能包含旧物表面或新背景表面。
        proof_min_raw = np.minimum(np.minimum(self.proof_first_raw_depth, self.proof_second_raw_depth), raw_z)
        confirmed = farther_with_raw_time & (self.votes >= self.confirmations) & (np.minimum(z, proof_min_raw) - self.surface > 2 * tol)
        near_confirmed = near & (self.near_votes >= self.confirmations)
        first = farther & (self.votes == 1)
        second = farther & (self.votes == 2)
        self.proof_first_frame[first] = frame_id
        self.proof_second_frame[second] = frame_id
        self.proof_first_raw_depth[first] = raw_z[first]
        self.proof_second_raw_depth[second] = raw_z[second]
        if raw_timestamp_ms is not None:
            self.proof_first_raw_ms[first] = raw_timestamp_ms
            self.proof_second_raw_ms[second] = raw_timestamp_ms
        # 当前清空只能由本帧有效远表面支撑；历史确认留在 events。
        self.cleared = valid & (self.old_depth > 0) & stable
        self.cleared[near_confirmed] = False
        self.old_depth[near_confirmed] = 0
        self.new_depth[near_confirmed] = 0
        # 只清除旧表面所在的前方区间；新远表面是当前占用，后方仍未知。
        ys, xs = np.where(confirmed)
        events = []
        for y, x in zip(ys.tolist(), xs.tolist()):
            event = {'epoch': self.epoch, 'x': x, 'y': y,
                     'old_depth_m': float(self.surface[y, x]), 'new_depth_m': float(z[y, x]),
                     'cleared_z_start_m': float(self.surface[y, x] + tol[y, x]),
                     'cleared_z_end_m': float(min(z[y, x], proof_min_raw[y, x]) - tol[y, x]),
                     'old_frame_id': self.last_frame[y, x] if self.last_frame is not None else None,
                     'old_wall_timestamp_s': float(self.last_timestamp[y, x]),
                     'old_raw_depth_timestamp_ms': float(self.last_raw_timestamp_ms[y, x]),
                     'confirm_frame_id': frame_id, 'confirm_timestamp_s': timestamp_s,
                     'confirm_raw_depth_timestamp_ms': raw_timestamp_ms,
                     'proof_frame_ids': [int(self.proof_first_frame[y, x]), int(self.proof_second_frame[y, x]), int(frame_id)],
                     'proof_raw_depth_timestamps_ms': [float(self.proof_first_raw_ms[y, x]), float(self.proof_second_raw_ms[y, x]), raw_timestamp_ms],
                     'proof_raw_depth_m': [float(self.proof_first_raw_depth[y, x]), float(self.proof_second_raw_depth[y, x]), float(raw_z[y, x])],
                     'confirmation_count': int(self.votes[y, x]), 'evidence_type': 'repeated_farther_valid_depth',
                     'source': source}
            events.append(event)
        self.old_depth[confirmed] = self.surface[confirmed]
        self.new_depth[confirmed] = z[confirmed]
        self.current_clear_start_m = np.where(valid & (stable | confirmed) & (self.old_depth > 0), self.old_depth + tol, 0).astype(np.float32)
        self.current_clear_end_m = np.where(valid & (stable | confirmed) & (self.old_depth > 0),
            np.minimum(np.minimum(raw_z, z), self.new_depth) - tol, 0).astype(np.float32)
        self.cleared = self.current_clear_end_m > self.current_clear_start_m
        accept = valid & (~known | near_confirmed | confirmed)
        self.surface[accept] = z[accept]
        self.surface[stable] = .6 * self.surface[stable] + .4 * z[stable]
        self.color[accept | stable] = c[accept | stable]
        if self.last_frame is None:
            self.last_frame = np.empty(self.shape, dtype=object)
            self.last_frame.fill(None)
        self.last_frame[accept | stable] = frame_id
        self.last_timestamp[accept | stable] = timestamp_s
        if raw_timestamp_ms is not None:
            self.last_raw_timestamp_ms[accept | stable] = raw_timestamp_ms
        self.current = valid & (accept | stable)
        self.votes[confirmed] = 0
        self.near_votes[near_confirmed] = 0
        self.events.extend(events)
        return Update(self.current.copy(), known & ~self.current, self.cleared.copy(), events, reason)

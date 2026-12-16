"""原始受阻深度的附加重复性证据；不能撤销空间检查的停下或未知。"""

from __future__ import annotations

from collections import deque
import json
import math

import numpy as np


_RADIUS_M = 0.03  # 开发假设，非深度误差标定结果。
_MIN_POINTS = 3  # 同一原网格内的当前帧点数；开发假设。
_TTL_NS = 500_000_000
_CLOCK_DISAGREEMENT_MS = 25.0  # 双时钟连续性开发门限，待设备量化。


def _identity_key(identity):
    if identity is None or identity == '' or identity == {}:
        raise ValueError('identity 须由调用方提供完整且非空的 boot/session/camera/pose/body/profile 签名')
    try:
        return json.dumps(identity, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('identity 必须可稳定序列化且无非有限数值') from exc


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} 必须为非负整数')
    return int(value)


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须为有限数字')
    return float(value)


def _near_each_current(current, previous):
    """分块检查每个当前点在另一帧是否有 3 厘米内的近点。"""
    matched = np.zeros(len(current), dtype=bool)
    if not len(current) or not len(previous):
        return matched
    radius_sq = _RADIUS_M * _RADIUS_M
    for first in range(0, len(current), 256):
        points = current[first:first + 256]
        found = np.zeros(len(points), dtype=bool)
        for other in range(0, len(previous), 512):
            delta = points[:, None, :] - previous[None, other:other + 512, :]
            found |= np.any(np.sum(delta * delta, axis=2) <= radius_sq, axis=1)
            if found.all():
                break
        matched[first:first + len(points)] = found
    return matched


class DepthRepeatability:
    """最多保留同身份的最近三帧；更新顺序必须是因果新帧。"""

    def __init__(self):
        self._history = deque(maxlen=3)
        self._identity = None
        self._last_seq = None
        self._last_host_ns = None
        self._last_sdk_ms = None
        self._sdk_domain = None

    def clear(self):
        self._history.clear()
        self._identity = self._last_seq = self._last_host_ns = None
        self._last_sdk_ms = self._sdk_domain = None

    def _reply(self, raw_verdict, points, status, *, accepted, reset_reason=None,
               cells=None, support=None, matched_points=0):
        return {
            'schema': 'depth-repeatability.v1',
            'raw_verdict': raw_verdict,
            'raw_stop_required': raw_verdict != '通过候选' or bool(points) or not accepted,
            'depth_status': status,
            'frame_accepted': accepted,
            'reset_reason': reset_reason,
            'raw_blocked_point_count': points,
            'matched_current_point_count': matched_points,
            'repeatable_cells_rc': cells or [],
            'support_counts_by_cell': support or [],
            'history_frame_seqs': [f['seq'] for f in self._history],
            'assumptions': {
                'radius_m': _RADIUS_M, 'min_current_points_per_original_cell': _MIN_POINTS,
                'max_causal_history_ms': _TTL_NS / 1e6,
                'max_dual_clock_interval_difference_ms': _CLOCK_DISAGREEMENT_MS,
                'status': '开发假设，未证明真实物理障碍或校准误差界',
            },
            'movement_permission': False,
        }

    def update(self, *, identity, frame_seq, host_ns, evaluation_host_ns,
               sdk_ms, sdk_domain, blocked_xyz_m, voxel_rc, raw_verdict):
        signature = _identity_key(identity)
        seq = _integer(frame_seq, 'frame_seq')
        observed_ns = _integer(host_ns, 'host_ns')
        evaluated_ns = _integer(evaluation_host_ns, 'evaluation_host_ns')
        sdk_time = _finite(sdk_ms, 'sdk_ms')
        if not isinstance(sdk_domain, str) or not sdk_domain.strip():
            raise ValueError('sdk_domain 缺失')
        if raw_verdict not in ('通过候选', '空间不足', '未知'):
            raise ValueError('raw_verdict 无效')
        xyz = np.asarray(blocked_xyz_m, dtype=float)
        rc = np.asarray(voxel_rc)
        if xyz.shape == (0,):
            xyz = xyz.reshape(0, 3)
        if rc.shape == (0,):
            rc = rc.astype(int).reshape(0, 2)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError('blocked_xyz_m 必须为有限 N×3 米坐标')
        if (rc.ndim != 2 or rc.shape != (len(xyz), 2)
                or not np.issubdtype(rc.dtype, np.integer)
                or np.any(rc < 0)):
            raise ValueError('voxel_rc 必须为同行非负整数 N×2 原网格坐标')
        if raw_verdict == '通过候选' and len(xyz):
            raise ValueError('原结论通过时不能同时传入受阻点')
        if evaluated_ns < observed_ns or evaluated_ns - observed_ns > _TTL_NS:
            self.clear()
            return self._reply(raw_verdict, len(xyz), 'rejected_frame', accepted=False,
                               reset_reason='future_or_expired_frame')

        reset_reason = None
        if self._identity is not None and signature != self._identity:
            self.clear()
            reset_reason = 'identity_changed'
        elif self._sdk_domain is not None and sdk_domain != self._sdk_domain:
            self.clear()
            reset_reason = 'sdk_domain_changed'
        elif self._last_seq is not None:
            if seq <= self._last_seq:
                self._history.clear()
                return self._reply(raw_verdict, len(xyz), 'rejected_frame', accepted=False,
                                   reset_reason='old_frame_seq')
            if observed_ns <= self._last_host_ns or sdk_time <= self._last_sdk_ms:
                self.clear()
                return self._reply(raw_verdict, len(xyz), 'rejected_frame', accepted=False,
                                   reset_reason='clock_reversed')
            host_step_ms = (observed_ns - self._last_host_ns) / 1e6
            sdk_step_ms = sdk_time - self._last_sdk_ms
            if abs(host_step_ms - sdk_step_ms) > _CLOCK_DISAGREEMENT_MS:
                self.clear()
                reset_reason = 'dual_clock_interval_mismatch'

        self._identity, self._sdk_domain = signature, sdk_domain
        self._last_seq, self._last_host_ns, self._last_sdk_ms = seq, observed_ns, sdk_time
        while self._history and (observed_ns - self._history[0]['host_ns'] > _TTL_NS
                                 or sdk_time - self._history[0]['sdk_ms'] > _TTL_NS / 1e6):
            self._history.popleft()
        self._history.append(dict(seq=seq, host_ns=observed_ns, sdk_ms=sdk_time,
                                  xyz=xyz.copy()))
        if len(self._history) < 3:
            return self._reply(raw_verdict, len(xyz), 'insufficient_samples', accepted=True,
                               reset_reason=reset_reason)
        # 最近三帧均须有同位置深度；较早历史一律不参与当前判断。
        repeated = (_near_each_current(xyz, self._history[-2]['xyz'])
                    & _near_each_current(xyz, self._history[-3]['xyz']))
        matched = int(repeated.sum())
        if matched:
            cells, counts = np.unique(rc[repeated], axis=0, return_counts=True)
            support = [{'cell_rc': cell.tolist(), 'current_point_count': int(count)}
                       for cell, count in zip(cells, counts) if count >= _MIN_POINTS]
        else:
            support = []
        return self._reply(raw_verdict, len(xyz),
                           'repeatable_depth' if support else 'unconfirmed_depth',
                           accepted=True, reset_reason=reset_reason,
                           cells=[s['cell_rc'] for s in support], support=support,
                           matched_points=matched)

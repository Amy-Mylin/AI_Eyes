"""保留目的地的路线任务；只编排已有定位与空间回执，不生成通行证据。"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'route_navigation'))
from navigation import NavigationPipeline  # noqa: E402


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class RouteTask:
    """单任务生命周期。actionable仅为离线逻辑候选，live_actionable始终为false。"""

    def __init__(self, route, *, task_id, destination, mode='offline_replay'):
        if not isinstance(task_id, str) or not task_id or not isinstance(destination, str) or not destination:
            raise ValueError('任务和目的地必须明确')
        self.pipeline = NavigationPipeline(copy.deepcopy(route), mode=mode)
        self.task_id, self.destination, self.mode = task_id, destination, mode
        self.status, self.phase = 'active', 'awaiting_start'
        self.generation = 1
        self.last_time = None
        self.resume_after_ms = None
        self.deadline = None
        self.last_navigation = None
        self.pending_reconnect = None
        self.pending_deadline = None
        self.reason = 'new_task_requires_evidence'

    def snapshot(self):
        nav = self.pipeline.route
        return {'schema': 'integration-route-task.v1', 'task_id': self.task_id,
                'destination': self.destination, 'status': self.status, 'phase': self.phase,
                'task_generation': self.generation, 'route_id': nav.route['route_id'],
                'route_revision': nav.route['route_revision'], 'route_anchor_id': nav.anchor_id,
                'current_segment_index': nav.segment, 'route_started': nav.started,
                'pending_reconnect': copy.deepcopy(self.pending_reconnect),
                'pending_reconnect_valid_until_ms': self.pending_deadline,
                'valid_until_ms': self.deadline, 'reason': self.reason,
                'actionable': self.deadline is not None and self.status == 'active',
                'live_actionable': False, 'evidence_mode': self.mode,
                'revoke_previous': self.deadline is None}

    def _revoke(self, phase, reason):
        self.phase, self.reason, self.deadline = phase, reason, None
        self.pipeline.route.last_action_deadline = None
        self.pending_reconnect = None
        self.pending_deadline = None
        self.last_navigation = None
        return self.snapshot()

    def control(self, action, *, now_ms=None):
        if now_ms is not None and (not finite(now_ms) or self.last_time is not None and now_ms < self.last_time):
            return {'accepted': False, 'reason': 'control_clock_invalid', 'task': self.snapshot()}
        if self.status == 'completed':
            return {'accepted': False, 'reason': 'task_already_ended', 'task': self.snapshot()}
        if action == 'pause' and self.status == 'active':
            self.status = 'paused'
            self.generation += 1
            result = self._revoke('paused', 'user_paused')
        elif action == 'resume' and self.status == 'paused':
            self.status = 'active'
            self.generation += 1
            fences = [value for value in (self.last_time, now_ms) if value is not None]
            self.resume_after_ms = max(fences) if fences else None
            result = self._revoke('awaiting_evidence', 'resume_requires_new_frame')
        elif action == 'end':
            self.status = 'completed'
            self.generation += 1
            result = self._revoke('completed', 'user_ended')
        else:
            return {'accepted': False, 'reason': 'invalid_task_transition', 'task': self.snapshot()}
        return {'accepted': True, 'task': result}

    def revoke_evidence(self, reason):
        """断流或深度失效只撤销依据，保留目的地和已确认路段。"""
        phase = self.status if self.status in ('paused', 'completed') else 'lost'
        return self._revoke(phase, reason)

    def _frame_gate(self, timestamp, now_ms):
        if self.status == 'completed':
            return self._revoke('completed', 'user_ended')
        if not finite(timestamp) or not finite(now_ms) or now_ms < timestamp - 50:
            return self._revoke('lost', 'evaluation_clock_invalid')
        if self.status == 'paused':
            # 暂停期间见到的帧也不能在继续后当成新帧。
            self.last_time = max(timestamp, self.last_time) if self.last_time is not None else timestamp
            return self._revoke('paused', 'user_paused')
        if ((self.last_time is not None and timestamp <= self.last_time)
                or self.resume_after_ms is not None and timestamp <= self.resume_after_ms):
            return self._revoke('awaiting_evidence', 'stale_or_pre_resume_frame')
        self.last_time = timestamp
        self.pipeline.route.last_action_deadline = None
        self.deadline, self.pending_reconnect, self.pending_deadline = None, None, None
        self.phase, self.reason = 'awaiting_evidence', 'current_frame_not_checked'
        return None

    def consume_location(self, location, *, body_forward_route=None, body_evidence=None,
                         spatial=None, now_ms=None):
        """消费RouteNavigator的原格式回执；合成位置只用于独立标记的控制试验。"""
        timestamp = location.get('rgb_timestamp_ms')
        now = timestamp if now_ms is None and self.mode == 'offline_replay' else now_ms
        rejected = self._frame_gate(timestamp, now)
        if rejected is not None:
            return {'task': rejected, 'navigation': None, 'route_location': location}
        return self._consume_checked(location, body_forward_route, body_evidence, spatial, now)

    def _consume_checked(self, location, vector, body, spatial, now):
        navigation = self.pipeline.route.step(location, vector, body, spatial, now_ms=now)
        self.last_navigation = copy.deepcopy(navigation)
        self.reason = navigation['reason']
        self.pending_reconnect = copy.deepcopy(navigation.get('reconnect_request'))
        if self.pending_reconnect is not None:
            # 候选请求也随原证据到期；没有回执不代表可以无限保留。
            deadlines = [location['valid_until_ms'], self.pending_reconnect['valid_until_ms']]
            deadlines.extend(receipt['valid_until_ms'] for receipt in (body, spatial)
                             if isinstance(receipt, dict) and finite(receipt.get('valid_until_ms')))
            self.pending_deadline = min(deadlines)
            self.pending_reconnect['valid_until_ms'] = self.pending_deadline
            if self.pending_deadline <= now:
                self.pending_reconnect, self.pending_deadline = None, None
        self.deadline = None
        if navigation['actionable']:
            # 只取已有最早截止时间，绝不在接收/继续时续期。
            self.deadline = min(location['valid_until_ms'], body['valid_until_ms'], spatial['valid_until_ms'])
            self.phase = navigation['state']
        elif navigation['state'] in ('lost', 'deviated', 'reconnecting', 'awaiting_start'):
            self.phase = navigation['state']
        else:
            self.phase = 'blocked' if navigation['reason'] == 'current_connected_passage_unverified' else 'awaiting_evidence'
        return {'task': self.snapshot(), 'navigation': navigation, 'route_location': location}

    def process_frame(self, frame, *, now_ms=None, receipt_provider=None,
                      body_forward_route=None, body_evidence=None, spatial=None):
        """定位一次→本帧请求→空间/身体回执→状态更新。provider不可自行补真值。"""
        now = frame.rgb_timestamp_ms if now_ms is None and self.mode == 'offline_replay' else now_ms
        rejected = self._frame_gate(frame.rgb_timestamp_ms, now)
        if rejected is not None:
            return {'task': rejected, 'local_pose': None, 'route_location': None, 'navigation': None}
        located = self.pipeline.locate_frame(frame, now_ms=now)
        location = located['route_location']
        request = self.pipeline.route.reconnect_request(location)
        if receipt_provider is not None:
            receipts = receipt_provider(copy.deepcopy(located), copy.deepcopy(request))
            body_forward_route = receipts.get('body_forward_route')
            body_evidence, spatial = receipts.get('body_evidence'), receipts.get('spatial')
        return {**located, **self._consume_checked(location, body_forward_route, body_evidence, spatial, now)}

    def tick(self, now_ms, *, clock='timestamp_domain.system_time'):
        if self.status != 'active':
            return self.snapshot()
        if (clock != 'timestamp_domain.system_time' or not finite(now_ms)
                or self.last_time is not None and now_ms < self.last_time):
            return self._revoke('lost', 'evaluation_clock_invalid')
        if self.deadline is not None and now_ms >= self.deadline:
            self.pipeline.route.invalidate(now_ms, clock)
            return self._revoke('lost', 'route_task_evidence_expired')
        if self.pending_deadline is not None and now_ms >= self.pending_deadline:
            self.pipeline.route.invalidate(now_ms, clock)
            return self._revoke('lost', 'pending_reconnect_expired')
        return self.snapshot()

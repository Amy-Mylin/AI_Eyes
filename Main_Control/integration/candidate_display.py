"""深度图中可见空隙的显示状态。像素候选不产生人体或路线通行许可。"""
from dataclasses import dataclass
import math


@dataclass
class CandidateDisplay:
    session: str | None = None
    last_frame: int = -1
    last_observed_ns: int = -1
    active: dict | None = None

    def withdraw(self, reason):
        previous = self.active
        self.active = None
        return {'visible': False, 'reason': reason, 'candidate': None,
                'withdrawn_ref': previous['source_ref'] if previous else None,
                'movement_permission': False}

    def expire(self, now_ns):
        if self.active and now_ns < self.active['valid_until_ns']:
            return {'visible': True, 'reason': '有效观察', 'candidate': self.active,
                    'withdrawn_ref': None, 'movement_permission': False}
        return self.withdraw('观察已到期')

    def update(self, *, session, frame, observed_ns, now_ns, raw_state,
               confirmed_clear, span, max_age_ns=500_000_000):
        if (not isinstance(session, str) or not session or type(frame) is not int or frame < 0
                or type(observed_ns) is not int or type(now_ns) is not int
                or type(max_age_ns) is not int or max_age_ns <= 0):
            return self.withdraw('来源不完整')
        if session != self.session:
            old = self.withdraw('采集会话改变')
            self.session, self.last_frame, self.last_observed_ns = session, -1, -1
            # 会话变化的第一帧先清旧状态，由本会话后续新帧建立候选。
            self.last_frame, self.last_observed_ns = frame, observed_ns
            return old
        if frame <= self.last_frame or observed_ns <= self.last_observed_ns:
            return self.withdraw('旧帧或时间倒退')
        self.last_frame, self.last_observed_ns = frame, observed_ns
        if not (type(observed_ns) is int and type(now_ns) is int
                and observed_ns <= now_ns < observed_ns + max_age_ns):
            return self.withdraw('观察过期或时间无效')
        if raw_state != 'clear':
            return self.withdraw('出现遮挡、收窄或未知，撤下旧候选')
        if not confirmed_clear:
            return self.withdraw('等待新观测确认')
        if (not isinstance(span, list) or len(span) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in span)
                or not 0 <= span[0] < span[2] < 640
                or not 0 <= span[1] == span[3] < 480):
            return self.withdraw('缺少可显示的两侧边缘')
        self.active = {'source_ref': f'{session}:{frame}', 'frame': frame,
                       'observed_ns': observed_ns, 'valid_until_ns': observed_ns + max_age_ns,
                       'image_span': span, 'kind': 'image_gap_observation'}
        return {'visible': True, 'reason': '可见空隙候选，通路待确认',
                'candidate': self.active, 'withdrawn_ref': None, 'movement_permission': False}

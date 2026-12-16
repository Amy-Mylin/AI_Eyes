"""回放时钟沿用采集时间差；暂停、断流和参考系重置立即撤销旧依据。"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Evidence:
    frame_id: str
    frame_number: int
    capture_ms: float
    deadline_ms: float
    reference_epoch: str


class ReplayClock:
    def __init__(self, session_id: str, time_domain: str):
        if not session_id or not time_domain:
            raise ValueError('回放须有原 session 和时间域')
        self.session_id = session_id
        self.time_domain = time_domain
        self.now_ms = None
        self.active = True
        self.epoch = None
        self.evidence = {}
        self.last_frame_number = -1
        self.last_capture_ms = None
        self.last_frame_id = None
        self.last_frame_epoch = None
        self.min_next_frame_number = 0

    def advance(self, capture_ms: float):
        if not isinstance(capture_ms, (int, float)) or not math.isfinite(capture_ms):
            raise ValueError('回放时间须为有限数字')
        if self.now_ms is not None and capture_ms < self.now_ms:
            raise ValueError('回放时钟不能倒退')
        self.now_ms = capture_ms

    def publish(self, kind: str, frame_id: str, frame_number: int,
                capture_ms: float, max_age_ms: float, reference_epoch: str):
        if not self.active:
            raise ValueError('暂停或断流期间不能接收依据')
        if (not kind or not frame_id or not reference_epoch or not isinstance(frame_number, int)
                or frame_number < 0 or not isinstance(max_age_ms, (int, float))
                or not math.isfinite(max_age_ms) or max_age_ms <= 0):
            raise ValueError('来源、帧、参考系及期限须完整')
        if frame_number < self.min_next_frame_number:
            raise ValueError('恢复后须等待新的原始帧')
        if frame_number < self.last_frame_number or (
                self.last_capture_ms is not None and capture_ms < self.last_capture_ms):
            raise ValueError('原始帧号或采集时间倒退')
        if (frame_number == self.last_frame_number and capture_ms == self.last_capture_ms
                and reference_epoch != self.last_frame_epoch):
            raise ValueError('同一原始帧不能跨参考系续期')
        self.set_epoch(reference_epoch)
        old = self.evidence.get(kind)
        if old is not None and old.frame_id == frame_id:
            if old.frame_number != frame_number or old.capture_ms != capture_ms:
                raise ValueError('同一帧 ID 的采集依据不一致')
            # 同一原始帧的重复读取不更新期限。
            return old
        self.advance(capture_ms)
        if (frame_number == self.last_frame_number and capture_ms == self.last_capture_ms
                and frame_id != self.last_frame_id):
            raise ValueError('同一原始帧不能以新 ID 续期')
        item = Evidence(frame_id, frame_number, capture_ms, capture_ms + max_age_ms, reference_epoch)
        self.evidence[kind] = item
        self.last_frame_number = frame_number
        self.last_capture_ms = capture_ms
        self.last_frame_id = frame_id
        self.last_frame_epoch = reference_epoch
        return item

    def valid(self, kind: str):
        item = self.evidence.get(kind)
        return bool(self.active and item and self.now_ms is not None
                    and self.now_ms < item.deadline_ms and item.reference_epoch == self.epoch)

    def revoke(self, kind: str):
        self.evidence.pop(kind, None)

    def set_epoch(self, reference_epoch: str):
        if not reference_epoch:
            raise ValueError('参考系 epoch 缺失')
        if self.epoch is not None and reference_epoch != self.epoch:
            self.evidence.clear()
        self.epoch = reference_epoch

    def pause(self):
        self.active = False
        self.evidence.clear()
        self.min_next_frame_number = self.last_frame_number + 1

    def resume(self):
        self.active = True

    def disconnect(self):
        self.pause()

"""仅优化读取克隆；轮廓点已在发布时归一为不可变 tuple。"""

from copy import deepcopy
from dataclasses import replace

from object_feed_v1 import ObjectFeed, ObjectSnapshot, TERMINAL


class FastObjectFeed(ObjectFeed):
    def read(self):
        with self._lock:
            state, reason, frame = self._state, self._reason, self._record
            age_ns = None
            if frame is not None:
                now = self._clock_ns()
                age_ns = now - frame.received_ns
                if now < frame.completed_ns:
                    state, reason = "error", "host_monotonic_clock_mismatch"
                elif age_ns > self._max_age_ns:
                    state, reason = "stale", "age_exceeded_at_read"
            available = state == "valid" and frame is not None
            run_state = self._state if self._state in TERMINAL | {"idle", "starting"} else "running"
            if available:
                # _candidate 已把每个轮廓点、环和坐标做成嵌套 tuple；候选顶层 dict 必须另建。
                # selection 仍允许嵌套可变结构，继续完整复制，防止消费者改内部槽。
                frame = replace(frame, selection=deepcopy(frame.selection),
                                candidates=tuple(dict(item) for item in frame.candidates))
            else:
                frame = None
            return ObjectSnapshot(available, state, reason, self._run_id,
                                  age_ns / 1e6 if age_ns is not None else None,
                                  frame, run_state)

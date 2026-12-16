"""同进程最新感知槽：容量一帧，读取时重新判断时效，不提供物理通行结论。"""
from copy import deepcopy
from dataclasses import dataclass
import threading
import time

import numpy as np
from perception_result_v1 import validate_result


@dataclass(frozen=True)
class PerceptionSnapshot:
    available: bool
    state: str
    reason: str
    run_id: str | None
    age_ms: float | None
    record: dict | None
    mask: np.ndarray | None


class LatestPerception:
    """读取方用read()获取当前快照；旧快照是历史证据，不能继续授权动作。"""
    def __init__(self, max_age_ms=300, clock_ns=time.monotonic_ns):
        if not 0 < max_age_ms <= 300:
            raise ValueError("接口时效上限须在0～300ms内")
        self._max_age_ns = int(max_age_ms * 1_000_000)
        self._clock_ns = clock_ns
        self._lock = threading.Lock()
        self._run_id = None
        self._state = "idle"
        self._reason = "no_run"
        self._record = None
        self._mask = None
        self._last_frame_id = -1

    def begin_run(self, run_id):
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("需要非空run_id")
        with self._lock:
            if self._run_id == run_id:
                raise ValueError("新run必须使用新标识，不能重新启用旧结果")
            self._run_id = run_id
            self._state, self._reason = "starting", "waiting_for_first_result"
            self._record = self._mask = None
            self._last_frame_id = -1

    def lifecycle(self, state, reason=None, run_id=None):
        with self._lock:
            if run_id is not None and run_id != self._run_id:
                return
            if state in {"completed", "stopped", "error"}:
                self._state, self._reason = state, reason or state
                self._record = self._mask = None
            elif state == "replay_ready" and self._state == "starting":
                self._state, self._reason = "ready", "waiting_for_first_result"

    def publish(self, record, mask):
        with self._lock:
            if record.get("run_id") != self._run_id:
                raise ValueError("拒绝其他run的迟到结果，不影响当前run")
            if self._state in {"completed", "stopped", "error"}:
                raise ValueError("已经终止的run不能发布新结果")
            try:
                validate_result(record)
                now = self._clock_ns()
                frame_id = record["frame_id"]
                if (record["clock_id"] != self._run_id or not isinstance(frame_id, int)
                        or frame_id <= self._last_frame_id or now < record["completed_monotonic_ns"]):
                    raise ValueError("帧序号、run时钟或完成时间不符合本进程约定")
                if record["status"] not in {"valid", "stale", "error"}:
                    raise ValueError("未知感知结果状态")
                if ((record["status"] == "valid" and not (record["computed_valid"] and record["display_eligible"]))
                        or (record["status"] == "stale" and (not record["computed_valid"] or record["display_eligible"]))
                        or (record["status"] == "error" and record["computed_valid"])):
                    raise ValueError("状态与计算/时效标志不一致")
                if record["computed_valid"]:
                    if (mask is None or mask.dtype != np.uint8 or mask.ndim != 2
                            or list(mask.shape) != record["image_hw"] or np.any(mask > 9)):
                        raise ValueError("内存mask必须与本帧十类协议的尺寸和ID一致")
                elif mask is not None:
                    raise ValueError("失败结果不能携带旧mask")
                # bytes背后的数组不可写，调用者/显示模块不能修改槽中已发布的像素。
                owned_mask = (np.frombuffer(mask.tobytes(), dtype=np.uint8).reshape(mask.shape)
                              if mask is not None else None)
                self._record = deepcopy(record)
                self._mask = owned_mask
                self._last_frame_id = frame_id
                self._state = record["status"]
                self._reason = record["status_reason"]
            except Exception:
                self._state, self._reason = "error", "invalid_publication"
                self._record = self._mask = None
                raise

    def read(self):
        with self._lock:
            if self._record is None:
                return PerceptionSnapshot(False, self._state, self._reason, self._run_id, None, None, None)
            record = self._record
            age_ns = self._clock_ns() - record["received_monotonic_ns"]
            state, reason = self._state, self._reason
            if age_ns < 0:
                state, reason = "error", "host_monotonic_clock_mismatch"
            elif state == "valid" and age_ns > self._max_age_ns:
                state, reason = "stale", "age_exceeded_at_read"
            available = (state == "valid" and record["computed_valid"]
                         and record["display_eligible"] and self._mask is not None)
            return PerceptionSnapshot(available, state, reason, self._run_id, age_ns / 1e6,
                                      deepcopy(record), self._mask if available else None)

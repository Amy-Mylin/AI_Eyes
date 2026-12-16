"""同进程物体观测接口。按原图坐标发布当前候选，读取时检查有效期。"""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
import threading
import time

from perception_feed_v1 import LatestPerception

SCHEMA = "object-observations.v1"
TERMINAL = {"completed", "stopped", "error"}
MIN_IOU = 0.30
MAX_SOURCE_GAP_S = 0.45
CONFIRM_OBSERVATIONS = 3


@dataclass(frozen=True)
class ObjectFrame:
    run_id: str
    frame_id: int
    image_hw: tuple
    source_pts_s: float | None
    received_ns: int
    completed_ns: int
    selection: dict
    candidates: tuple
    schema: str = SCHEMA
    coordinates: str = "original_image_pixels_xy_top_left"
    source_clock: str = "decoder_media_seconds"
    host_clock: str = "process_monotonic_ns"


@dataclass(frozen=True)
class ObjectSnapshot:
    available: bool
    state: str
    reason: str
    run_id: str | None
    age_ms: float | None
    frame: ObjectFrame | None
    run_state: str


def _iou(left, right):
    lx, ly, rx, ry = left
    ax, ay, bx, by = right
    overlap = max(0, min(rx, bx) - max(lx, ax)) * max(0, min(ry, by) - max(ly, ay))
    return overlap / ((rx - lx) * (ry - ly) + (bx - ax) * (by - ay) - overlap)


def _candidate(data, height, width):
    class_id, name = data["class_id"], data["name"]
    confidence = float(data["confidence"])
    x1, y1, x2, y2 = map(float, data["xyxy"])
    if (type(class_id) is not int or class_id < 0 or not isinstance(name, str) or not name
            or not 0 <= confidence <= 1 or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)):
        raise ValueError("候选类别、分数或位置无效")
    contours = tuple(tuple((int(x), int(y)) for x, y in ring) for ring in data["contours"])
    if any(not ring or any(not (0 <= x < width and 0 <= y < height) for x, y in ring)
           for ring in contours):
        raise ValueError("轮廓必须使用本帧原图像素坐标")
    return dict(class_id=class_id, name=name, confidence=confidence, xyxy=(x1, y1, x2, y2),
                contours=contours, geometry_status="contours" if contours else "box_only",
                class_status="model_prediction")


class ObjectFeed(LatestPerception):
    """复用最新槽的运行切换和终态清理，物体数据使用独立协议。"""
    def __init__(self, max_age_ms=300, clock_ns=time.monotonic_ns):
        super().__init__(max_age_ms, clock_ns)
        self._lock = threading.RLock()
        self._used_runs = set()
        self._next_track = 1

    def begin_run(self, run_id):
        with self._lock:
            if isinstance(run_id, str) and run_id in self._used_runs:
                raise ValueError("运行编号已使用")
            super().begin_run(run_id)
            self._used_runs.add(run_id)
            self._next_track = 1

    def finish(self, run_id, state, reason):
        if state not in TERMINAL:
            raise ValueError("无效终态")
        with self._lock:
            if run_id == self._run_id and self._state not in TERMINAL:
                self.lifecycle(state, reason, run_id)

    def _associate(self, current, previous):
        edges = [
            [i for i, old in enumerate(previous)
             if new["class_id"] == old["class_id"] and _iou(new["xyxy"], old["xyxy"]) >= MIN_IOU]
            for new in current
        ]
        previous_degree = [0] * len(previous)
        for choices in edges:
            for i in choices:
                previous_degree[i] += 1
        for new, choices in zip(current, edges):
            if len(choices) == 1 and previous_degree[choices[0]] == 1:
                old = previous[choices[0]]
                track_id, streak, association = old["track_id"], old["observations"] + 1, "matched"
            else:
                track_id, streak = self._next_track, 1
                self._next_track += 1
                association = "ambiguous" if choices else "new"
            new.update(track_id=track_id, observations=streak, association=association,
                       confirmation="confirmed" if streak >= CONFIRM_OBSERVATIONS else "tentative")

    def publish(self, run_id, frame_id, source_pts_s, image_hw, received_ns, candidates, *, selection):
        with self._lock:
            if self._run_id is None or run_id != self._run_id or self._state in TERMINAL:
                raise ValueError("拒绝非当前运行或已终止运行的观测")
            try:
                height, width = image_hw
                now = self._clock_ns()
                if (type(frame_id) is not int or frame_id <= self._last_frame_id
                        or any(type(n) is not int or n < 1 for n in image_hw)
                        or type(received_ns) is not int or not 0 <= received_ns <= now
                        or not isinstance(selection, dict)
                        or (source_pts_s is not None and not isfinite(source_pts_s))):
                    raise ValueError("帧号、尺寸或时间无效")
                current = [_candidate(item, height, width) for item in candidates]
                old = self._record
                previous = ()
                if old is not None:
                    if received_ns < old.received_ns:
                        raise ValueError("接收时间倒退")
                    if (source_pts_s is not None and old.source_pts_s is not None
                            and old.image_hw == (height, width)
                            and 0 < source_pts_s - old.source_pts_s <= MAX_SOURCE_GAP_S
                            and received_ns - old.received_ns <= self._max_age_ns
                            and old.completed_ns - old.received_ns <= self._max_age_ns
                            and now - received_ns <= self._max_age_ns):
                        previous = old.candidates
                self._associate(current, previous)
                metadata = deepcopy(selection)
                metadata["published_count"] = len(current)
                self._record = ObjectFrame(run_id, frame_id, (height, width), source_pts_s, received_ns,
                                           self._clock_ns(), metadata, tuple(current))
                self._last_frame_id = frame_id
                self._state, self._reason = "valid", "current_frame"
            except Exception:
                self.finish(run_id, "error", "invalid_publication")
                raise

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
            return ObjectSnapshot(available, state, reason, self._run_id,
                                  age_ns / 1e6 if age_ns is not None else None,
                                  deepcopy(frame) if available else None, run_state)

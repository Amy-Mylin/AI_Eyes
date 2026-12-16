"""把有效物体快照投影为大屏 v1 展示负载；完整轮廓留在感知侧。"""

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class SourceImage:
    run_id: str
    frame_id: int
    source_pts_s: float
    image_hw: tuple[int, int]
    jpeg: bytes


def _dominant_polygon(contours, width, height):
    """只取最大可见轮廓供展示，不能当作空间原始几何。"""
    rings = [np.asarray(ring, dtype=np.float32) for ring in contours if len(ring) >= 3]
    if not rings:
        return None
    ring = max(rings, key=lambda part: abs(cv2.contourArea(part)))
    if abs(cv2.contourArea(ring)) <= 0:
        return None
    perimeter = cv2.arcLength(ring, True)
    simplified = ring
    for ratio in (0.001, 0.002, 0.004, 0.008, 0.015, 0.03):
        simplified = cv2.approxPolyDP(ring, max(0.5, perimeter * ratio), True).reshape(-1, 2)
        if 3 <= len(simplified) <= 64:
            break
    if not 3 <= len(simplified) <= 64:
        return None
    return [[min(1.0, max(0.0, float(x) / width)),
             min(1.0, max(0.0, float(y) / height))] for x, y in simplified]


def build_display_v1(snapshot, source: SourceImage | None, *, session_id, task_id,
                     source_id, frame_seq, event_seq, display_allowed=False):
    """只接受仍有效且与原图同 run/frame/尺寸/源 PTS 的快照。"""
    if not snapshot.get("available") or not snapshot.get("frame"):
        raise ValueError("无有效感知快照，拒绝发送展示负载")
    deadline = snapshot.get("valid_until_monotonic_ns")
    if type(deadline) is not int or time.monotonic_ns() >= deadline:
        raise ValueError("感知快照已过客户端截止点")
    frame = snapshot["frame"]
    if (source is None or source.run_id != frame["run_id"]
            or source.frame_id != frame["frame_id"]
            or tuple(source.image_hw) != tuple(frame["image_hw"])
            or not math.isclose(source.source_pts_s, frame["source_pts_s"], abs_tol=0.001)):
        raise ValueError("原图与感知结果的 run/frame/尺寸/源 PTS 不匹配")
    if not display_allowed:
        raise ValueError("未取得该画面的展示授权")
    height, width = source.image_hw
    if not 0 < len(source.jpeg) <= 3_000_000 or not source.jpeg.startswith(b"\xff\xd8\xff"):
        raise ValueError("展示 JPEG 签名或大小无效")
    decoded = cv2.imdecode(np.frombuffer(source.jpeg, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape[:2] != (height, width):
        raise ValueError("展示图片解码尺寸不等于原图")
    if len(frame["candidates"]) > 50:
        raise ValueError("大屏 v1 最多展示 50 个候选")
    display_frame_id = f'{frame["run_id"]}_f{frame["frame_id"]}'
    at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    objects = []
    for candidate in frame["candidates"]:
        x1, y1, x2, y2 = candidate["xyxy"]
        item = dict(id=f'{frame["run_id"]}_o{candidate["track_id"]}',
                    label=candidate["name"],
                    kind="obstacle" if candidate["class_id"] in (821, 741) else "unknown",
                    box=[x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height])
        polygon = _dominant_polygon(candidate["contours"], width, height)
        if polygon is not None:
            item["polygon"] = polygon
        objects.append(item)
    common = dict(version=1, sessionId=session_id, sourceId=source_id, at=at)
    image_payload = dict(**common, seq=frame_seq, frameId=display_frame_id, taskId=task_id,
                         width=width, height=height, mimeType="image/jpeg",
                         dataBase64=base64.b64encode(source.jpeg).decode("ascii"),
                         displayAllowed=True)
    event_payload = dict(**common, seq=event_seq, type="perception",
                         data=dict(taskId=task_id, frameId=display_frame_id, objects=objects,
                                   severity="uncertain", summary="视觉候选回放；未做空间通行判断",
                                   evidence=["N06V02 开发录像模型候选", "无深度测距与通行结论"]))
    return dict(frame=image_payload, perception=event_payload)

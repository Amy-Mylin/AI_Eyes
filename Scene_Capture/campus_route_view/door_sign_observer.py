"""在本地画面中读取校园房号。输出是本帧的文字观察，位置和到达需要独立依据。"""
import argparse
import json
import math
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


ROOM = re.compile(r"[A-F][1-5][0-9]{2}")
MIN_SCORE = 0.97


def unknown(reason):
    return {"status": "unknown", "room_code": None, "reason": reason,
            "score": None, "box_px": None}


def classify_rows(rows):
    """只接受完整的楼栋和房号，同时出现多个号码时保留不确定性。"""
    candidates = {}
    for box, raw, score in rows:
        code = unicodedata.normalize("NFKC", raw).strip().upper()
        if not ROOM.fullmatch(code) or not math.isfinite(score):
            continue
        if code not in candidates or candidates[code][0] < score:
            candidates[code] = (float(score), box)
    if not candidates:
        return unknown("no_room_code")
    if len(candidates) > 1:
        return unknown("multiple_room_codes")
    code, (score, box) = next(iter(candidates.items()))
    if score < MIN_SCORE:
        return unknown("low_ocr_score")
    return {"status": "read", "room_code": code, "reason": "visible_text",
            "score": round(score, 4), "box_px": np.rint(box).astype(int).tolist()}


def feedback(observation, target):
    """按本帧读数回应具体目标，读到文字仍未确认身体在门前。"""
    target = unicodedata.normalize("NFKC", target).strip().upper()
    if not ROOM.fullmatch(target):
        raise ValueError("目标应为完整房号，例如 C102")
    code = observation.get("room_code")
    if observation.get("status") != "read" or not isinstance(code, str) or not ROOM.fullmatch(code):
        return "门牌没读清，当前位置还没确认。"
    if code == target:
        return f"读到 {code}。还没确认你在门口。"
    return f"读到 {code}。你要找的是 {target}。"


class DoorSignObserver:
    def __init__(self):
        self._ocr = RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1, use_cls=False)

    def observe(self, bgr):
        """输入 BGR 全帧。每次重新识字，画面失效后不会沿用上次读数。"""
        if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
                bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size):
            return unknown("invalid_frame")
        try:
            rows, _ = self._ocr(bgr, use_cls=False)
        except Exception:
            # 后端失败时，上层可以播报当前位置待确认。
            return unknown("ocr_error")
        return classify_rows(rows or [])


def read_video_frame(cap, time_s):
    if not math.isfinite(time_s) or time_s < 0:
        raise ValueError("原片时刻必须为非负有限秒数")
    if not cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000):
        raise ValueError(f"无法定位到原片 {time_s:g} 秒")
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"无法解码原片 {time_s:g} 秒")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path, help="已有本地照片或录像")
    parser.add_argument("--at", type=float, nargs="+", metavar="秒", help="录像内的取帧时刻")
    parser.add_argument("--target", metavar="房号", help="同时返回面对该目标的语音提示文本")
    args = parser.parse_args()
    if not args.media.is_file():
        parser.error("本地素材不存在")
    if args.target is not None and not ROOM.fullmatch(unicodedata.normalize("NFKC", args.target).strip().upper()):
        parser.error("目标应为完整房号，例如 C102")
    observer = DoorSignObserver()

    def observe_frame(frame):
        observation = observer.observe(frame)
        if args.target is not None:
            observation.update(spoken_text=feedback(observation, args.target), arrival_confirmed=False)
        return observation

    if args.at is None:
        blob = np.fromfile(args.media, dtype=np.uint8)
        image = cv2.imdecode(blob, cv2.IMREAD_COLOR) if blob.size else None
        if image is None:
            parser.error("照片无法解码；使用录像时请用 --at 指定取帧时刻")
        print(json.dumps(observe_frame(image), ensure_ascii=False))
        return
    video = cv2.VideoCapture(str(args.media))
    try:
        if not video.isOpened():
            parser.error("录像文件打开失败")
        for time_s in args.at:
            frame = read_video_frame(video, time_s)
            print(json.dumps({"time_s": time_s, "observation": observe_frame(frame)},
                             ensure_ascii=False))
    except ValueError as error:
        parser.error(str(error))
    finally:
        video.release()


if __name__ == "__main__":
    main()

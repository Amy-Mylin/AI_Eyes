"""用归档录像复验门牌观察；预期文字只在 OCR 完成后用来计分。"""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import cv2

from door_sign_observer import DoorSignObserver, MIN_SCORE, read_video_frame


ROOT = Path(__file__).resolve().parents[2]
VIDEOS = ROOT / "Big_idea/离线地图包/厦软全校底图-v0.1/教学楼素材/实拍视频"
GROUND = "C栋一楼经楼梯至D栋二楼.mp4"
FLOOR2 = "C栋二楼卫生间至C202走廊.mp4"
OTHER_TRIP = "D栋二楼经C202下至一楼.mp4"
MASKED_RECT = (220, 0, 840, 180)
CASES = [
    (GROUND, 0.5, "original", None),
    (GROUND, 17.5, "original", None),
    (GROUND, 21.0, "original", "C102"),
    (GROUND, 24.0, "original", None),
    (GROUND, 36.5, "original", "C102"),
    (GROUND, 36.5, "masked_plate", None),
    (GROUND, 36.5, "original", "C102"),
    (GROUND, 61.5, "original", "C103"),
    (GROUND, 85.0, "original", "C104"),
    (GROUND, 107.5, "original", "C105"),
    (GROUND, 129.0, "original", "C106"),
    (GROUND, 151.0, "original", "C107"),
    (FLOOR2, 39.5, "original", "C204"),
    (FLOOR2, 89.8, "original", "C203"),
    (FLOOR2, 167.6, "original", "C202"),
    (OTHER_TRIP, 154.0, "original", "C202"),
]


def apply_frame_condition(frame, condition):
    if condition == "original":
        return
    if condition != "masked_plate" or frame.shape[:2] != (544, 960):
        raise ValueError("原片或遮挡方式有变化，请先复核")
    left, top, right, bottom = MASKED_RECT
    frame[top:bottom, left:right] = 0


def scan_ground_clip(observer, video):
    """在固定时段逐秒抽一帧，保留出现读数的时刻，便于核对普通行走中的可读范围。"""
    readings = []
    for second in range(76):
        observation = observer.observe(read_video_frame(video, second))
        if observation["reason"] == "ocr_error":
            raise RuntimeError(f"逐秒复查的 OCR 后端出错：{second} 秒")
        if observation["room_code"]:
            readings.append({"time_s": second, **observation})
    return {"clip": GROUND, "start_s": 0, "end_s": 75, "stride_s": 1,
            "samples": 76, "read_samples": readings, "unknown_samples": 76 - len(readings)}


def verify(scan_ground=False):
    observer = DoorSignObserver()
    samples = []
    clips = {}
    ground_scan = None
    for name in dict.fromkeys(row[0] for row in CASES):
        path = VIDEOS / name
        with path.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
            clips[name] = digest.hexdigest()
        video = cv2.VideoCapture(str(path))
        try:
            for clip, time_s, condition, expected in CASES:
                if clip != name:
                    continue
                frame = read_video_frame(video, time_s)
                apply_frame_condition(frame, condition)
                observation = observer.observe(frame)
                read = observation["room_code"]
                if observation["reason"] == "ocr_error":
                    raise RuntimeError(f"OCR 后端运行失败：{name} {time_s}")
                if read == expected:
                    outcome = "correct_read" if read else "correct_unknown"
                else:
                    outcome = "wrong_read" if read else "miss"
                samples.append(dict(clip=name, time_s=time_s, condition=condition,
                                    expected_room=expected, observation=observation, outcome=outcome))
            if scan_ground and name == GROUND:
                ground_scan = scan_ground_clip(observer, video)
        finally:
            video.release()
    counts = {key: sum(s["outcome"] == key for s in samples)
              for key in ("correct_read", "correct_unknown", "miss", "wrong_read")}
    return {
        "scope": "开发电脑离线、已标原片时刻的房号文字检查。清晰到遮挡再恢复的三项使用同一机位。未做独立佩戴验收。",
        "reproduce_from_repo_root": "Scene_Capture/.venv-reconstruction/Scripts/python.exe Scene_Capture/campus_route_view/verify_door_sign_observer.py"
                                    + (" --scan-ground" if scan_ground else ""),
        "backend": {"rapidocr_onnxruntime": version("rapidocr-onnxruntime"),
                    "onnxruntime": version("onnxruntime"), "opencv": cv2.__version__,
                    "recognizer": "ch_PP-OCRv4_rec_infer.onnx", "min_score": MIN_SCORE},
        "masked_plate": "仅人工遮盖 36.5 秒原帧 x=220..839、y=0..179 的门牌区域。",
        "source_sha256": clips, "counts": counts, "samples": samples,
        **({"ground_scan": ground_scan} if scan_ground else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="将完整观察结果保存为 JSON")
    parser.add_argument("--scan-ground", action="store_true", help="同时逐秒抽查一楼录像前 76 秒")
    args = parser.parse_args()
    report = verify(scan_ground=args.scan_ground)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False))
    for sample in report["samples"]:
        if sample["outcome"] in {"miss", "wrong_read"}:
            print(sample["clip"], sample["time_s"], sample["expected_room"], sample["observation"])
    # 保留困难门牌的漏读记录。目标与相邻门、混淆楼层、移开镜头及遮挡是本轮必要检查。
    return int(any(s["outcome"] == "wrong_read" or
                   (s["expected_room"] in {"C102", "C103", "C202"} and s["outcome"] != "correct_read")
                   for s in report["samples"]))


if __name__ == "__main__":
    raise SystemExit(main())

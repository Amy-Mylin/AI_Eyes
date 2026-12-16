"""固定V005三椅短窗的PC文件回放，经现用ObjectFeed读取并保存全部候选。"""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
from object_feed_v1 import ObjectFeed
from object_video_v1 import to_candidates, check_read


CONTRACT = ROOT / "results/perception_v1_recognition/V005_multi_chair_replay_contract.json"
OUT = ROOT / "results/perception_v1_recognition/V005_multi_chair_replay"
SOURCE = ROOT / "data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_171015.mp4"
WEIGHT = ROOT / "models/yoloe_object_frontend_v1/yoloe-26n-seg-pf.pt"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(image, row):
    left = cv2.resize(image, (540, 960))
    right = left.copy()
    if row["consumer_available"]:
        for candidate in row["consumer_candidates"]:
            color = (30, 210, 240) if candidate["class_id"] == 821 else (60, 220, 100)
            for polygon in candidate["contours"]:
                points = np.asarray([[round(x * .5), round(y * .5)] for x, y in polygon], np.int32)
                if len(points) >= 3:
                    cv2.polylines(right, [points], True, color, 2)
            x1, y1, x2, y2 = candidate["xyxy"]
            cv2.rectangle(right, (round(x1 * .5), round(y1 * .5)), (round(x2 * .5), round(y2 * .5)), color, 1)
            cv2.putText(right, f'chair #{candidate["track_id"]} {candidate["confidence"]:.2f}',
                        (round(x1 * .5), max(20, round(y1 * .5) - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(right, f'chair #{candidate["track_id"]} {candidate["confidence"]:.2f}',
                        (round(x1 * .5), max(20, round(y1 * .5) - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .56, color, 2, cv2.LINE_AA)
    canvas = np.zeros((1020, 1080, 3), np.uint8)
    canvas[:60] = (30, 37, 43)
    canvas[60:, :540], canvas[60:, 540:] = left, right
    cv2.putText(canvas, f'V005 original | tick {row["tick"]:02d} {row["pts_s"]:.3f}s',
                (12, 38), cv2.FONT_HERSHEY_SIMPLEX, .66, (255, 255, 255), 2, cv2.LINE_AA)
    state = row["consumer_state"]
    cv2.putText(canvas, f'A ObjectFeed | {state} | {row["consumer_candidate_count"]} candidates',
                (553, 38), cv2.FONT_HERSHEY_SIMPLEX, .61, (255, 255, 255), 2, cv2.LINE_AA)
    if not row["consumer_available"]:
        cv2.putText(canvas, "no current candidate", (565, 92), cv2.FONT_HERSHEY_SIMPLEX, .62,
                    (20, 110, 255), 2, cv2.LINE_AA)
    return canvas


def main():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    timeline_path = ROOT / contract["timeline"]
    for path, expected in ((SOURCE, contract["source_sha256"]), (WEIGHT, contract["model"]["sha256"]),
                           (timeline_path, contract["timeline_sha256"])):
        if sha(path) != expected:
            raise RuntimeError(f"预冻结输入SHA不符：{path}")
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))["frames"]
    assert len(timeline) == 21 and timeline[0]["source_frame"] == 1616 and timeline[-1]["source_frame"] == 1730
    if OUT.exists():
        raise RuntimeError("本固定回放目录已存在，禁止重复前向")
    OUT.mkdir(parents=True)
    (OUT / "run_lock.json").write_text(json.dumps({"contract_sha256": sha(CONTRACT), "timeline_sha256": sha(timeline_path),
                                               "runner_sha256": sha(Path(__file__))}, indent=2), encoding="utf-8")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"))
    network = []
    def deny_network(*args, **kwargs):
        network.append("socket_operation")
        raise PermissionError("固定回放禁止网络")
    for name in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, name, deny_network)
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    sys.addaudithook(lambda event, args: deny_network() if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"} else None)

    import torch
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import BaseModel, YOLOEModel
    counters = {"setup_forwards": 0, "image_forwards": 0, "text_calls": 0, "jit_load_calls": 0}
    phase = ["setup"]
    original_forward = BaseModel.forward
    def counted(self, *args, **kwargs):
        key = f"{phase[0]}_forwards"
        counters[key] += 1
        if counters["setup_forwards"] > 0 or counters["image_forwards"] > 21:
            raise RuntimeError("超出固定前向预算")
        return original_forward(self, *args, **kwargs)
    BaseModel.forward = counted
    def deny_text(*args, **kwargs):
        counters["text_calls"] += 1
        raise RuntimeError("禁止文本编码")
    YOLOEModel.get_text_pe = deny_text
    def deny_jit(*args, **kwargs):
        counters["jit_load_calls"] += 1
        raise RuntimeError("禁止TorchScript文本模型")
    torch.jit.load = deny_jit
    status = {"completed": False, "contract_sha256": sha(CONTRACT), "source_sha256": sha(SOURCE),
              "weight_sha256": sha(WEIGHT), "training_steps": 0, "frames": []}
    cap, encoder = None, None
    feed = None
    try:
        model = YOLOE(str(WEIGHT))
        assert model.model.names[821] == "chair" and model.model.end2end is False
        predictor = SegmentationPredictor(overrides={**contract["parameters"], "task": "segment", "mode": "predict"})
        predictor.setup_model(model=model.model, verbose=False)
        predictor.done_warmup = True
        if predictor.model.end2end or predictor.model.fp16:
            raise RuntimeError("要求FP32外部NMS")
        assert counters["setup_forwards"] == 0
        feed = ObjectFeed(max_age_ms=300, clock_ns=time.monotonic_ns)
        run_id = "V005_three_chair_55_59_v1"
        feed.begin_run(run_id)
        cap = cv2.VideoCapture(str(SOURCE))
        if not cap.isOpened():
            raise RuntimeError("原片无法打开")
        movie = OUT / "three_chair_ObjectFeed_A.mp4"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1080x1020", "-r", "5", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        source_index = -1
        phase[0] = "image"
        with (OUT / "observations.jsonl").open("w", encoding="utf-8") as log:
            for tick, expected in enumerate(timeline):
                while source_index < expected["source_frame"]:
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError(f"源片在第{source_index}帧终止")
                    source_index += 1
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if abs(pts - expected["pts_s"]) > .003:
                    raise RuntimeError(f"源PTS与冻结值不符：{tick} {pts}")
                received_ns = time.monotonic_ns()
                start = time.perf_counter()
                prediction = predictor(source=image)[0]
                torch.cuda.synchronize(0)
                predict_ms = (time.perf_counter() - start) * 1000
                if counters["image_forwards"] != tick + 1:
                    raise RuntimeError("图像前向计数不等于采样帧数")
                candidates = to_candidates(prediction, image.shape[:2])
                feed.publish(run_id, source_index, pts, image.shape[:2], received_ns, candidates,
                             selection={"target": "three_visible_chairs", "method": "all_candidates",
                                        "classes": [821, 741], "conf": .25, "iou": .7,
                                        "raw_candidate_count": len(candidates)})
                view = feed.read()
                current = check_read(view, candidates, source_index, image.shape[:2]) if view.available else None
                if current is None and view.frame is not None:
                    raise RuntimeError("过期时仍可读取旧框")
                row = {"tick": tick, "source_frame": source_index, "pts_s": pts,
                       "producer_candidates": candidates, "producer_count": len(candidates),
                       "consumer_available": view.available, "consumer_state": view.state,
                       "consumer_reason": view.reason, "consumer_age_ms": view.age_ms,
                       "consumer_candidates": current.candidates if current else [],
                       "consumer_candidate_count": len(current.candidates) if current else 0,
                       "predict_ms": predict_ms}
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                status["frames"].append({"tick": tick, "pts_s": pts, "producer_count": len(candidates),
                                         "consumer_count": row["consumer_candidate_count"],
                                         "consumer_state": view.state, "predict_ms": predict_ms})
                encoder.stdin.write(draw(image, row).tobytes())
        feed.finish(run_id, "completed", "fixed_source_window_end")
        terminal = feed.read()
        status["terminal"] = {"available": terminal.available, "state": terminal.state, "reason": terminal.reason}
        if terminal.available or terminal.frame is not None:
            raise RuntimeError("结束后仍有可读旧框")
        status["completed"] = True
    finally:
        if cap is not None:
            cap.release()
        if encoder is not None:
            if encoder.stdin:
                encoder.stdin.close()
            stderr = encoder.stderr.read().decode(errors="replace") if encoder.stderr else ""
            code = encoder.wait()
            status["encoder"] = {"exit_code": code, "stderr_tail": stderr[-500:]}
            if code != 0:
                status["completed"] = False
        if feed is not None and not status["completed"]:
            feed.finish("V005_three_chair_55_59_v1", "error", "replay_failed")
        status["counters"] = counters
        status["network_attempts"] = network
        status["scope"] = "PC同组开发文件回放，三椅位置变化来自相机转向/接近；非实机或动态实体验收"
        (OUT / "execution.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": status["completed"], "counters": counters, "terminal": status.get("terminal"),
                      "counts": [f["producer_count"] for f in status["frames"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

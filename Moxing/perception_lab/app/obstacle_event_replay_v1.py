"""用固定开发片段检查障碍发现、观测中断和结果撤销。"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/obstacle_event_replay_v1"
SOURCE = ROOT / "data/xiamen_capture_incoming/development_next/phone_originals_20261106/VID_20261106_151107.mp4"
WEIGHT = ROOT / "models/yoloe_object_frontend_v1/yoloe-26n-seg-pf.pt"
FPS = 5
FIRST_TICK = 33
LAST_TICK = 119


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames():
    video = cv2.VideoCapture(str(SOURCE))
    tick = FIRST_TICK
    frame_index = -1
    try:
        while tick <= LAST_TICK:
            ok, frame = video.read()
            if not ok:
                raise RuntimeError("源片未覆盖约定时间窗")
            frame_index += 1
            pts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if pts < tick / FPS:
                continue
            if pts - tick / FPS > .05:
                raise RuntimeError("源帧时间戳超出采样容差")
            yield tick, frame_index, pts, frame
            tick += 1
    finally:
        video.release()


def inspect_source():
    OUT.mkdir(parents=True, exist_ok=True)
    sheets = {}
    timeline = []
    for tick, frame_index, pts, frame in frames():
        i = tick - FIRST_TICK
        page, j = divmod(i, 30)
        sheet = sheets.setdefault(page, Image.new("RGB", (1200, 6 * 151), "white"))
        x, y = j % 5 * 240, j // 5 * 151
        sheet.paste(Image.fromarray(cv2.resize(frame, (240, 135))[:, :, ::-1]), (x, y + 16))
        ImageDraw.Draw(sheet).text((x + 4, y), f"{tick}  {pts:.3f}s", fill="black")
        timeline.append({"tick": tick, "source_frame": frame_index, "pts": pts})
    for page, sheet in sheets.items():
        sheet.save(OUT / f"source_{page + 1}.jpg", quality=93)
    save_json("source_timeline.json", timeline)


def run():
    contract_path = OUT / "contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    for path, key in [(SOURCE, "source_sha256"), (WEIGHT, "weight_sha256"), (Path(__file__), "runner_sha256")]:
        if digest(path) != contract[key]:
            raise RuntimeError(f"固定文件校验失败：{path.name}")
    with (OUT / "run.lock").open("x", encoding="utf-8") as lock:
        lock.write(digest(contract_path))

    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"))

    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise PermissionError("离线回放禁止联网")

    sys.addaudithook(offline)
    import torch
    import ultralytics
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import YOLOEModel

    def reject_text(*args, **kwargs):
        raise RuntimeError("本次免提示词回放禁止加载或编码文本")

    YOLOEModel.get_text_pe = reject_text
    torch.jit.load = reject_text

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(2)
    model = YOLOE(str(WEIGHT))
    assert model.names[821] == "chair" and model.names[741] == "cardboard box"
    assert model.model.end2end is False
    predictor = SegmentationPredictor(overrides=dict(
        imgsz=960, quantize=32, device=0, batch=1, conf=.25, iou=.7, max_det=50,
        retina_masks=True, classes=[821, 741], rect=True, nms=True, agnostic_nms=True,
        augment=False, compile=False, save=False, verbose=False, task="segment", mode="predict",
    ))
    predictor.setup_model(model=model.model, verbose=False)
    predictor.done_warmup = True
    assert predictor.model.end2end is False and not predictor.model.fp16

    # 中文状态由字体绘制，源视频时间与墙钟耗时分别记录。
    from PIL import ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 23)
    movie = OUT / "obstacle_replay.mp4"
    encoder = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "960x590", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie),
    ], stdin=subprocess.PIPE)
    last_observed_tick = None
    rows = []
    sheets = {}
    try:
        for tick, frame_index, pts, frame in frames():
            start = time.perf_counter()
            output = predictor(source=frame)[0]
            inference_ms = (time.perf_counter() - start) * 1000
            boxes = output.boxes.data.cpu().numpy()
            chair_indices = [i for i, box in enumerate(boxes) if int(box[5]) == 821]
            chosen = max(chair_indices, key=lambda i: boxes[i, 4], default=None)
            if chosen is not None:
                state = "observed"
                last_observed_tick = tick
            elif last_observed_tick is None:
                state = "no_observation"
            elif tick - last_observed_tick < contract["withdraw_after_missing_samples"]:
                state = "miss"
            else:
                state = "withdrawn"
                last_observed_tick = None

            view = cv2.resize(frame, (960, 540))
            if chosen is not None:
                mask = output.masks.data[chosen].cpu().numpy().astype(np.uint8)
                mask = cv2.resize(mask, (960, 540), interpolation=cv2.INTER_NEAREST) != 0
                view[mask] = (view[mask] * .50 + np.array([250, 180, 25]) * .50).astype(np.uint8)
            h, w = frame.shape[:2]
            detections = [{"class_id": int(box[5]), "confidence": float(box[4]),
                           "xyxy_norm": (box[:4] / [w, h, w, h]).tolist()} for box in boxes]
            labels = {"observed": "观测到", "miss": "暂未检出", "withdrawn": "旧结果已撤销",
                      "no_observation": "当前无观测"}
            row = {"tick": tick, "source_frame": frame_index, "pts": pts, "state": state,
                   "chosen": chosen, "detections": detections, "predict_ms": inference_ms}
            rows.append(row)
            canvas = Image.new("RGB", (960, 590), (20, 26, 34))
            canvas.paste(Image.fromarray(view[:, :, ::-1]), (0, 50))
            ImageDraw.Draw(canvas).text((14, 8), f"原片 {pts:06.3f}s   |   {labels[state]}   |   离线视觉回放",
                                       font=font, fill="white")
            encoder.stdin.write(canvas.tobytes())
            page, j = divmod(tick - FIRST_TICK, 30)
            sheet = sheets.setdefault(page, Image.new("RGB", (1200, 6 * 151), "white"))
            x, y = j % 5 * 240, j // 5 * 151
            sheet.paste(Image.fromarray(cv2.resize(view, (240, 135))[:, :, ::-1]), (x, y + 16))
            ImageDraw.Draw(sheet).text((x + 4, y), f"{tick}  {pts:.3f}s  {state}", fill="black")
            if tick in contract["key_ticks"] or state == "withdrawn":
                canvas.save(OUT / f"result_{tick:03d}.jpg", quality=91)
            with (OUT / "observations.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        encoder.stdin.close()
        encoding_status = encoder.wait()
    if encoding_status:
        raise RuntimeError(f"视频编码失败，退出码 {encoding_status}")
    assert len(rows) == LAST_TICK - FIRST_TICK + 1
    for page, sheet in sheets.items():
        sheet.save(OUT / f"predictions_{page + 1}.jpg", quality=93)
    save_json("execution.json", {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                                "ultralytics": ultralytics.__version__, "frames": len(rows),
                                "source_hz_nominal": FPS, "contract_sha256": digest(contract_path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inspect", "run"])
    if parser.parse_args().action == "inspect":
        inspect_source()
    else:
        run()

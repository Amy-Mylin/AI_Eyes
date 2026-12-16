"""固定另一条开发原片，真实推理后经 ObjectFeed 供消费者逐帧读取并成片。"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from object_feed_v1 import ObjectFeed


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/object_feed_video_v1"
CONTRACT = OUT / "contract.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sampled_frames(source, first_tick, last_tick, fps):
    """顺序解码，以实际解码时间轴选最先到达各采样时刻的源帧。"""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"原片无法打开：{source}")
    tick = first_tick
    source_index = -1
    try:
        while tick <= last_tick:
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"原片提前结束，尚缺 tick {tick}")
            source_index += 1
            pts_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if pts_s < tick / fps:
                continue
            if pts_s - tick / fps > 0.05:
                raise RuntimeError(f"源时间戳偏离采样点：tick={tick}, pts={pts_s:.6f}")
            yield tick, source_index, pts_s, image
            tick += 1
    finally:
        capture.release()


def to_candidates(result, image_hw):
    height, width = image_hw
    boxes = result.boxes.data.cpu().numpy()
    if len(boxes) and result.masks is None:
        raise RuntimeError("预测有框但没有实例掩膜")
    masks = result.masks.data.cpu().numpy() if result.masks is not None else []
    if len(boxes) != len(masks):
        raise RuntimeError("框与掩膜数量不一致")
    candidates = []
    for box, mask in zip(boxes, masks):
        class_id = int(box[5])
        if class_id not in (821, 741):
            raise RuntimeError(f"出现未约定类别 {class_id}")
        mask = mask.astype(np.uint8)
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        # RETR_LIST 保留多个轮廓及内环；坐标仍属原片像素空间。
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        polygons = [part[:, 0, :].astype(int).tolist() for part in contours if len(part) >= 3]
        candidates.append({
            "class_id": class_id,
            "name": "chair" if class_id == 821 else "cardboard box",
            "confidence": float(box[4]),
            "xyxy": [float(v) for v in box[:4]],
            "contours": polygons,
        })
    return candidates


def check_read(view, sent, frame_id, image_hw):
    """真实消费者检查完整候选及轮廓，防止仅在生产侧有结果。"""
    if not view.available or view.frame is None:
        raise RuntimeError(f"消费者未读到第 {frame_id} 帧：{view.state}/{view.reason}")
    frame = view.frame
    if frame.frame_id != frame_id or tuple(frame.image_hw) != tuple(image_hw):
        raise RuntimeError("消费者读取的帧号或原图尺寸不一致")
    if len(frame.candidates) != len(sent):
        raise RuntimeError("消费者候选数量与生产端不一致")
    height, width = image_hw
    for index, (received, original) in enumerate(zip(frame.candidates, sent)):
        for key in ("class_id", "name", "confidence", "xyxy", "contours"):
            if key not in received:
                raise RuntimeError(f"候选 {index} 缺少 {key}")
        if received["class_id"] != original["class_id"] or list(received["xyxy"]) != original["xyxy"]:
            raise RuntimeError(f"候选 {index} 类别或原图位置在读取时改变")
        read_contours = [[list(point) for point in ring] for ring in received["contours"]]
        if read_contours != original["contours"]:
            raise RuntimeError(f"候选 {index} 轮廓在读取时改变")
        if received["track_id"] is None or received["association"] not in ("new", "matched", "ambiguous"):
            raise RuntimeError(f"候选 {index} 缺少关联结果")
        if received["confirmation"] not in ("tentative", "confirmed") or received["class_status"] != "model_prediction":
            raise RuntimeError(f"候选 {index} 确认状态不完整")
        x1, y1, x2, y2 = received["xyxy"]
        if not (0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height):
            raise RuntimeError(f"候选 {index} 框越过源图")
        for polygon in received["contours"]:
            if len(polygon) < 3 or any(len(point) != 2 or not (0 <= point[0] < width and 0 <= point[1] < height) for point in polygon):
                raise RuntimeError(f"候选 {index} 轮廓越过源图")
    return frame


def draw_consumer_frame(image, frame, pts_s):
    width, height = 960, 540
    canvas = cv2.resize(image, (width, height))
    src_height, src_width = frame.image_hw
    sx, sy = width / src_width, height / src_height
    for candidate in frame.candidates:
        color = (20, 210, 240) if candidate["class_id"] == 821 else (40, 230, 70)
        if candidate["association"] == "ambiguous":
            color = (20, 80, 250)
        for polygon in candidate["contours"]:
            contour = np.array([[round(x * sx), round(y * sy)] for x, y in polygon], dtype=np.int32)
            cv2.polylines(canvas, [contour], True, color, 2)
        x1, y1, _, _ = candidate["xyxy"]
        label = f'{candidate["name"]} #{candidate["track_id"]} {candidate["confirmation"]} {candidate["confidence"]:.2f}'
        cv2.putText(canvas, label, (int(x1 * sx), max(18, int(y1 * sy) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    banner = np.full((50, width, 3), (25, 30, 38), dtype=np.uint8)
    cv2.putText(banner, f'N06V02 source {pts_s:.3f}s | ObjectFeed consumer | candidates {len(frame.candidates)}',
                (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .63, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([banner, canvas])


def draw_unavailable(image, pts_s, state, reason):
    """过期帧只显示源画面与失效状态，不复活生产端候选。"""
    canvas = cv2.resize(image, (960, 540))
    banner = np.full((50, 960, 3), (25, 30, 38), dtype=np.uint8)
    label = f'N06V02 source {pts_s:.3f}s | ObjectFeed {state}: {reason}'[:110]
    cv2.putText(banner, label, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (40, 120, 255), 1, cv2.LINE_AA)
    return np.concatenate([banner, canvas])


def run(out):
    if out.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖证据：{out}")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    source = ROOT / contract["source"]
    weight = ROOT / contract["weight"]
    for path, key in ((source, "source_sha256"), (weight, "weight_sha256")):
        if sha256(path) != contract[key]:
            raise RuntimeError(f"固定输入摘要不符：{path}")
    if not (ROOT / contract["model_asset_receipt"]).is_file():
        raise RuntimeError("模型来源记录缺失")
    out.mkdir(parents=True)
    save_json(out / "contract.json", contract)
    first_tick, last_tick = contract["tick_window_inclusive"]
    fps = contract["fps"]

    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"))

    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise PermissionError("本次离线视频推理禁止联网")

    sys.addaudithook(offline)
    import torch
    import ultralytics
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import YOLOEModel

    def reject_text(*args, **kwargs):
        raise RuntimeError("免提示词模式禁止加载文本编码器")

    YOLOEModel.get_text_pe = reject_text
    torch.jit.load = reject_text
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(2)
    model = YOLOE(str(weight))
    if model.names[821] != "chair" or model.names[741] != "cardboard box" or model.model.end2end:
        raise RuntimeError("固定模型类别或后处理属性不符")
    predictor = SegmentationPredictor(overrides=dict(
        imgsz=960, quantize=32, device=0, batch=1, conf=.25, iou=.7, max_det=50,
        retina_masks=True, classes=[821, 741], rect=True, nms=True, agnostic_nms=True,
        augment=False, compile=False, save=False, verbose=False, task="segment", mode="predict",
    ))
    predictor.setup_model(model=model.model, verbose=False)
    predictor.done_warmup = True
    if predictor.model.end2end or predictor.model.fp16:
        raise RuntimeError("本次需 FP32、外部 NMS")

    feed = ObjectFeed(max_age_ms=300, clock_ns=time.monotonic_ns)
    run_id = f"N06V02_object_video_v1_{uuid.uuid4().hex[:8]}"
    feed.begin_run(run_id)
    writer = None
    rows = []
    status = "error"
    reason = "unexpected_error"
    started = time.perf_counter()
    try:
        writer = cv2.VideoWriter(str(out / "object_feed_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 590))
        if not writer.isOpened():
            raise RuntimeError("MP4 编码器无法打开")
        with (out / "observations.jsonl").open("w", encoding="utf-8") as log:
            for tick, source_index, pts_s, image in sampled_frames(source, first_tick, last_tick, fps):
                received_ns = time.monotonic_ns()
                t0 = time.perf_counter()
                prediction = predictor(source=image)[0]
                torch.cuda.synchronize(0)
                predict_ms = (time.perf_counter() - t0) * 1000
                candidates = to_candidates(prediction, image.shape[:2])
                chair_indices = [i for i, c in enumerate(candidates) if c["class_id"] == 821]
                selected_index = max(chair_indices, key=lambda i: candidates[i]["confidence"], default=None)
                selection = {"target": "chair carrying cartons", "candidate_index": selected_index,
                             "method": "highest_confidence_chair_candidate",
                             "classes": [821, 741], "conf": .25, "iou": .7, "max_det": 50,
                             "raw_candidate_count": len(candidates), "published_candidate_count": len(candidates)}
                feed.publish(run_id, source_index, pts_s, image.shape[:2], received_ns,
                             candidates, selection=selection)
                view = feed.read()
                frame = check_read(view, candidates, source_index, image.shape[:2]) if view.available else None
                if frame is None and view.frame is not None:
                    raise RuntimeError("无效状态仍保留可读取的旧帧")
                writer.write(draw_consumer_frame(image, frame, pts_s) if frame is not None
                             else draw_unavailable(image, pts_s, view.state, view.reason))
                row = {"tick": tick, "source_frame": source_index, "source_pts_s": pts_s,
                       "published_candidate_count": len(candidates),
                       "consumer_available": view.available, "consumer_state": view.state,
                       "consumer_reason": view.reason,
                       "candidate_count": len(frame.candidates) if frame is not None else 0,
                       "candidates": frame.candidates if frame is not None else [],
                       "selection": frame.selection if frame is not None else None,
                       "received_ns": received_ns,
                       "completed_ns": frame.completed_ns if frame is not None else None,
                       "consumer_age_ms": view.age_ms,
                       "predict_ms": predict_ms}
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
        if len(rows) != last_tick - first_tick + 1:
            raise RuntimeError("采样帧数不符")
        status, reason = "completed", "source_window_eof"
    except KeyboardInterrupt:
        status, reason = "stopped", "keyboard_interrupt"
        raise
    except BaseException as exc:
        status, reason = "error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # 终态先清除可用帧，再等待视频编码器完成收尾。
        feed.finish(run_id, status, reason)
        final = feed.read()
        if final.available or final.frame is not None:
            raise RuntimeError("终态后仍可读取旧结果")
        if writer is not None:
            writer.release()
        elapsed = time.perf_counter() - started
        summary = {"run_id": run_id, "state": status, "reason": reason,
                   "terminal_available": final.available, "terminal_state": final.state,
                   "frames": len(rows), "source_id": contract["source_id"],
                   "source_sha256": contract["source_sha256"], "weight_sha256": contract["weight_sha256"],
                   "contract_sha256": sha256(CONTRACT), "runner_sha256": sha256(Path(__file__)),
                   "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                   "device": torch.cuda.get_device_name(0), "elapsed_wall_s": elapsed,
                   "throughput_fps_with_encoding": len(rows) / elapsed if elapsed else None,
                   "predict_ms_median": statistics.median(r["predict_ms"] for r in rows) if rows else None,
                   "predict_ms_max": max((r["predict_ms"] for r in rows), default=None),
                   "predict_ms_first": rows[0]["predict_ms"] if rows else None}
        save_json(out / "execution.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="新结果目录；存在时拒绝覆盖")
    args = parser.parse_args()
    output = Path(args.out)
    run(output if output.is_absolute() else ROOT / output)

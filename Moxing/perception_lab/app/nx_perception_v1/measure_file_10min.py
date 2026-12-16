"""用户启动的 NX 离线文件循环计时；不打开相机，不产生通行结论。"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path("/home/mylin/Downloads/peizhi/perception_v1/runtime.json")
sys.path.insert(0, str(ROOT / "app"))
from object_feed_v1 import ObjectFeed
from object_video_v1 import to_candidates


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def module_path(relative):
    """运行配置只允许引用当前感知模块内的相对路径。"""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"配置路径越出感知目录：{relative}")
    return ROOT / path


def load_config():
    path = Path(os.environ.get("PERCEPTION_V1_CONFIG", str(DEFAULT_CONFIG)))
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") != "nx-object-file-v1":
        raise ValueError("盒端运行配置版本不符")
    if config.get("class_names") != {"821": "chair", "741": "cardboard box"}:
        raise ValueError("类别名称与当前转换接口不一致")
    if config["predictor"]["classes"] != [821, 741] or not config["predictor"]["fp32"]:
        raise ValueError("当前转换接口要求固定两类和 FP32")
    if config.get("source_orientation_meta_deg") != 180:
        raise ValueError("固定原片旋转元数据合同不符")
    return path, config


def read_memory():
    """低频读取进程与系统内存，不依赖额外监控包。"""
    values = {}
    for path, keys in ((Path("/proc/self/status"), {"VmRSS", "VmHWM"}),
                       (Path("/proc/meminfo"), {"MemAvailable"})):
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, tail = line.partition(":")
            if name in keys:
                values[name + "_mib"] = int(tail.strip().split()[0]) / 1024
    return values


def frames_from_file(source, sample_hz, expected_orientation_deg=None):
    """循环原片，保留每轮原始媒体时间；回绕时接口会切断旧关联。"""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"无法解码原片：{source}")
    # 两端默认值不同，显式启用视频元数据中的 180° 显示方向。
    orientation_meta = capture.get(cv2.CAP_PROP_ORIENTATION_META)
    if expected_orientation_deg is not None and abs(orientation_meta - expected_orientation_deg) > 0.1:
        capture.release()
        raise RuntimeError(f"固定原片旋转元数据意外变化：{orientation_meta}")
    # OpenCV 在 0°/90°/180°/270° 均由元数据自动处理，禁止额外手动旋转。
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if capture.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 1:
        capture.release()
        raise RuntimeError("当前 OpenCV 无法按视频旋转元数据自动调整方向")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    source_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if source_fps < sample_hz or source_count <= 0:
        capture.release()
        raise RuntimeError("原片帧率或帧数不足以做 15Hz 采样")
    cycle = 0
    sample_tick = 0
    frame_id = 0
    try:
        while True:
            # 跳过帧只解码，不恢复和旋转完整 BGR；选中帧才取像素。
            ok = capture.grab()
            if not ok:
                cycle += 1
                sample_tick = 0
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok = capture.grab()
                if not ok:
                    raise RuntimeError("原片循环重开失败")
            pts_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if pts_s + 0.001 < sample_tick / sample_hz:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise RuntimeError("选中帧恢复失败")
            yield frame_id, cycle, pts_s, image
            sample_tick += 1
            frame_id += 1
    finally:
        capture.release()


def make_predictor(weight, config):
    cache = config["cache"]
    paths = {key: module_path(cache[key]) for key in
             ("ultralytics", "torch", "xdg", "matplotlib", "huggingface")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(paths["ultralytics"]),
                      TORCH_HOME=str(paths["torch"]), XDG_CACHE_HOME=str(paths["xdg"]),
                      MPLCONFIGDIR=str(paths["matplotlib"]), HF_HOME=str(paths["huggingface"]))
    import torch
    import ultralytics
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.nn.tasks import YOLOEModel

    if not torch.cuda.is_available():
        raise RuntimeError("GPU PyTorch 不可用，不改用 CPU 冒充盒端验证")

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
    if (model.names[821] != config["class_names"]["821"]
            or model.names[741] != config["class_names"]["741"] or model.model.end2end):
        raise RuntimeError("模型类别或后处理属性与盒端配置不符")
    settings = config["predictor"]
    predictor = SegmentationPredictor(overrides=dict(
        imgsz=settings["imgsz"], quantize=32, device=0, batch=1,
        conf=settings["conf"], iou=settings["iou"], max_det=settings["max_det"],
        retina_masks=settings["retina_masks"], classes=settings["classes"],
        rect=True, nms=True, agnostic_nms=True,
        augment=False, compile=False, save=False, verbose=False, task="segment", mode="predict",
    ))
    predictor.setup_model(model=model.model, verbose=False)
    predictor.done_warmup = True
    if predictor.model.end2end or predictor.model.fp16:
        raise RuntimeError("本轮要求 FP32 和外部 NMS")
    return predictor, torch, ultralytics


def run(out, duration_s, sample_hz, serve_loopback=False, compact=False,
        threaded_latest=False, mixed_fp16=False, fast_snapshot_clone=False,
        stage_trace=False):
    if out.exists():
        raise FileExistsError(f"拒绝覆盖现有结果：{out}")
    if mixed_fp16 and not compact:
        raise ValueError("混合FP16只在已核紧凑FP32分支上测试")
    config_path, config = load_config()
    source = module_path(config["source"])
    weight = module_path(config["weight"])
    if sha256(source) != config["source_sha256"] or sha256(weight) != config["weight_sha256"]:
        raise RuntimeError("原片或权重摘要与盒端运行配置不符")
    out.mkdir(parents=True)
    started_ns = time.monotonic_ns()
    save_json(out / "startup.json", {"state": "starting", "started_ns": started_ns,
                                      "candidate_mode": "compact_fp32" if compact else "native_fp32",
                                      "precision_mode": "backbone_fp16_head_fp32" if mixed_fp16 else "fp32",
                                      "snapshot_clone_mode": "immutable_contours_fast" if fast_snapshot_clone else "deepcopy",
                                      "stage_trace": stage_trace,
                                      "source_mode": "threaded_latest" if threaded_latest else "serial",
                                      "source_sha256": config["source_sha256"],
                                      "weight_sha256": config["weight_sha256"],
                                      "config_path": str(config_path),
                                      "runtime_config_sha256": sha256(config_path),
                                      "runner_sha256": sha256(Path(__file__))})
    predictor = None
    compact_originals = None
    compact_counters = None
    compact_names = None
    mixed_hook = None
    gc_callback = None
    gc_events = []
    gc_starts = {}
    stage_ms = {}
    previous_log_write_ms = None
    feed = None
    server = None
    torch = None
    source_frames = None
    latest_source = None
    rows = []
    dropped_schedule = 0
    ready_ns = None
    first_nonempty_ns = None
    next_memory_ns = 0
    state = "error"
    reason = "unexpected_error"
    run_id = f"nx_file_10min_{uuid.uuid4().hex[:8]}"
    try:
        if fast_snapshot_clone:
            from fast_object_feed_v1 import FastObjectFeed
            feed_type = FastObjectFeed
        else:
            feed_type = ObjectFeed
        feed = feed_type(max_age_ms=config["max_age_ms"], clock_ns=time.monotonic_ns)
        if serve_loopback:
            from perception_v1_transport.transport import SnapshotServer
            server = SnapshotServer(feed)
            server.begin_run(run_id)
            host, port = server.address
            save_json(out / "loopback.json", {"host": host, "port": port,
                                               "run_id": run_id, "state": "starting"})
        else:
            feed.begin_run(run_id)
        predictor, torch, ultralytics = make_predictor(weight, config)
        if compact:
            sys.path.insert(0, str(ROOT / "app"))
            from pf_target_first_probe import TARGETS, patch_lrpc, restore_original_ids
            if config["predictor"]["conf"] != 0.25 or tuple(config["predictor"]["classes"]) != (821, 741):
                raise RuntimeError("紧凑候选要求固定阈值0.25及原类ID")
            compact_counters = []
            compact_originals = patch_lrpc(predictor.model.model, compact_counters)
            compact_names = predictor.model.names
            full_names = predictor.model.model.names
            predictor.model.names = {0: full_names[TARGETS[0]], 1: full_names[TARGETS[1]]}
            predictor.args.classes = [0, 1]
        if mixed_fp16:
            layers = predictor.model.model.model
            for layer in layers[:-1]:
                layer.half()

            def head_fp32(_module, inputs):
                return ([item.float() for item in inputs[0]],)

            mixed_hook = layers[-1].register_forward_pre_hook(head_fp32)
            predictor.model.fp16 = True
        if stage_trace:
            main_thread_id = threading.get_ident()

            def on_gc(phase, _info):
                ident = threading.get_ident()
                now = time.monotonic_ns()
                if phase == "start":
                    gc_starts[ident] = now
                elif phase == "stop" and ident in gc_starts:
                    gc_events.append((ident, now, (now - gc_starts.pop(ident)) / 1e6))

            gc_callback = on_gc
            gc.callbacks.append(gc_callback)
            for stage_name in ("preprocess", "inference", "postprocess"):
                original_stage = getattr(predictor, stage_name)

                def timed_stage(*args, _name=stage_name, _original=original_stage, **kwargs):
                    torch.cuda.synchronize(0)
                    stage_start = time.monotonic_ns()
                    value = _original(*args, **kwargs)
                    torch.cuda.synchronize(0)
                    stage_ms[_name] = (time.monotonic_ns() - stage_start) / 1e6
                    return value

                setattr(predictor, stage_name, timed_stage)
        if threaded_latest:
            from latest_file_source import LatestFileSource
            latest_source = LatestFileSource(
                lambda: frames_from_file(source, sample_hz, config["source_orientation_meta_deg"]),
                sample_hz)
            latest_source.start()
        else:
            source_frames = frames_from_file(source, sample_hz, config["source_orientation_meta_deg"])
        period_ns = round(1e9 / sample_hz)
        schedule_start_ns = time.monotonic_ns()
        tick = 0
        with (out / "frames.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            while True:
                now_ns = time.monotonic_ns()
                if ready_ns is not None and now_ns - ready_ns >= duration_s * 1e9:
                    break
                if threaded_latest:
                    take_start_ns = time.monotonic_ns()
                    packet, dropped_schedule = latest_source.take()
                    take_wait_ms = (time.monotonic_ns() - take_start_ns) / 1e6
                    if packet is None:
                        continue
                    frame_id, cycle, pts_s, image, received_ns, target_ns = packet
                    source_queue_wait_ms = (time.monotonic_ns() - received_ns) / 1e6
                else:
                    target_ns = schedule_start_ns + tick * period_ns
                    if now_ns < target_ns:
                        time.sleep((target_ns - now_ns) / 1e9)
                        now_ns = time.monotonic_ns()
                    missed = max(0, (now_ns - target_ns) // period_ns)
                    for _ in range(missed):
                        next(source_frames)
                    dropped_schedule += missed
                    tick += missed
                    target_ns = schedule_start_ns + tick * period_ns
                    frame_id, cycle, pts_s, image = next(source_frames)
                    received_ns = time.monotonic_ns()
                    source_queue_wait_ms = None
                    take_wait_ms = None
                gc_index = len(gc_events) if stage_trace else 0
                if stage_trace:
                    stage_ms.clear()
                if compact_counters is not None:
                    compact_counters.clear()
                predictor_start_ns = time.monotonic_ns()
                prediction = predictor(source=image)[0]
                torch.cuda.synchronize(0)
                predictor_total_ms = (time.monotonic_ns() - predictor_start_ns) / 1e6
                if compact:
                    prediction = restore_original_ids(prediction, full_names)
                    if len(compact_counters) != 3:
                        raise RuntimeError("紧凑候选未执行三个 LRPC 层")
                contour_start_ns = time.monotonic_ns()
                candidates = to_candidates(prediction, image.shape[:2])
                contour_ms = (time.monotonic_ns() - contour_start_ns) / 1e6
                publish_start_ns = time.monotonic_ns()
                feed.publish(run_id, frame_id, pts_s, image.shape[:2], received_ns,
                             candidates, selection={"source": "15hz_file_loop",
                                                    "candidate_count": len(candidates)})
                published_ns = time.monotonic_ns()
                publish_ms = (published_ns - publish_start_ns) / 1e6
                read_start_ns = time.monotonic_ns()
                view = feed.read()
                read_ms = (time.monotonic_ns() - read_start_ns) / 1e6
                if view.available and (view.frame is None or view.frame.frame_id != frame_id):
                    raise RuntimeError("读取端帧号与本次发布不一致")
                if not view.available and view.frame is not None:
                    raise RuntimeError("不可用状态仍保留旧帧")
                if ready_ns is None and view.available:
                    ready_ns = time.monotonic_ns()
                    save_json(out / "ready.json", {"state": "ready", "ready_ns": ready_ns,
                                                   "startup_to_ready_ms": (ready_ns - started_ns) / 1e6,
                                                   "first_valid_frame_id": frame_id,
                                                   "gpu": torch.cuda.get_device_name(0),
                                                   "torch": torch.__version__,
                                                   "ultralytics": ultralytics.__version__})
                if first_nonempty_ns is None and view.available and view.frame.candidates:
                    first_nonempty_ns = time.monotonic_ns()
                    save_json(out / "first_nonempty.json", {
                        "first_nonempty_ns": first_nonempty_ns, "frame_id": frame_id,
                        "since_ready_ms": (first_nonempty_ns - ready_ns) / 1e6})
                memory = None
                if published_ns >= next_memory_ns:
                    memory = read_memory()
                    next_memory_ns = published_ns + 1_000_000_000
                row = {"frame_id": frame_id, "source_cycle": cycle, "source_pts_s": pts_s,
                       "received_ns": received_ns,
                       "published_ns": published_ns,
                       "receive_to_publish_ms": (published_ns - received_ns) / 1e6,
                       "schedule_late_ms": max(0, (received_ns - target_ns) / 1e6),
                       "dropped_schedule_total": dropped_schedule,
                       "source_queue_wait_ms": source_queue_wait_ms,
                       "read_available": view.available, "read_state": view.state,
                       "read_reason": view.reason, "read_age_ms": view.age_ms,
                       "candidate_count": len(view.frame.candidates) if view.frame is not None else 0,
                       "compact_lrpc": list(compact_counters) if compact_counters is not None else None,
                       "gpu_allocated_mib": torch.cuda.memory_allocated(0) / 1048576,
                       "gpu_reserved_mib": torch.cuda.memory_reserved(0) / 1048576,
                       "memory_sample": memory}
                if stage_trace:
                    main_gc = [event for event in gc_events[gc_index:]
                               if event[0] == main_thread_id]
                    row["stage_trace"] = {
                        "take_wait_ms": take_wait_ms,
                        "source_queue_wait_ms": source_queue_wait_ms,
                        "preprocess_ms": stage_ms.get("preprocess"),
                        "inference_ms": stage_ms.get("inference"),
                        "postprocess_ms": stage_ms.get("postprocess"),
                        "predictor_total_ms": predictor_total_ms,
                        "contour_ms": contour_ms,
                        "publish_ms": publish_ms,
                        "read_ms": read_ms,
                        "gc_count": len(main_gc),
                        "gc_ms": sum(event[2] for event in main_gc),
                        "previous_log_write_ms": previous_log_write_ms,
                    }
                log_start_ns = time.monotonic_ns()
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                previous_log_write_ms = (time.monotonic_ns() - log_start_ns) / 1e6
                rows.append(row)
                if not threaded_latest:
                    tick += 1
                if ready_ns is None and time.monotonic_ns() - started_ns > 30e9:
                    raise RuntimeError("30 秒内没有首个有效观测")
        state, reason = "completed", "duration_reached"
    except KeyboardInterrupt:
        state, reason = "stopped", "keyboard_interrupt"
        raise
    except BaseException as exc:
        state, reason = "error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if gc_callback is not None:
            gc.callbacks.remove(gc_callback)
        if feed is not None:
            feed.finish(run_id, state, reason)
            terminal = feed.read()
            terminal_clear = not terminal.available and terminal.frame is None
        else:
            terminal_clear = True
        if server is not None:
            server.close()
        if compact_originals is not None:
            for layer, forward in compact_originals:
                layer.forward = forward
            predictor.model.names = compact_names
            predictor.args.classes = [821, 741]
        if mixed_hook is not None:
            mixed_hook.remove()
            for layer in predictor.model.model.model[:-1]:
                layer.float()
            predictor.model.fp16 = False
        if source_frames is not None:
            source_frames.close()
        if latest_source is not None:
            latest_source.stop()
            dropped_schedule = latest_source.dropped
        valid = [r for r in rows if r["read_available"] and ready_ns is not None
                 and r["received_ns"] >= ready_ns]
        nonempty = [r for r in valid if r["candidate_count"] > 0]
        process_ms = [r["receive_to_publish_ms"] for r in rows if ready_ns is not None
                      and r["received_ns"] >= ready_ns]
        measured_s = ((time.monotonic_ns() - ready_ns) / 1e9) if ready_ns else 0
        full_seconds = int(measured_s)
        per_second = [sum(1 for r in valid if ready_ns + second * 1e9 <= r["published_ns"]
                          < ready_ns + (second + 1) * 1e9) for second in range(full_seconds)]
        save_json(out / "summary.json", {
            "state": state, "reason": reason, "run_id": run_id,
            "source_type": "looped_fixed_file", "sample_hz": sample_hz,
            "source_mode": "threaded_latest" if threaded_latest else "serial",
            "requested_duration_s": duration_s, "measured_after_ready_s": measured_s,
            "processed_frames": len(rows), "valid_unique_frames_after_ready": len(valid),
            "valid_unique_fps_after_ready": len(valid) / measured_s if measured_s else None,
            "valid_unique_frames_per_full_second": per_second,
            "full_seconds_below_10_valid_updates": sum(n < 10 for n in per_second),
            "nonempty_valid_frames_after_ready": len(nonempty),
            "empty_valid_frames_after_ready": len(valid) - len(nonempty),
            "first_nonempty_seen": first_nonempty_ns is not None,
            "first_nonempty_after_ready_ms": ((first_nonempty_ns - ready_ns) / 1e6
                                                if first_nonempty_ns is not None and ready_ns is not None else None),
            "stale_or_invalid_frames": sum(not r["read_available"] for r in rows),
            "receive_to_publish_p95_ms": float(np.percentile(process_ms, 95)) if process_ms else None,
            "dropped_schedule_frames": int(dropped_schedule),
            "dropped_after_last_processed": int(dropped_schedule - rows[-1]["dropped_schedule_total"])
            if rows and threaded_latest else 0,
            "maximum_schedule_late_ms": max((r["schedule_late_ms"] for r in rows), default=None),
            "gpu_max_allocated_mib": torch.cuda.max_memory_allocated(0) / 1048576 if torch else None,
            "gpu_max_reserved_mib": torch.cuda.max_memory_reserved(0) / 1048576 if torch else None,
            "process_vm_hwm_mib": max((r["memory_sample"].get("VmHWM_mib", 0)
                                       for r in rows if r["memory_sample"]), default=None),
            "minimum_system_mem_available_mib": min((r["memory_sample"].get("MemAvailable_mib", 0)
                                                     for r in rows if r["memory_sample"]), default=None),
            "terminal_cleared": terminal_clear,
            "loopback_served": serve_loopback,
            "candidate_mode": "compact_fp32" if compact else "native_fp32",
            "precision_mode": "backbone_fp16_head_fp32" if mixed_fp16 else "fp32",
            "snapshot_clone_mode": "immutable_contours_fast" if fast_snapshot_clone else "deepcopy",
            "stage_trace": stage_trace,
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="全新结果目录")
    parser.add_argument("--duration-s", type=int, default=600)
    parser.add_argument("--sample-hz", type=int, default=15)
    parser.add_argument("--serve-loopback", action="store_true", help="显式开启本机随机端口快照服务")
    parser.add_argument("--compact-fp32", action="store_true", help="隔离测试紧凑候选；默认原生FP32")
    parser.add_argument("--threaded-latest", action="store_true", help="隔离测试15Hz文件生产线程与容量1最新槽")
    parser.add_argument("--mixed-fp16-backbone", action="store_true", help="隔离测试backbone FP16/head FP32")
    parser.add_argument("--fast-snapshot-clone", action="store_true", help="隔离测试不可变轮廓的快照克隆")
    parser.add_argument("--stage-trace", action="store_true", help="短诊断分段计时，不作正式吞吐验收")
    args = parser.parse_args()
    if args.duration_s < 1 or args.sample_hz < 15:
        parser.error("时长须至少 1 秒，采样频率须至少 15Hz")
    run(args.out if args.out.is_absolute() else ROOT / args.out,
        args.duration_s, args.sample_hz, args.serve_loopback, args.compact_fp32,
        args.threaded_latest, args.mixed_fp16_backbone, args.fast_snapshot_clone,
        args.stage_trace)

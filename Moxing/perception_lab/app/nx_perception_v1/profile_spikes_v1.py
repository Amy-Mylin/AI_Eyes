"""固定视频三处短探针：模型、轮廓、发布/读取复制和GC分别计时。"""

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import torch

from measure_file_10min import (load_config, make_predictor, module_path,
                                sha256, to_candidates)
from object_feed_v1 import ObjectFeed
from fast_object_feed_v1 import FastObjectFeed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
from pf_target_first_probe import TARGETS, patch_lrpc, restore_original_ids


def frame_at(source, pts_s):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("原片无法打开")
    try:
        meta = capture.get(cv2.CAP_PROP_ORIENTATION_META)
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        if meta != 180 or capture.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 1:
            raise RuntimeError("原片旋转元数据与当前入口不同")
        started = time.perf_counter_ns()
        capture.set(cv2.CAP_PROP_POS_MSEC, pts_s * 1000)
        ok, image = capture.read()
        read_ms = (time.perf_counter_ns() - started) / 1e6
        if not ok:
            raise RuntimeError("指定时间帧无法读取")
        return image, capture.get(cv2.CAP_PROP_POS_MSEC) / 1000, read_ms
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-read", action="store_true")
    args = parser.parse_args()
    config_path, config = load_config()
    source = module_path(config["source"])
    weight = module_path(config["weight"])
    if sha256(source) != config["source_sha256"] or sha256(weight) != config["weight_sha256"]:
        raise RuntimeError("固定来源或权重摘要不符")
    predictor, _, ultralytics = make_predictor(weight, config)
    if predictor.model.device.type != "cuda" or predictor.model.fp16:
        raise RuntimeError("探针要求现有混合候选的FP32初始模型")
    names = predictor.model.model.names
    counters = []
    patch_lrpc(predictor.model.model, counters)
    predictor.model.names = {0: names[TARGETS[0]], 1: names[TARGETS[1]]}
    predictor.args.classes = [0, 1]
    layers = predictor.model.model.model
    for layer in layers[:-1]:
        layer.half()

    def head_fp32(_module, inputs):
        return ([item.float() for item in inputs[0]],)

    hook = layers[-1].register_forward_pre_hook(head_fp32)
    predictor.model.fp16 = True
    stage = {}
    for name in ("preprocess", "inference", "postprocess"):
        original = getattr(predictor, name)

        def timed(*args, _name=name, _original=original, **kwargs):
            torch.cuda.synchronize(0)
            started = time.perf_counter_ns()
            value = _original(*args, **kwargs)
            torch.cuda.synchronize(0)
            stage[_name] = (time.perf_counter_ns() - started) / 1e6
            return value

        setattr(predictor, name, timed)
    gc_events = []
    starts = []

    def gc_callback(phase, info):
        if phase == "start":
            starts.append(time.perf_counter_ns())
        elif starts:
            gc_events.append((time.perf_counter_ns() - starts.pop()) / 1e6)

    gc.callbacks.append(gc_callback)
    feed_type = FastObjectFeed if args.fast_read else ObjectFeed
    feed = feed_type(max_age_ms=config["max_age_ms"], clock_ns=time.monotonic_ns)
    feed.begin_run("profile_spikes")
    specs = [("known_chair", 7.231366667), ("spike_466", 19.828278),
             ("spike_557", 36.157622), ("dense_594", 35.691)]
    result = []
    try:
        frame_id = 0
        for label, pts_s in specs:
            image, actual_pts, seek_read_ms = frame_at(source, pts_s)
            rows = []
            for repeat in range(6):
                gc_start = len(gc_events)
                received_ns = time.monotonic_ns()
                started = time.perf_counter_ns()
                prediction = predictor(source=image)[0]
                torch.cuda.synchronize(0)
                predict_ms = (time.perf_counter_ns() - started) / 1e6
                prediction = restore_original_ids(prediction, names)
                started = time.perf_counter_ns()
                candidates = to_candidates(prediction, image.shape[:2])
                contour_ms = (time.perf_counter_ns() - started) / 1e6
                started = time.perf_counter_ns()
                feed.publish("profile_spikes", frame_id, actual_pts + repeat * 0.067,
                             image.shape[:2], received_ns, candidates, selection={"probe": label})
                publish_ms = (time.perf_counter_ns() - started) / 1e6
                started = time.perf_counter_ns()
                view = feed.read()
                read_ms = (time.perf_counter_ns() - started) / 1e6
                rows.append({"repeat": repeat, "candidate_count": len(candidates),
                             "contour_points": sum(sum(len(ring) for ring in candidate["contours"])
                                                   for candidate in candidates),
                             "preprocess_ms": stage["preprocess"],
                             "inference_ms": stage["inference"],
                             "postprocess_ms": stage["postprocess"],
                             "predict_ms": predict_ms, "contour_ms": contour_ms,
                             "publish_ms": publish_ms, "read_ms": read_ms,
                             "consumer_available": view.available,
                             "gc_ms": sum(gc_events[gc_start:])})
                frame_id += 1
            result.append({"label": label, "requested_pts_s": pts_s,
                           "actual_pts_s": actual_pts, "seek_read_ms": seek_read_ms,
                           "image_hw": list(image.shape[:2]), "rows": rows,
                           "warm_median_ms": {key: statistics.median(row[key] for row in rows[1:])
                                              for key in ("preprocess_ms", "inference_ms", "postprocess_ms",
                                                          "contour_ms", "publish_ms", "read_ms", "gc_ms")}})
    finally:
        feed.finish("profile_spikes", "completed", "probe_end")
        hook.remove()
        gc.callbacks.remove(gc_callback)
    print(json.dumps({"source_sha256": config["source_sha256"],
                      "feed_type": feed_type.__name__,
                      "weight_sha256": config["weight_sha256"],
                      "config_sha256": sha256(config_path),
                      "runner_source_sha256": sha256(Path(__file__)),
                      "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                      "device": str(predictor.model.device), "results": result}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""NX 隔离核紧凑 FP32 前端：五帧先逐值对照，再测热态耗时。"""

import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

from measure_file_10min import load_config, make_predictor, module_path, sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
from pf_target_first_probe import TARGETS, patch_lrpc, restore_original_ids


def output(result):
    return {"boxes": result.boxes.data.detach().cpu().numpy(),
            "masks": result.masks.data.detach().cpu().numpy() if result.masks is not None
            else np.empty((0,), dtype=np.uint8)}


def describe(value):
    boxes = value["boxes"]
    return {"classes": boxes[:, 5].astype(int).tolist() if len(boxes) else [],
            "confidences": boxes[:, 4].tolist() if len(boxes) else [],
            "mask_nonzero": [int(mask.sum()) for mask in value["masks"]]}


def compare(native, candidate):
    left, right = native["boxes"], candidate["boxes"]
    same_count = left.shape == right.shape
    class_equal = same_count and bool(np.array_equal(left[:, 5], right[:, 5]))
    score_delta = float(np.max(np.abs(left[:, 4] - right[:, 4]))) if same_count and len(left) else 0.0
    box_delta = float(np.max(np.abs(left[:, :4] - right[:, :4]))) if same_count and len(left) else 0.0
    mask_equal = bool(np.array_equal(native["masks"], candidate["masks"]))
    return {"exact_boxes_masks": bool(np.array_equal(left, right) and mask_equal),
            "same_count": same_count, "class_equal": class_equal,
            "max_conf_delta": score_delta, "max_box_delta_px": box_delta,
            "mask_pixel_equal": mask_equal,
            "bounded_equivalent": bool(same_count and class_equal and score_delta <= 1e-5
                                       and box_delta <= 0.01 and mask_equal)}


def predict(predictor, torch, image):
    started = time.perf_counter_ns()
    result = predictor(source=image)[0]
    torch.cuda.synchronize(0)
    return result, (time.perf_counter_ns() - started) / 1e6


def main():
    config_path, config = load_config()
    weight = module_path(config["weight"])
    if sha256(weight) != config["weight_sha256"]:
        raise RuntimeError("权重摘要不符")
    predictor, torch, ultralytics = make_predictor(weight, config)
    if predictor.model.fp16 or predictor.model.device.type != "cuda":
        raise RuntimeError("只允许 NX FP32 CUDA 诊断")
    sources = [
        ("n06v02_chair", "pc_decoded.png"),
        ("n06v01_clear", "regression_refs/clear_chair_positive.png"),
        ("n06v01_partial", "regression_refs/partial_chair_missed.png"),
        ("n06v01_empty", "regression_refs/empty_scene_no_candidate.png"),
        ("n06v01_aircon_false_positive", "regression_refs/absent_chair_air_conditioner_false_positive.png"),
    ]
    base = ROOT / "results/nx_v1_trace_20261110"
    names = predictor.model.names
    full_names = predictor.model.model.names
    rows = []
    for label, relative in sources:
        path = base / relative
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"参考图缺失：{path}")
        predictor.args.classes = [821, 741]
        native_result, native_ms = predict(predictor, torch, image)
        native = output(native_result)
        counters = []
        originals = patch_lrpc(predictor.model.model, counters)
        predictor.model.names = {0: full_names[TARGETS[0]], 1: full_names[TARGETS[1]]}
        predictor.args.classes = [0, 1]
        try:
            candidate_result, candidate_ms = predict(predictor, torch, image)
            candidate = output(restore_original_ids(candidate_result, full_names))
        finally:
            for layer, forward in originals:
                layer.forward = forward
            predictor.model.names = names
            predictor.args.classes = [821, 741]
        comparison = compare(native, candidate)
        rows.append({"label": label, "png_sha256": sha256(path),
                     "native": describe(native), "candidate": describe(candidate),
                     **comparison, "native_ms": native_ms,
                     "candidate_ms": candidate_ms, "lrpc": counters})
        if not comparison["bounded_equivalent"]:
            break
    if len(rows) == len(sources) and all(row["bounded_equivalent"] for row in rows):
        image = cv2.imread(str(base / "pc_decoded.png"), cv2.IMREAD_COLOR)
        counters = []
        originals = patch_lrpc(predictor.model.model, counters)
        predictor.model.names = {0: full_names[TARGETS[0]], 1: full_names[TARGETS[1]]}
        predictor.args.classes = [0, 1]
        warm_ms = []
        try:
            for _ in range(6):
                result, elapsed = predict(predictor, torch, image)
                restore_original_ids(result, full_names)
                warm_ms.append(elapsed)
        finally:
            for layer, forward in originals:
                layer.forward = forward
            predictor.model.names = names
            predictor.args.classes = [821, 741]
    else:
        warm_ms = []
    report = {"status": "passed_bounded" if len(rows) == len(sources)
              and all(row["bounded_equivalent"] for row in rows) else "failed",
              "weight_sha256": config["weight_sha256"],
              "config_sha256": sha256(config_path), "torch": torch.__version__,
              "ultralytics": ultralytics.__version__, "device": str(predictor.model.device),
              "candidate_source_sha256": sha256(ROOT / "app/pf_target_first_probe.py"),
              "target_original_ids": list(TARGETS), "conf": 0.25, "fp32": True,
              "gate": {"same_count_and_classes": True, "max_conf_delta": 1e-5,
                       "max_box_delta_px": 0.01, "mask_pixel_equal": True},
              "rows": rows, "candidate_warm_ms": warm_ms,
              "candidate_warm_median_ms": statistics.median(warm_ms[1:]) if len(warm_ms) > 1 else None}
    print(json.dumps(report, ensure_ascii=False))
    if report["status"] != "passed_bounded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

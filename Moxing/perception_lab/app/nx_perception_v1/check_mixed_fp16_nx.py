"""独立性能候选：只把backbone设FP16，head与全词表赢家保持FP32。"""

import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np
import torch

from measure_file_10min import load_config, make_predictor, module_path, sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
from pf_target_first_probe import TARGETS, patch_lrpc, restore_original_ids


def output(result):
    return (result.boxes.data.detach().cpu().numpy(),
            result.masks.data.detach().cpu().numpy() if result.masks is not None
            else np.empty((0,), dtype=np.uint8))


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    left = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    right = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return float(inter / (left + right - inter)) if left + right > inter else 1.0


def mask_iou(a, b):
    left, right = a.astype(bool), b.astype(bool)
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 1.0


def compare(baseline, mixed):
    boxes_a, masks_a = baseline
    boxes_b, masks_b = mixed
    same = boxes_a.shape == boxes_b.shape and masks_a.shape == masks_b.shape
    classes = boxes_a[:, 5].astype(int).tolist() if len(boxes_a) else []
    class_equal = same and np.array_equal(boxes_a[:, 5], boxes_b[:, 5])
    conf_delta = float(np.max(np.abs(boxes_a[:, 4] - boxes_b[:, 4]))) if same and len(boxes_a) else 0.0
    box_ious = [box_iou(a, b) for a, b in zip(boxes_a, boxes_b)] if same else []
    mask_ious = [mask_iou(a, b) for a, b in zip(masks_a, masks_b)] if same else []
    passed = bool(same and class_equal and conf_delta <= 0.02
                  and all(iou >= 0.98 for iou in box_ious)
                  and all(iou >= 0.98 for iou in mask_ious))
    return {"passed": passed, "classes_original": classes,
            "candidate_count": len(boxes_b), "max_conf_delta": conf_delta,
            "min_box_iou": min(box_ious) if box_ious else None,
            "min_mask_iou": min(mask_ious) if mask_ious else None}


def predict(predictor, image, names):
    started = time.perf_counter_ns()
    result = predictor(source=image)[0]
    torch.cuda.synchronize(0)
    return output(restore_original_ids(result, names)), (time.perf_counter_ns() - started) / 1e6


def main():
    gate_path = ROOT / "results/nx_v1_trace_20261110/mixed_fp16_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    config_path, config = load_config()
    weight = module_path(config["weight"])
    if (sha256(weight) != config["weight_sha256"]
            or config["weight_sha256"] != gate["unchanged"]["weight_sha256"]
            or config["predictor"]["imgsz"] != 960 or config["predictor"]["conf"] != 0.25):
        raise RuntimeError("门槛或固定模型参数不符")
    predictor, _, ultralytics = make_predictor(weight, config)
    if predictor.model.fp16 or predictor.model.device.type != "cuda":
        raise RuntimeError("基准必须是盒端 FP32 CUDA")
    names = predictor.model.model.names
    counters = []
    patch_lrpc(predictor.model.model, counters)
    predictor.model.names = {0: names[TARGETS[0]], 1: names[TARGETS[1]]}
    predictor.args.classes = [0, 1]
    paths = [
        ("n06v02_chair", "pc_decoded.png"),
        ("n06v01_clear", "regression_refs/clear_chair_positive.png"),
        ("n06v01_partial", "regression_refs/partial_chair_missed.png"),
        ("n06v01_empty", "regression_refs/empty_scene_no_candidate.png"),
        ("n06v01_aircon_false_positive", "regression_refs/absent_chair_air_conditioner_false_positive.png"),
    ]
    base = ROOT / "results/nx_v1_trace_20261110"
    baseline = {}
    for label, relative in paths:
        image = cv2.imread(str(base / relative), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"缺图：{relative}")
        baseline[label] = predict(predictor, image, names)[0]
    model_layers = predictor.model.model.model
    for layer in model_layers[:-1]:
        layer.half()

    def head_fp32(_module, inputs):
        values = inputs[0]
        return ([item.float() for item in values],)

    hook = model_layers[-1].register_forward_pre_hook(head_fp32)
    predictor.model.fp16 = True
    rows = []
    try:
        for label, relative in paths:
            image = cv2.imread(str(base / relative), cv2.IMREAD_COLOR)
            mixed, elapsed = predict(predictor, image, names)
            rows.append({"label": label, "png_sha256": sha256(base / relative),
                         "mixed_ms": elapsed, **compare(baseline[label], mixed)})
            if not rows[-1]["passed"]:
                break
        if len(rows) == len(paths) and all(row["passed"] for row in rows):
            image = cv2.imread(str(base / "pc_decoded.png"), cv2.IMREAD_COLOR)
            warm_ms = [predict(predictor, image, names)[1] for _ in range(6)]
        else:
            warm_ms = []
    finally:
        hook.remove()
    result = {"status": "passed_gate" if len(rows) == len(paths)
              and all(row["passed"] for row in rows) else "failed_gate",
              "gate_sha256": sha256(gate_path), "config_sha256": sha256(config_path),
              "candidate_source_sha256": sha256(Path(__file__)),
              "device": str(predictor.model.device), "torch": torch.__version__,
              "ultralytics": ultralytics.__version__, "head_dtype": str(next(model_layers[-1].parameters()).dtype),
              "backbone_dtype": str(next(model_layers[0].parameters()).dtype),
              "rows": rows, "warm_ms": warm_ms,
              "warm_median_ms": statistics.median(warm_ms[1:]) if len(warm_ms) > 1 else None}
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] != "passed_gate":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

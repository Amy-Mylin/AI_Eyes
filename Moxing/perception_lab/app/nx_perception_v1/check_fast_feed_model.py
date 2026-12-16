"""同一次真实模型输出交给旧/快观测槽，核五帧和高候选点列等价。"""

import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import torch

from measure_file_10min import load_config, make_predictor, module_path, sha256, to_candidates
from object_feed_v1 import ObjectFeed
from fast_object_feed_v1 import FastObjectFeed
from profile_spikes_v1 import frame_at

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
from pf_target_first_probe import TARGETS, patch_lrpc, restore_original_ids


class Clock:
    now = 1_000_000_000

    def __call__(self):
        return self.now


def main():
    gate_path = ROOT / "results/nx_v1_trace_20261110/fast_clone_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    config_path, config = load_config()
    source = module_path(config["source"])
    weight = module_path(config["weight"])
    if sha256(source) != config["source_sha256"] or sha256(weight) != config["weight_sha256"]:
        raise RuntimeError("固定输入摘要不符")
    predictor, _, ultralytics = make_predictor(weight, config)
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
    base = ROOT / "results/nx_v1_trace_20261110"
    files = [
        ("n06v02_chair", base / "pc_decoded.png", [821]),
        ("n06v01_clear", base / "regression_refs/clear_chair_positive.png", [821]),
        ("n06v01_partial", base / "regression_refs/partial_chair_missed.png", []),
        ("n06v01_empty", base / "regression_refs/empty_scene_no_candidate.png", []),
        ("n06v01_aircon_false_positive", base / "regression_refs/absent_chair_air_conditioner_false_positive.png", [821]),
    ]
    clock = Clock()
    feeds = [ObjectFeed(clock_ns=clock), FastObjectFeed(clock_ns=clock)]
    for feed in feeds:
        feed.begin_run("fast_clone_model_check")
    rows = []
    try:
        for frame_id, (label, path, expected) in enumerate(files + [
            ("high_candidate_19_828", None, None), ("high_candidate_35_691", None, None)]):
            if path is not None:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                pts_s = [7.231366667, 14.029766667, 22.027766667, 22.427633333, 23.827277778][frame_id]
            else:
                image, pts_s, _ = frame_at(source, 19.828278 if frame_id == 5 else 35.691)
            if image is None:
                raise RuntimeError(f"输入图缺失：{label}")
            result = predictor(source=image)[0]
            torch.cuda.synchronize(0)
            result = restore_original_ids(result, names)
            mask_hashes = ([hashlib.sha256(mask.byte().cpu().numpy().tobytes()).hexdigest()
                            for mask in result.masks.data] if result.masks is not None else [])
            candidates = to_candidates(result, image.shape[:2])
            classes = [item["class_id"] for item in candidates]
            if expected is not None and classes != expected:
                raise AssertionError(f"冻结语义状态改变：{label} {classes}")
            if expected is None and len(candidates) < 2:
                raise AssertionError(f"高候选风险帧不再有多候选：{label}")
            for feed in feeds:
                feed.publish("fast_clone_model_check", frame_id, pts_s, image.shape[:2],
                             clock.now, candidates, selection={"nested": {"labels": [821, 741]}})
            before, after = [feed.read() for feed in feeds]
            if before != after or not after.available:
                raise AssertionError(f"快照不等价：{label}")
            points = sum(sum(len(ring) for ring in item["contours"]) for item in after.frame.candidates)
            after.frame.selection["nested"]["labels"].append(-1)
            if feeds[1].read().frame.selection["nested"]["labels"] != [821, 741]:
                raise AssertionError("消费者修改了内部 selection")
            if after.frame.candidates:
                after.frame.candidates[0]["track_id"] = -1
                if feeds[1].read().frame.candidates[0]["track_id"] == -1:
                    raise AssertionError("消费者修改了内部候选")
                if points:
                    try:
                        after.frame.candidates[0]["contours"][0][0][0] = -1
                    except TypeError:
                        pass
                    else:
                        raise AssertionError("轮廓点可修改")
            rows.append({"label": label, "source_pts_s": pts_s, "classes": classes,
                         "candidate_count": len(candidates), "contour_points": points,
                         "mask_sha256": mask_hashes, "snapshot_equal": True,
                         "consumer_mutation_isolated": True})
            clock.now += 100_000_000
        clock.now += 301_000_000
        stale = [feed.read() for feed in feeds]
        stale_equal = stale[0] == stale[1] and not stale[0].available and stale[0].frame is None
        for feed in feeds:
            feed.finish("fast_clone_model_check", "completed", "probe_end")
        terminal = [feed.read() for feed in feeds]
        terminal_equal = terminal[0] == terminal[1] and terminal[0].frame is None
    finally:
        hook.remove()
    report = {"status": "passed" if stale_equal and terminal_equal and len(rows) == 7 else "failed",
              "gate_sha256": sha256(gate_path), "config_sha256": sha256(config_path),
              "weight_sha256": config["weight_sha256"],
              "script_sha256": sha256(Path(__file__)),
              "torch": torch.__version__, "ultralytics": ultralytics.__version__,
              "rows": rows, "stale_equal": stale_equal, "terminal_equal": terminal_equal}
    print(json.dumps(report, ensure_ascii=False))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

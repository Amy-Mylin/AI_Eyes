"""C预备检查：纯合成损失/梯度及批准GT权图，不实例化或前向感知模型。"""
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from training_gate_v1 import ROOT, read, save, sha, audit
from development_pilot_contract_v1 import body_hash, dataset_fingerprint, TRAIN
from roi_weighted_contract_v1 import CFG, OUT, expected_contract, validate_contract

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics.utils.loss import SemanticSegmentationLoss
from roi_weighted_loss_v1 import ROIWeightedSemanticLoss
from roi_weighted_maps_v1 import build_weights, map_to_B, validate_weights
from semantic10_metrics_v1 import rasterize_owner, validate_human_truth


def synthetic_checks():
    # 只有损失输入张量；这个壳没有forward，也不读取任何模型权重。
    class LossShell(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.marker = torch.nn.Parameter(torch.zeros(1))
            self.model = [SimpleNamespace(nc=10)]
            self.args = SimpleNamespace(data="pilot-v0.2")

    shell = LossShell()
    upstream, weighted = SemanticSegmentationLoss(shell), ROIWeightedSemanticLoss(shell)
    torch.manual_seed(20261101)
    rows = []
    def record(name, **detail):
        rows.append({"name": name, "pass": True, **detail})

    target = torch.tensor([[[1, 2, 0, 255]]], dtype=torch.int32)
    weights = torch.tensor([[[4., 1., 1., 0.]]])
    main = torch.arange(40, dtype=torch.float32).reshape(1, 10, 1, 4) / 13
    main = main.clone().requires_grad_()
    aux = (main.detach() * -0.37).requires_grad_()
    total, parts = weighted((main, aux), {"semantic_mask": target, "spatial_weights": weights})
    def hand_ce(logits):
        values = logits.detach().numpy()[0, :, 0, :].astype(np.float64)
        numerator = 0.
        for pixel, label, weight in ((0, 1, 4), (1, 2, 1), (2, 0, 1)):
            vector = values[:, pixel]
            maximum = max(vector)
            logsumexp = maximum + math.log(sum(math.exp(v - maximum) for v in vector))
            numerator += weight * (logsumexp - values[label, pixel])
        return numerator / 6
    expected_main, expected_aux = hand_ce(main), hand_ce(aux) * 0.4
    assert math.isclose(float(parts["ce_loss"]), expected_main, abs_tol=1e-6)
    assert math.isclose(float(parts["aux_loss"]), expected_aux, abs_tol=1e-6)
    total.backward()
    assert torch.count_nonzero(main.grad[:, :, :, 3]) == 0
    assert torch.count_nonzero(aux.grad[:, :, :, 3]) == 0
    assert bool(torch.isfinite(main.grad).all()) and bool(torch.isfinite(aux.grad).all())
    record("independent_hand_nonuniform_main_aux_CE_and_ignore_leaf_gradient",
           main_expected=expected_main, main_actual=float(parts["ce_loss"]),
           aux_expected=expected_aux, aux_actual=float(parts["aux_loss"]))

    target = torch.randint(0, 10, (1, 3, 5), dtype=torch.int32)
    target[0, 0, 2] = 255
    main = torch.randn(1, 10, 2, 3, requires_grad=True)
    aux = torch.randn(1, 10, 1, 2, requires_grad=True)
    copy_main = main.detach().clone().requires_grad_()
    copy_aux = aux.detach().clone().requires_grad_()
    a, pa = upstream((main, aux), {"semantic_mask": target})
    b, pb = weighted((copy_main, copy_aux), {"semantic_mask": target, "spatial_weights": (target != 255).float()})
    assert torch.allclose(a, b, rtol=1e-6, atol=1e-6)
    for name in pa:
        assert torch.allclose(pa[name], pb[name], rtol=1e-6, atol=1e-6)
    a.backward()
    b.backward()
    assert torch.allclose(main.grad, copy_main.grad, rtol=1e-6, atol=1e-7)
    assert torch.allclose(aux.grad, copy_aux.grad, rtol=1e-6, atol=1e-7)
    record("all_ones_equivalence_upstream_main_aux_total_and_gradients",
           total_abs_error=abs(float(a.detach())-float(b.detach())),
           main_grad_max_abs=float((main.grad-copy_main.grad).abs().max()),
           aux_grad_max_abs=float((aux.grad-copy_aux.grad).abs().max()))
    nonuniform = (target != 255).float()
    nonuniform[(target != 0) & (target != 255)] = 4
    _, different = weighted((copy_main, copy_aux), {"semantic_mask": target, "spatial_weights": nonuniform})
    assert torch.equal(different["dice_loss"], pa["dice_loss"])
    record("nonuniform_Dice_identical_to_unmodified_upstream")

    target = torch.full((1, 2, 3), 255, dtype=torch.int32)
    main = torch.randn(1, 10, 2, 3, requires_grad=True)
    aux = torch.randn(1, 10, 2, 3, requires_grad=True)
    total, parts = weighted((main, aux), {"semantic_mask": target, "spatial_weights": torch.zeros_like(target).float()})
    total.backward()
    assert total.item() == 0 and all(v.item() == 0 for v in parts.values())
    assert torch.count_nonzero(main.grad) == 0 and torch.count_nonzero(aux.grad) == 0
    record("all_ignore_zero_loss_zero_main_aux_gradients")

    full = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
    def box(x1, y1, x2, y2):
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    annotation = {"regions": [
        {"id": "floor", "class_id": 0, "points": full},
        {"id": "selected", "class_id": 5, "points": box(100, 100, 900, 900), "holes": [box(300, 300, 500, 500)]},
        {"id": "same_class_later_owner", "class_id": 5, "points": box(700, 100, 900, 300)},
        {"id": "ignore", "class_id": 255, "points": box(100, 700, 300, 900)},
    ], "risk_regions": [
        {"id": "roi", "points": full, "region_ids": ["selected"], "expected_class_ids": [5], "risk_type": "any_type"},
        {"id": "overlap", "points": full, "region_ids": ["selected"], "expected_class_ids": [5], "risk_type": "another_type"},
        {"id": "floor_roi", "points": full, "region_ids": ["floor"], "expected_class_ids": [0], "risk_type": "visible_ground"},
    ]}
    truth, _, _ = rasterize_owner(annotation, (11, 11))
    weights, target, roi_rows = build_weights(annotation, truth)
    expected = np.zeros((11, 11), bool)
    expected[1:10, 1:10] = True
    expected[3:6, 3:6] = False
    expected[1:4, 7:10] = False
    expected[7:10, 1:4] = False
    assert np.array_equal(target, expected)
    assert np.all(weights[1:4, 7:10] == 1)
    assert roi_rows[0]["target_pixels"] == roi_rows[1]["target_pixels"] == int(expected.sum())
    assert roi_rows[2]["target_pixels"] == 0
    assert weights.sum() == (truth != 255).sum() + 3 * expected.sum()
    record("holes_background_ignore_final_owner_same_class_occlusion_overlap_union", target_pixels=int(target.sum()))
    padded_truth = np.pad(truth, ((0, 0), (0, 6)), constant_values=255)
    padded_weights = np.pad(weights, ((0, 0), (0, 6)), constant_values=0)
    mapped_gt, mapped_w, tx = map_to_B(padded_truth, padded_weights)
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    assert np.array_equal(mapped_gt[top:top+nh, left:left+nw], cv2.resize(padded_truth, (nw, nh), interpolation=cv2.INTER_NEAREST))
    assert np.array_equal(mapped_w[top:top+nh, left:left+nw], cv2.resize(padded_weights, (nw, nh), interpolation=cv2.INTER_NEAREST))
    valid_canvas = np.zeros(mapped_gt.shape, bool)
    valid_canvas[top:top+nh, left:left+nw] = True
    assert np.all(mapped_w[~valid_canvas] == 0) and np.all(mapped_gt[~valid_canvas] == 255)
    record("nearest_GT_weight_alignment_and_pad0", **validate_weights(mapped_gt, mapped_w))
    return rows


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    # 首次只读准入失败后允许完成准备；已有正式预备结果/执行锁一律不覆盖。
    if (OUT / "preparation_checks.json").exists() or (OUT / "stage_C/execution_lock.json").exists():
        raise RuntimeError("C已有预备结果或执行锁，禁止覆盖")
    CFG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "models/roi_weighted_development_v1").mkdir(parents=True, exist_ok=True)
    contract = expected_contract()
    save(CFG / "contract.json", contract)
    # 原B数据准入快照只负责来源/批准；C独立合同和执行授权由新检查器管理。
    shutil.copyfile(ROOT / "configs/development_pilot_v1/admission.json", CFG / "admission.json")
    config = read(CFG / "admission.json")
    gate = audit(ROOT, config, purpose="development_pilot")
    save(OUT / "data_gate.json", gate)
    if gate["blocked"] or validate_contract(contract, config):
        raise RuntimeError("原批准数据或C合同检查失败")
    tests = synthetic_checks()
    save(OUT / "synthetic_loss_checks.json", {"tests": tests, "passed": True,
        "model_forward_calls": 0, "optimizer_constructions": 0, "model_weight_loads": 0})
    old = read(ROOT / "results/development_pilot_v1/frozen_inputs/manifest.json")
    frozen = {"contract_body_sha256": body_hash(contract), "dataset_fingerprint": dataset_fingerprint(config),
              "items": [], "auxiliary_files": [], "live_bindings": old["live_bindings"], "weight_maps": []}
    target_dir = OUT / "frozen_inputs"
    target_dir.mkdir()
    rows = []
    totals = {"original": {"target": 0, "valid": 0}, "mapped": {"target": 0, "valid": 0}}
    for item in old["items"]:
        new = copy.deepcopy(item)
        for role, entry in item["files"].items():
            path = ROOT / entry["path"]
            if sha(path) != entry["sha256"]:
                raise RuntimeError("原冻结输入变化:" + item["id"] + "/" + role)
            dest = target_dir / item["id"] / path.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
            new["files"][role] = {"path": str(dest.relative_to(ROOT)), "sha256": sha(dest)}
        frozen["items"].append(new)
        files = new["files"]
        annotation = read(ROOT / files["annotation"]["path"])
        validate_human_truth(annotation, files["mask"]["sha256"], read(ROOT / files["approval"]["path"]))
        truth = np.asarray(Image.open(ROOT / files["mask"]["path"])).copy()
        weights, target, records = build_weights(annotation, truth)
        mask, mapped, tx = map_to_B(truth, weights)
        # 直接与B对应诊断时的真实GT/input变换口径核对，权图不取自B预测。
        b_kind = "train_development_diagnostic" if item["split"] == "train" else "seen_dev_holdout"
        b_metrics = read(ROOT / f"results/development_pilot_v1/stage_B/diagnostics/epoch_20/{b_kind}/metrics.json")
        previous = next(r for r in b_metrics["samples"] if r["id"] == item["id"])
        assert tx == previous["transform"]
        row = {"id": item["id"], "split": item["split"], "original": validate_weights(truth, weights),
               "mapped": validate_weights(mask, mapped), "transform": tx, "ROIs": records,
               "owner_and_approved_GT_used": True, "B_prediction_used": False}
        rows.append(row)
        if item["id"] in TRAIN:
            for kind in totals:
                for name in totals[kind]:
                    totals[kind][name] += row[kind][name]
        # seen2权图也保存以统一只读数据通路，但评估从不使用权值或加权指标。
        path = OUT / "weight_maps" / (item["id"] + ".npz")
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, mapped_gt=mask, mapped_weights=mapped)
        frozen["weight_maps"].append({"id": item["id"], "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
    for entry in old["auxiliary_files"]:
        source = ROOT / entry["path"]
        if source.name not in ("source_pretrained_19class.pt", "lighting_policy_v1.json"):
            continue
        if sha(source) != entry["sha256"]:
            raise RuntimeError("初始化或光照快照变化")
        dest = target_dir / source.name
        shutil.copyfile(source, dest)
        frozen["auxiliary_files"].append({"path": str(dest.relative_to(ROOT)), "sha256": sha(dest)})
    save(target_dir / "manifest.json", frozen)
    save(OUT / "weight_map_audit.json", {"train_totals": totals, "rows": rows,
        "expected": contract["expected_map_totals"], "passed": totals == contract["expected_map_totals"],
        "target_source": "all approved training ROI records; final owner and GT; no predictions",
        "evaluation": "unweighted; unchanged GT denominators", "X22_natural2_added": False})
    if totals != contract["expected_map_totals"]:
        raise RuntimeError("C权图总数与预注册值不符，停止，不改ROI以凑总数")
    source_paths = [Path(__file__), ROOT / "app/roi_weighted_contract_v1.py", ROOT / "app/roi_weighted_development_v1.py",
                    ROOT / "app/roi_weighted_maps_v1.py", ROOT / "app/roi_weighted_loss_v1.py",
                    ROOT / "app/development_pilot_v1.py", ROOT / "app/development_pilot_contract_v1.py",
                    ROOT / "app/training_gate_v1.py", ROOT / "app/semantic10_metrics_v1.py", ROOT / "app/annotation_pilot_v1.py",
                    ROOT / "app/campus_annotation_review_v1.py", ROOT / "app/campus_primary14_review_v1.py",
                    ROOT / "app/lighting_policy_v1.py"]
    source_paths += [ROOT / ".venv/Lib/site-packages/ultralytics" / part for part in
                     ("utils/loss.py", "nn/tasks.py", "nn/modules/head.py", "models/yolo/semantic/train.py")]
    sources = []
    for path in source_paths:
        target = OUT / "preparation_sources" / (path.parent.name + "_" + path.stem + "_" + sha(path)[:16] + ".py")
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path), "snapshot": str(target.relative_to(ROOT))})
    save(OUT / "contract_at_preparation.json", contract)
    save(OUT / "admission_at_preparation.json", config)
    checks = {"passed": True, "contract_body_sha256": body_hash(contract), "sources": sources,
              "contract_sha256": sha(CFG / "contract.json"), "admission_sha256": sha(CFG / "admission.json"),
              "frozen_manifest_sha256": sha(target_dir / "manifest.json"), "weight_map_audit_sha256": sha(OUT / "weight_map_audit.json"),
              "synthetic_loss_checks_sha256": sha(OUT / "synthetic_loss_checks.json"),
              "authorization_status": contract["authorization_status"], "new_optimizer_steps": 0,
              "model_forward_calls": 0, "optimizer_constructions": 0, "model_weight_loads": 0,
              "python": sys.version, "packages": {n: importlib.metadata.version(n) for n in
                  ("torch", "ultralytics", "numpy", "opencv-python", "Pillow")}, "command": sys.argv}
    save(OUT / "preparation_checks.json", checks)
    print(json.dumps({"passed": True, "train_totals": totals, "synthetic_checks": len(tests),
                      "C_execution_authorization": contract["authorization_status"], "optimizer_steps": 0,
                      "model_forward_calls": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()

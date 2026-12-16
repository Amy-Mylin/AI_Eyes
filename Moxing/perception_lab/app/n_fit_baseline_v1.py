"""用已有五图检查n的正常微调能力，达到拟合条件即停。"""

import argparse
import copy
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from e13_preserved_development_v1 import ROOT, HEAD, read, save, sha, summarize
from parent5_fit_probe_v1 import continuous
from semantic13_smoke_v1 import pair

CFG = ROOT / "configs/n_fit_baseline_v1"
OUT = ROOT / "results/n_fit_baseline_v1"
WEIGHTS = ROOT / "models/n_fit_baseline_v1"
USE_AWAKE_BUDGET = False
EXTERNAL_JOB = None


def awake_seconds():
    """Windows清醒时间仍计入GPU等待，但排除系统睡眠与休眠。"""
    import ctypes
    value = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value)):
        raise ctypes.WinError()
    return value.value * 1e-7


def prepare(mixed=False, balanced=False, expanded=False, converge=False, continuation=False, augment=False, person=False, stable=False, cosine=False, distance=False, diversity=False):
    assert not any(p.exists() for p in (CFG, OUT, WEIGHTS)), "已有结果不覆盖或重跑"
    if EXTERNAL_JOB is not None:
        # 新对照用不可变配置描述，复用同一训练循环，不再逐项增加实验分支。
        config = read(EXTERNAL_JOB)
        config["runner_sha256"] = sha(Path(__file__))
        config["external_job"] = {"path": str(EXTERNAL_JOB.relative_to(ROOT)), "sha256": sha(EXTERNAL_JOB)}
        verify(config)
        for directory in (CFG, OUT, WEIGHTS):
            directory.mkdir(parents=True)
        save(CFG / "contract.json", config)
        (OUT / "executed_source.py").write_bytes(Path(__file__).read_bytes())
        return config
    source_path = ROOT / "configs/head_local_adapt_probe_v1/contract.json"
    source = read(source_path)
    config = {
        key: copy.deepcopy(source[key])
        for key in ("items", "names", "seed", "schema_version", "software",
                    "initialization_checkpoint", "protected_sources", "E_baseline")
    }
    config["input_rows"] = source["input_rows"]
    if mixed:
        readiness = read(ROOT / "results/n_fit_baseline_v1/result.json")
        assert readiness["completed"] and readiness["fit_gate_passed"] and readiness["strict_reload_raw_exact"]
        mixed_source = ROOT / "configs/e13_newrows_development_v1/contract.json"
        previous = read(mixed_source)
        config["items"] = copy.deepcopy(previous["items"])
        config["input_rows"] = []
        config["mixed_data_source"] = {"path": str(mixed_source.relative_to(ROOT)), "sha256": sha(mixed_source)}
    config.update(
        purpose="five_image_trainability_sanity_check",
        source_contract={"path": str(source_path.relative_to(ROOT)), "sha256": sha(source_path)},
        max_steps=1000, evaluate_every=100, wall_limit_seconds=900,
        optimizer="AdamW", backbone_lr=1e-5, head_lr=1e-4, weight_decay=0,
        class_weights=None, loss="official CE + Dice + aux CE * 0.4; ignore255",
        precision="FP32", batch=1, input_long_side=960, stride=32, augmentation="none",
        trainable="all parameters including all 13 output rows; BN running statistics fixed",
        gate={"classes": [0, 10, 11], "aggregate_precision_recall_min": 0.95,
              "each_positive_paper_image_recall_min": 0.90,
              "paper_FP_fraction_on_valid_paper_absent_image_max": 0.01},
        max_real_forwards=1051, constructor_dummy_separate=True,
        independent_test=0, deployment_candidate=False,
        causal_scope="combined trainability baseline, not a single-factor comparison with C",
        runner_sha256=sha(Path(__file__)),
    )
    if mixed:
        config.update(purpose="36_train_2_seen_mixed_development", max_steps=720, evaluate_every=720,
                      epochs=20, max_real_forwards=759,
                      causal_scope="mixed-data development after trainability gate; fixed last20, no best selection",
                      preparation_fix="first preparation refused split=seen before directory creation or training; verifier now accepts train/seen, optimizer uses train IDs only")
    if balanced:
        audit_path = ROOT / "results/n_mixed_development_v1/supervision_audit.json"
        audit = read(audit_path)
        counts = np.asarray(audit["total_counts"]["input"], dtype=np.int64)
        weights = np.clip(np.sqrt(np.median(counts[counts > 0]) / np.maximum(counts, 1)), 1, 4)
        assert np.allclose(weights, audit["candidate_CE_weights"], rtol=0, atol=1e-12)
        config.update(
            purpose="36_train_2_seen_CE_class_balance_control",
            class_weights=weights.tolist(),
            weight_formula="clip(sqrt(median(nonzero training input counts)/count),1,4)",
            supervision_audit={"path": str(audit_path.relative_to(ROOT)), "sha256": sha(audit_path)},
            uniform_reference=[
                {"path": str(p.relative_to(ROOT)), "sha256": sha(p)}
                for p in (ROOT / "configs/n_mixed_development_v1/contract.json",
                          ROOT / "results/n_mixed_development_v1/result.json",
                          ROOT / "results/n_mixed_development_v1/steps.jsonl")
            ],
            causal_scope="vs cached uniform36: only main/aux CE target class weights differ; no new sampling or labels",
        )
    if expanded:
        manifest = read(ROOT / "data/curb_tree_annotation_v1/manifest.json")
        assert manifest["human_approved"] == 3 and manifest["training_allowed"]
        old_ids = {item["id"] for item in config["items"]}
        assert {item["id"] for item in manifest["items"]} == {"X02", "X11", "X21"}
        for item in manifest["items"]:
            assert item["id"] not in old_ids
            annotation = read(ROOT / item["annotation"])
            proof = read(ROOT / item["approval"])
            approval = next(r for r in proof["records"] if r["id"] == item["id"])
            assert annotation["human_review"]["status"] == "approved" and annotation["training_allowed"]
            assert sha(ROOT / item["annotation"]) == approval["annotation_sha256_after_review"]
            assert sha(ROOT / item["mask"]) == approval["mask_sha256"]
            new_item = {key: item[key] for key in ("id", "image", "mask", "annotation", "approval")}
            new_item.update(split="train", group="curb_tree_new3",
                            binding={key: sha(ROOT / item[key]) for key in ("image", "mask", "annotation", "approval")})
            config["items"].append(new_item)
        config.pop("preparation_fix", None)
        config.update(
            purpose="39_train_2_seen_supervision_expansion", max_steps=780,
            evaluate_every=780, max_real_forwards=822,
            new_approved_ids=["X02", "X11", "X21"],
            uniform_reference=[
                {"path": str(p.relative_to(ROOT)), "sha256": sha(p)}
                for p in (ROOT / "configs/n_mixed_development_v1/contract.json",
                          ROOT / "results/n_mixed_development_v1/result.json")
            ],
            causal_scope="same initialization and uniform-loss recipe, 20 exposures each; +3 approved partial images, +60 updates, shuffled order differs; compare old36/new3/seen2 separately",
        )
    if converge:
        reference = ROOT / "models/n_expanded39_development_v1/fitted_state.pt"
        config.update(
            purpose="39_image_convergence_check", epochs=80, max_steps=3120,
            evaluate_every=780, max_real_forwards=3285, wall_limit_seconds=1200,
            matched20_checkpoint={"path": str(reference.relative_to(ROOT)), "sha256": sha(reference)},
            early_stop_on_fit=False, save_interval_checkpoints=True,
            causal_scope="same recipe and first20 trajectory; fixed additional exposure up to80 epochs, no best selection by seen2",
        )
    if continuation:
        resume = ROOT / "models/n_convergence39_v1/epoch80.pt"
        config.update(purpose="mild_augmentation_continuation" if augment else "matched_continuation_control",
                      max_steps=780, evaluate_every=780, max_real_forwards=822, epochs=20,
                      resume_checkpoint={"path": str(resume.relative_to(ROOT)), "sha256": sha(resume)},
                      start_epoch=80, early_stop_on_fit=False, save_interval_checkpoints=False,
                      augmentation="horizontal_flip_p0.5_gain0.9_to1.1_offset+-0.03" if augment else "none",
                      causal_scope="two arms resume identical epoch80 model and optimizer, same20 epochs/order; augmentation is the only arm difference")
    if person:
        manifest = read(ROOT / "data/person_scale_pilot_r2/manifest.json")
        assert manifest["human_approved"] == 2 and manifest["training_allowed"]
        for item in manifest["items"]:
            assert item["id"] not in {x["id"] for x in config["items"]}
            annotation = read(ROOT / item["annotation"])
            assert annotation["human_review"]["status"] == "approved" and annotation["training_allowed"]
            config["items"].append(copy.deepcopy(item))
        config.update(purpose="41_image_person_r2_expansion", epochs=80, max_steps=3280,
                      evaluate_every=820, max_real_forwards=3453, wall_limit_seconds=1200,
                      early_stop_on_fit=False, save_interval_checkpoints=True, expected_train=41,
                      added_person_ids=["X12", "X16"],
                      causal_scope="same unaugmented 80 epoch recipe as39 baseline; +2 approved r2 images, +160 updates and shuffled order differs; old39/new2/seen2 separate")
    if stable:
        resume = ROOT / "models/n_person43_development_v1/epoch60.pt"
        config.update(purpose="person43_epoch60_lower_lr_control", epochs=20, max_steps=820,
                      evaluate_every=820, max_real_forwards=864, start_epoch=60,
                      resume_checkpoint={"path": str(resume.relative_to(ROOT)), "sha256": sha(resume)},
                      resume_steps=2460, resume_lr_factor=0.1,
                      effective_backbone_lr=1e-6, effective_head_lr=1e-5,
                      save_interval_checkpoints=False, early_stop_on_fit=False,
                      causal_scope="same epoch60 model/AdamW and next20 epoch order as cached person43 epoch80; only LR groups multiply0.1")
    if cosine:
        config.update(purpose="person43_cosine_lr_schedule", lr_schedule="cosine",
                      min_lr_factor=0.1,
                      causal_scope="same person43 80 epoch initialization/data/order/loss; only LR curve changes from constant to cosine factor1_to0.1")
    if distance:
        manifest = read(ROOT / "data/person_distance_annotation_v1/manifest.json")
        assert manifest["human_approved"] == 3 and manifest["training_allowed"]
        for item in manifest["items"]:
            assert item["id"] not in {x["id"] for x in config["items"]}
            annotation = read(ROOT / item["annotation"])
            assert annotation["human_review"]["status"] == "approved" and annotation["training_allowed"]
            config["items"].append({k: copy.deepcopy(item[k]) for k in
                                    ("id", "image", "mask", "annotation", "approval", "split", "group", "binding")})
        resume = ROOT / "models/n_person43_cosine_v1/epoch80.pt"
        config.update(purpose="approved_distance3_lowLR_refinement", epochs=20, max_steps=880,
                      evaluate_every=880, max_real_forwards=927, start_epoch=80,
                      resume_checkpoint={"path": str(resume.relative_to(ROOT)), "sha256": sha(resume)},
                      resume_steps=3280, resume_lr_factor=1.0, expected_train=44,
                      effective_backbone_lr=1e-6, effective_head_lr=1e-5,
                      save_interval_checkpoints=False, early_stop_on_fit=False,
                      added_distance_ids=["P01", "P02", "P03"],
                      causal_scope="resume cosine80 model and optimizer; add3 approved same-person frames, continue20 lowLR epochs; data/update/order change together, not single-factor data causality")
    if diversity:
        manifest = read(ROOT / "data/person_diversity_annotation_v1/manifest.json")
        assert manifest["human_approved"] == 2 and manifest["training_allowed"]
        for item in manifest["items"]:
            assert item["id"] not in {x["id"] for x in config["items"]}
            annotation = read(ROOT / item["annotation"])
            assert annotation["human_review"]["status"] == "approved" and annotation["training_allowed"]
            config["items"].append({k: copy.deepcopy(item[k]) for k in
                                    ("id", "image", "mask", "annotation", "approval", "split", "group", "binding")})
        config.update(purpose="approved_person_diversity_lowLR_refinement", max_steps=920,
                      evaluate_every=920, max_real_forwards=969, expected_train=46,
                      added_diversity_ids=["X19", "X20"],
                      causal_scope="same cosine80 model/optimizer/lowLR as distance3 arm; 46train20 epochs vs44train20, data/order/update count differ, compare same old44 and new2 separately")
    if USE_AWAKE_BUDGET:
        assert os.name == "nt"
        awake_seconds()
        config["active_limit_seconds"] = config.pop("wall_limit_seconds")
        config["budget_clock"] = "Windows QueryUnbiasedInterruptTime, excludes sleep/hibernation"
        config["retry_reason"] = "first run slept about21min, wall budget expired after114updates; original failure preserved"
    verify(config)
    for directory in (CFG, OUT, WEIGHTS):
        directory.mkdir(parents=True)
    save(CFG / "contract.json", config)
    # 保存本次执行源码，后续复用入口时仍能追溯已经完成的实验。
    (OUT / "executed_source.py").write_bytes(Path(__file__).read_bytes())
    return config


def verify(config):
    coverage_gate = ROOT / "configs/annotation_coverage_revision_v2/status.json"
    if coverage_gate.exists() and read(coverage_gate).get("training_allowed") is not True:
        raise RuntimeError("标注覆盖与语义一致性复核尚未完成，暂停新增训练")
    for key in ("initialization_checkpoint", "protected_sources", "source_contract"):
        value = config[key]
        assert sha(ROOT / value["path"]) == value["sha256"]
    baseline = config["E_baseline"]
    assert sha(ROOT / baseline["checkpoint"]) == baseline["sha256"]
    for item in config["items"]:
        assert item["split"] in {"train", "seen"}
        assert all(sha(ROOT / item[key]) == value for key, value in item["binding"].items())
    for value in config.get("uniform_reference", []) + ([config["supervision_audit"]] if "supervision_audit" in config else []):
        assert sha(ROOT / value["path"]) == value["sha256"]
    for value in config.get("spatial_roi_masks", {}).values():
        assert sha(ROOT / value["path"]) == value["sha256"]


def evaluate(model, data, config, result):
    import torch

    model.eval()
    rows, masks, first_raw = [], {}, None
    for item in config["items"]:
        sid = item["id"]
        x, _, tx, gt = data[sid]
        with torch.inference_mode():
            raw = model(x)
        result["real_image_forwards"] += 1
        assert torch.isfinite(raw).all()
        raw = raw[0].cpu().numpy()
        if first_raw is None:
            first_raw = raw.copy()
        pred = continuous(raw, tx).argmax(2).astype(np.uint8)
        masks[sid] = pred
        valid = gt != 255
        cm = np.bincount(13 * gt[valid].astype(np.int64) + pred[valid], minlength=169).reshape(13, 13)
        rows.append({"id": sid, "split": item["split"], "fine13": summarize(cm), "transform": tx,
                     "paper_FP_on_GT5_10": int(cm[5, 11] + cm[10, 11])})
    by_split = {}
    for split in sorted({r["split"] for r in rows}):
        cm = sum((np.asarray(r["fine13"]["confusion_matrix"]) for r in rows if r["split"] == split),
                 np.zeros((13, 13), np.int64))
        by_split[split] = summarize(cm)
    summary = by_split["train"]
    gate = config["gate"]
    passed = all(
        summary["classes"][cid][metric] is not None
        and summary["classes"][cid][metric] >= gate["aggregate_precision_recall_min"]
        for cid in gate["classes"] for metric in ("precision", "recall")
    )
    for row in rows:
        if row["split"] != "train":
            continue
        paper = row["fine13"]["classes"][11]
        if paper["GT"]:
            passed &= paper["recall"] >= gate["each_positive_paper_image_recall_min"]
        else:
            passed &= paper["FP"] / row["fine13"]["valid_pixels"] <= gate["paper_FP_fraction_on_valid_paper_absent_image_max"]
    return {"step": result["optimizer_steps"], "rows": rows, "summary": summary, "by_split": by_split,
            "fit_gate_passed": bool(passed)}, masks, first_raw


def main(mixed=False, balanced=False, expanded=False, converge=False, continuation=False, augment=False, person=False, stable=False, cosine=False, distance=False, diversity=False):
    config = prepare(mixed, balanced, expanded, converge, continuation, augment, person, stable, cosine, distance, diversity)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics.nn.tasks import BaseModel
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
    from ultralytics.utils.loss import SemanticSegmentationLoss

    result = {"completed": False, "optimizer_steps": 0, "real_image_forwards": 0,
              "constructor_dummy_forwards": 0, "contract_sha256": sha(CFG / "contract.json"),
              "default_changed": False, "independent_test": 0}
    started = time.perf_counter()
    active_started = awake_seconds() if USE_AWAKE_BUDGET else started
    try:
        assert {k: metadata.version(k) for k in config["software"]} == config["software"]
        torch.set_num_threads(4)
        cv2.setNumThreads(2)
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        init = torch.load(ROOT / config["initialization_checkpoint"]["path"], map_location="cpu", weights_only=False)
        trainer = object.__new__(SemanticSegmentationTrainer)
        trainer.data = {"nc": 13, "channels": 3, "names": config["names"]}
        trainer.args = SimpleNamespace(cls_remap=False)
        original_forward = BaseModel.forward

        def count_dummy(self, x, *args, **kwargs):
            assert x.device.type == "cpu" and tuple(x.shape) == (1, 3, 256, 256)
            result["constructor_dummy_forwards"] += 1
            return original_forward(self, x, *args, **kwargs)

        BaseModel.forward = count_dummy
        try:
            model = trainer.get_model(cfg=copy.deepcopy(init["yaml"]), verbose=False)
        finally:
            BaseModel.forward = original_forward
        model.load_state_dict(init["state_dict"], strict=True)
        model.args = SimpleNamespace(data=config["schema_version"])
        model.names = {int(k): v for k, v in config["names"].items()}
        model.model[-1].export = False
        model.to("cuda").float()
        params = dict(model.named_parameters())
        head_only = config.get("trainable_policy") == "output_head_only"
        for key, parameter in params.items():
            parameter.requires_grad_(not head_only or key in HEAD)
        fixed_rows = config.get("fixed_output_rows", [])
        if fixed_rows:
            assert head_only and not config.get("resume_checkpoint")
            row_index = torch.tensor(fixed_rows, device="cuda", dtype=torch.long)
            for key in HEAD:
                params[key].register_hook(lambda grad: grad.clone().index_fill_(0, row_index, 0))
        model.class_weights = (torch.tensor(config["class_weights"], device="cuda", dtype=torch.float32)
                               if config["class_weights"] is not None else None)
        criterion = SemanticSegmentationLoss(model)
        assert ((criterion.ce.weight is None) if model.class_weights is None
                else torch.equal(criterion.ce.weight, model.class_weights))
        reference_criterion = None
        if "spatial_roi_masks" in config:
            from spatial_semantic_loss_v1 import SpatialSemanticLoss, check_unit_weight_equivalence
            reference_criterion = criterion
            criterion = SpatialSemanticLoss(model)
        groups = [
            {"params": [p for k, p in params.items() if not k.startswith("model.17.")], "lr": config["backbone_lr"]},
            {"params": [p for k, p in params.items() if k.startswith("model.17.")], "lr": config["head_lr"]},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=0)
        if continuation or stable or distance or config.get("resume_checkpoint"):
            resume = config["resume_checkpoint"]
            assert sha(ROOT / resume["path"]) == resume["sha256"]
            checkpoint = torch.load(ROOT / resume["path"], map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            expected_step = config.get("resume_steps", 3120)
            assert checkpoint["steps"] == expected_step
            for index, group in enumerate(optimizer.param_groups):
                if "resume_target_lrs" in config:
                    group["lr"] = config["resume_target_lrs"][index]
                else:
                    group["lr"] *= config.get("resume_lr_factor", 1.0)
            result["resumed_optimizer_step"] = expected_step
            result["source_checkpoint_local_steps"] = expected_step
            step_values = [float(v["step"]) for v in optimizer.state.values() if "step" in v]
            result["restored_parameter_step_range"] = [min(step_values), max(step_values)] if step_values else []
        base_lrs = [g["lr"] for g in optimizer.param_groups]
        data, aligned, roi_weights, roi_counts = {}, [], {}, {}
        prior_inputs = {x["id"]: x for x in config["input_rows"]}
        for item in config["items"]:
            array, mask, tx = pair(item)
            if item["id"] in prior_inputs:
                previous = prior_inputs[item["id"]]
                assert hashlib.sha256(mask.tobytes()).hexdigest() == previous["training_mask_sha256"]
                assert tx == previous["transform"]
            gt = np.asarray(Image.open(ROOT / item["mask"]))
            data[item["id"]] = (torch.from_numpy(array).to("cuda"),
                                torch.from_numpy(mask.astype(np.int32)[None]).to("cuda"), tx, gt)
            if reference_criterion is not None:
                binary = np.zeros(mask.shape, np.uint8)
                if item["id"] in config["spatial_roi_masks"]:
                    original_roi = np.asarray(Image.open(ROOT / config["spatial_roi_masks"][item["id"]]["path"]))
                    assert original_roi.shape == gt.shape and set(np.unique(original_roi)) <= {0, 1}
                    nh, nw = tx["valid_hw"]
                    top, left = tx["pad_top_left"]
                    binary[top:top+nh, left:left+nw] = cv2.resize(original_roi, (nw,nh), interpolation=cv2.INTER_NEAREST)
                selected = (binary != 0) & (mask != 255)
                weights = np.ones(mask.shape, np.float32)
                weights[selected] = config["spatial_roi_factor"]
                roi_weights[item["id"]] = torch.from_numpy(weights[None]).to("cuda")
                roi_counts[item["id"]] = int(selected.sum())
            aligned.append({"id": item["id"], "split": item["split"], "transform": tx,
                            "approved_source_hashes_checked": True,
                            "valid_input_pixels": int((mask != 255).sum())})
        save(OUT / "preparation.json", {"data_alignment_passed": True, "rows": aligned,
             "trainable_parameters": sum(p.numel() for p in params.values() if p.requires_grad),
             "total_parameters": sum(p.numel() for p in params.values()), "optimizer_initial_lrs": base_lrs,
             "device": torch.cuda.get_device_name(), "software": config["software"]})
        history, window = [], []
        initial_fixed_logits = None
        if fixed_rows:
            model.eval()
            with torch.inference_mode():
                initial_fixed_logits = model(data[config["items"][0]["id"]][0])[0, fixed_rows].cpu().numpy()
            result["real_image_forwards"] += 1
        train_ids = [x["id"] for x in config["items"] if x["split"] == "train"]
        ids = train_ids.copy()
        if mixed:
            expected_train = config.get("expected_train", 39 if expanded else 36)
            assert len(train_ids) == expected_train and sum(x["split"] == "seen" for x in config["items"]) == 2
        weight_note = "训练像素统计导出的有上限CE类权重" if balanced else "无额外类权重"
        scope_note = "仅最终输出层可学习，通用特征冻结" if head_only else "完整n可学习"
        print(f"准备通过：{len(train_ids)}张训练图；{scope_note}，{weight_note}，无衰减。", flush=True)
        with (OUT / "steps.jsonl").open("x", encoding="utf-8") as stream:
            for step in range(1, config["max_steps"] + 1):
                budget_elapsed = awake_seconds() - active_started if USE_AWAKE_BUDGET else time.perf_counter() - started
                budget_limit = config["active_limit_seconds"] if USE_AWAKE_BUDGET else config["wall_limit_seconds"]
                assert budget_elapsed < budget_limit, "达到运行时间上限"
                if cosine:
                    progress = (step - 1) / (config["max_steps"] - 1)
                    factor = config["min_lr_factor"] + (1 - config["min_lr_factor"]) * (1 + math.cos(math.pi * progress)) / 2
                    for group, initial_lr in zip(optimizer.param_groups, base_lrs):
                        group["lr"] = initial_lr * factor
                if (step - 1) % len(ids) == 0:
                    ids = train_ids.copy()
                    random.Random(config["seed"] + config.get("start_epoch", 0) + (step - 1) // len(ids)).shuffle(ids)
                sid = ids[(step - 1) % len(ids)]
                model.train()
                # 小batch不更新BN统计，仿射参数仍可学习。
                for module in model.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()
                x, target, _, _ = data[sid]
                augmentation_record = None
                if augment:
                    rng = random.Random(config["seed"] + 100000 + step)
                    flip, gain, offset = rng.random() < 0.5, rng.uniform(.9, 1.1), rng.uniform(-.03, .03)
                    if flip:
                        x, target = x.flip(-1), target.flip(-1)
                    x = (x * gain + offset).clamp(0, 1)
                    augmentation_record = {"flip": flip, "gain": gain, "offset": offset}
                optimizer.zero_grad(set_to_none=True)
                predictions = model(x)
                result["real_image_forwards"] += 1
                batch = {"semantic_mask": target}
                if reference_criterion is not None:
                    if step == 1:
                        gate = check_unit_weight_equivalence(predictions, target, criterion, reference_criterion)
                        save(OUT / "unit_weight_equivalence.json", gate)
                    batch["roi_weights"] = roi_weights[sid]
                loss, parts = criterion(predictions, batch)
                assert torch.isfinite(loss)
                loss.backward()
                grad_norm = None
                if stable:
                    # 只观测梯度范数，不裁剪、不改变本次更新。
                    norms = [torch.linalg.vector_norm(p.grad.detach().float())
                             for p in params.values() if p.grad is not None]
                    grad_norm = float(torch.linalg.vector_norm(torch.stack(norms)))
                    assert np.isfinite(grad_norm)
                if step == 1 or step % 100 == 0:
                    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params.values())
                    if head_only:
                        assert all(p.grad is None for k, p in params.items() if k not in HEAD)
                    else:
                        assert params["model.0.conv.weight"].grad.abs().sum() > 0
                    assert params["model.17.classifier.1.weight"].grad.abs().sum() > 0
                optimizer.step()
                result["optimizer_steps"] = step
                row = {"step": step, "id": sid, "loss": float(loss.detach()),
                       "parts": {k: float(v) for k, v in parts.items()}}
                if augmentation_record:
                    row["augmentation"] = augmentation_record
                if reference_criterion is not None:
                    row["roi_weighted_valid_input_pixels"] = roi_counts[sid]
                if stable:
                    row["unclipped_grad_norm"] = grad_norm
                    row["actual_lrs"] = [g["lr"] for g in optimizer.param_groups]
                    row["global_step"] = config["resume_steps"] + step
                elif cosine:
                    row["actual_lrs"] = [g["lr"] for g in optimizer.param_groups]
                window.append(row)
                stream.write(json.dumps(row) + "\n")
                del predictions, loss
                if step % config["evaluate_every"] == 0:
                    measurement, masks, first_raw = evaluate(model, data, config, result)
                    measurement["mean_training_loss_last_interval"] = float(np.mean([r["loss"] for r in window]))
                    history.append(measurement)
                    window.clear()
                    save(OUT / "history.json", history)
                    stream.flush()
                    scores = measurement["summary"]["classes"]
                    print(json.dumps({"step": step, "fit_passed": measurement["fit_gate_passed"],
                          "P_R": {str(i): [round(scores[i][m], 4) if scores[i][m] is not None else None
                                             for m in ("precision", "recall")] for i in (0, 10, 11)}}, ensure_ascii=False), flush=True)
                    if config.get("save_interval_checkpoints"):
                        snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        if step == 780 and "matched20_checkpoint" in config:
                            reference = config["matched20_checkpoint"]
                            assert sha(ROOT / reference["path"]) == reference["sha256"]
                            old_state = torch.load(ROOT / reference["path"], map_location="cpu", weights_only=False)["state_dict"]
                            assert all(torch.equal(v, old_state[k]) for k, v in snapshot.items()), "前20轮轨迹未复现"
                            result["first20_state_matches_prior_exact"] = True
                        torch.save({"state_dict": snapshot, "optimizer": optimizer.state_dict(),
                                    "yaml": init["yaml"], "names": model.names, "steps": step,
                                    "contract_sha256": result["contract_sha256"], "role": "development_only"},
                                   WEIGHTS / f"epoch{step // len(train_ids)}.pt")
                        for sid, pred in masks.items():
                            directory = OUT / f"epoch{step // len(train_ids)}"
                            directory.mkdir(exist_ok=True)
                            Image.fromarray(pred).save(directory / f"{sid}.png")
                    if measurement["fit_gate_passed"] and config.get("early_stop_on_fit", True):
                        break

        # 只保存末次实际检查点，重载一图核对即可。
        model.eval()
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        result["backbone_updated"] = not torch.equal(state["model.0.conv.weight"], init["state_dict"]["model.0.conv.weight"])
        result["head_updated"] = not torch.equal(state["model.17.classifier.1.weight"], init["state_dict"]["model.17.classifier.1.weight"])
        assert result["head_updated"] and result["backbone_updated"] != head_only
        if head_only:
            assert all(torch.equal(state[k], init["state_dict"][k]) for k in state if k not in HEAD)
            result["frozen_nonoutput_state_exact"] = True
        if fixed_rows:
            assert all(torch.equal(state[k][fixed_rows], init["state_dict"][k][fixed_rows]) for k in HEAD)
            assert np.allclose(initial_fixed_logits, first_raw[fixed_rows], rtol=1e-5, atol=1e-6)
            result["fixed_rows_raw_max_abs_difference"] = float(np.abs(initial_fixed_logits-first_raw[fixed_rows]).max())
            result["fixed_output_rows_exact"] = True
        assert all(torch.equal(v.detach().cpu(), init["state_dict"][k]) for k, v in model.named_buffers())
        weight_path = WEIGHTS / "fitted_state.pt"
        # 后续精修保留AdamW状态，避免为恢复优化器而重复训练。
        torch.save({"state_dict": state, "optimizer": optimizer.state_dict(), "yaml": init["yaml"], "names": model.names,
                    "source": config["initialization_checkpoint"], "contract_sha256": result["contract_sha256"],
                    "steps": result["optimizer_steps"], "role": config["purpose"] + "_not_deployment"}, weight_path)
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        with torch.inference_mode():
            reloaded = model(data[config["items"][0]["id"]][0])[0].cpu().numpy()
        result["real_image_forwards"] += 1
        assert np.array_equal(reloaded, first_raw)
        for sid, pred in masks.items():
            Image.fromarray(pred).save(OUT / f"{sid}.png")
        save(OUT / "metrics.json", measurement)
        verify(config)
        result.update(completed=True, fit_gate_passed=measurement["fit_gate_passed"],
                      strict_reload_raw_exact=True, BN_buffers_unchanged=True,
                      stop_reason=f"fixed_last{config['epochs']}" if mixed else (
                          "fit_gate_passed" if measurement["fit_gate_passed"] else "step_budget_exhausted"),
                      weights_sha256=sha(weight_path), elapsed_seconds=time.perf_counter() - started)
        assert result["real_image_forwards"] <= config["max_real_forwards"]
        save(OUT / "result.json", result)
        if USE_AWAKE_BUDGET:
            result["system_awake_elapsed_seconds"] = awake_seconds() - active_started
            save(OUT / "result.json", result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started)
        save(OUT / "result.json", result)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="五图拟合通过后，执行36训练＋2已看开发回归")
    parser.add_argument("--balanced", action="store_true", help="复用36训练基线，只改变有上限的CE类别权重")
    parser.add_argument("--expanded", action="store_true", help="新增三图真人批准后，执行39训练＋2已看开发回归")
    parser.add_argument("--converge", action="store_true", help="相同39图设置运行至固定80轮，检查收敛而非换模型")
    parser.add_argument("--continuation-control", action="store_true", help="从80轮模型及optimizer继续20轮，无增强对照")
    parser.add_argument("--augment", action="store_true", help="从相同80轮状态继续20轮轻度增强")
    parser.add_argument("--person-r2", action="store_true", help="已审r2两图加入41训练/2开发，固定80轮")
    parser.add_argument("--stable-person", action="store_true", help="从人物实验60轮恢复，LR降为十分之一的20轮对照")
    parser.add_argument("--cosine-person", action="store_true", help="同41图完整80轮，单独验证余弦学习率衰减")
    parser.add_argument("--distance-refine", action="store_true", help="已审尺度三图加入，从余弦80轮状态低LR精修20轮")
    parser.add_argument("--diversity-refine", action="store_true", help="已审不同外观两图加入，同余弦80轮起点低LR精修20轮")
    parser.add_argument("--awake-budget", action="store_true", help="Windows重试按清醒时间计预算，保留原失败目录")
    parser.add_argument("--job-config", type=Path, help="使用已准备的固定配置，复用统一训练循环")
    args = parser.parse_args()
    if args.job_config is not None:
        assert not any((args.mixed, args.balanced, args.expanded, args.converge,
                        args.continuation_control, args.augment, args.person_r2,
                        args.stable_person, args.cosine_person, args.distance_refine,
                        args.diversity_refine, args.awake_budget))
        EXTERNAL_JOB = args.job_config.resolve()
        job = read(EXTERNAL_JOB)
        for key, parent in (("config_directory", "configs"), ("result_directory", "results"),
                            ("weight_directory", "models")):
            assert (ROOT / job[key]).resolve().is_relative_to((ROOT / parent).resolve())
        CFG, OUT, WEIGHTS = [ROOT / job[k] for k in
                             ("config_directory", "result_directory", "weight_directory")]
        USE_AWAKE_BUDGET = "active_limit_seconds" in job
        main(mixed=True, cosine=job.get("lr_schedule") == "cosine")
        raise SystemExit(0)
    assert sum((args.mixed, args.balanced, args.expanded, args.converge, args.continuation_control, args.augment, args.person_r2, args.stable_person, args.cosine_person, args.distance_refine, args.diversity_refine)) <= 1, "每次只执行一种实验设置"
    if args.mixed:
        CFG = ROOT / "configs/n_mixed_development_v1"
        OUT = ROOT / "results/n_mixed_development_v1"
        WEIGHTS = ROOT / "models/n_mixed_development_v1"
    elif args.balanced:
        CFG = ROOT / "configs/n_balanced_development_v1"
        OUT = ROOT / "results/n_balanced_development_v1"
        WEIGHTS = ROOT / "models/n_balanced_development_v1"
    elif args.expanded:
        CFG = ROOT / "configs/n_expanded39_development_v1"
        OUT = ROOT / "results/n_expanded39_development_v1"
        WEIGHTS = ROOT / "models/n_expanded39_development_v1"
    elif args.converge:
        CFG = ROOT / "configs/n_convergence39_v1"
        OUT = ROOT / "results/n_convergence39_v1"
        WEIGHTS = ROOT / "models/n_convergence39_v1"
    continuation = args.continuation_control or args.augment
    if continuation:
        name = "n_mild_augment_v1" if args.augment else "n_continuation_control_v1"
        CFG, OUT, WEIGHTS = ROOT / "configs" / name, ROOT / "results" / name, ROOT / "models" / name
    if args.person_r2:
        name = "n_person43_development_v1"
        CFG, OUT, WEIGHTS = ROOT / "configs" / name, ROOT / "results" / name, ROOT / "models" / name
    if args.stable_person:
        name = "n_person43_stability_v1"
        CFG, OUT, WEIGHTS = ROOT / "configs" / name, ROOT / "results" / name, ROOT / "models" / name
    if args.cosine_person:
        name = "n_person43_cosine_v1"
        CFG, OUT, WEIGHTS = ROOT / "configs" / name, ROOT / "results" / name, ROOT / "models" / name
    if args.distance_refine:
        name = "n_distance46_refine_v1"
        CFG, OUT, WEIGHTS = ROOT / "configs" / name, ROOT / "results" / name, ROOT / "models" / name
    if args.diversity_refine:
        name = "n_diversity48_refine_v1"
        CFG, OUT, WEIGHTS = ROOT / "configs" / name, ROOT / "results" / name, ROOT / "models" / name
    person = args.person_r2 or args.stable_person or args.cosine_person or args.distance_refine or args.diversity_refine
    if args.awake_budget:
        assert args.diversity_refine, "当前只用于多样性失败轮的有界重试"
        USE_AWAKE_BUDGET = True
        name = "n_diversity48_refine_v1_r2"
        CFG, OUT, WEIGHTS = ROOT / "configs" / name, ROOT / "results" / name, ROOT / "models" / name
    main(args.mixed or args.balanced or args.expanded or args.converge or continuation or person,
         args.balanced, args.expanded or args.converge or continuation or person, args.converge,
         continuation, args.augment, person, args.stable_person, args.cosine_person,
         args.distance_refine or args.diversity_refine, args.diversity_refine)

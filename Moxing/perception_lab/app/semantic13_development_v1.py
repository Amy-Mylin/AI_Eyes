"""十三类单候选开发小试：固定20轮600步，分组报告，保护庭院素材。"""

import argparse
import copy
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from annotation_pilot_v1 import rasterize, region_mask, review_is_current
from semantic13_smoke_v1 import pair, verify_inputs
from semantic10_metrics_v1 import boundary_counts, summarize_boundary

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/semantic13_development_v1"
OUT = ROOT / "results/semantic13_development_v1"
MODELS = ROOT / "models/semantic13_development_v1"
HEAD = {"model.17.classifier.1.weight", "model.17.classifier.1.bias",
        "model.17.aux_head.1.weight", "model.17.aux_head.1.bias"}
BACK = np.arange(256, dtype=np.uint8)
BACK[10], BACK[11], BACK[12] = 5, 5, 8


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    if CFG.exists() or OUT.exists() or MODELS.exists():
        raise FileExistsError("已有本轮产物，不覆盖或追加实验")
    previous = read(ROOT / "configs/semantic13_smoke_v1/contract.json")
    assert read(ROOT / "results/semantic13_smoke_v1/result.json")["engineering_pass"]
    verify_inputs(previous)
    items = copy.deepcopy(previous["items"])
    for item in items:
        item["group"] = "old_train26" if item["split"] == "train" else "seen_dev2"
    manifest = read(ROOT / "data/phone_annotation_pilot_20261104/manifest.json")
    event_path = ROOT / manifest["approval_event"]
    proof = read(event_path)
    assert manifest["human_review"] == "approved" and len(manifest["items"]) == 4
    protected_path = ROOT / "data/xiamen_capture_incoming/phone_originals_20261104/scene_groups.json"
    protected = read(protected_path)
    for source in manifest["items"]:
        a_path, m_path = ROOT / source["annotation"], ROOT / source["mask"]
        a = read(a_path)
        row = next(x for x in proof["records"] if x["id"] == source["id"])
        assert review_is_current(a) and sha(a_path) == row["annotation_sha256_after_review"]
        assert sha(m_path) == row["mask_sha256"]
        assert source["video_id"] in protected["train_development_candidate_ids"]
        assert source["video_id"] not in protected["protected_scene_ids"]
        item = {"id": source["id"], "split": "train", "group": "new_train4",
                "image": source["working_image"], "mask": source["mask"], "annotation": source["annotation"],
                "approval": event_path.relative_to(ROOT).as_posix(), "source_video_id": source["video_id"],
                "capture_round": source["capture_round"], "supervision": "partial_valid_pixels_only"}
        item["binding"] = {k: sha(ROOT / item[k]) for k in ["image", "mask", "annotation", "approval"]}
        assert np.array_equal(rasterize(a, Image.open(ROOT / item["image"]).size), np.asarray(Image.open(m_path)))
        items.append(item)
    train = [x["id"] for x in items if x["split"] == "train"]
    assert len(items) == 32 and len(train) == 30
    totals = np.zeros(13, np.int64)
    audits = []
    for item in items:
        _, target, tx = pair(item)
        truth = np.asarray(Image.open(ROOT / item["mask"]))
        count = np.bincount(target[target != 255], minlength=13)
        if item["split"] == "train":
            totals += count
        audits.append({"id": item["id"], "group": item["group"], "working_valid_pixels": int((truth != 255).sum()),
                       "input_class_pixels": count.tolist(), "transform": tx})
    assert all(totals > 0), "每个输出类都须有实际训练正例"
    config = {k: copy.deepcopy(previous[k]) for k in ["model", "nc", "schema_version", "names", "source",
              "license_scope", "precision", "optimizer", "lr", "weight_decay", "loss", "loss_source", "software"]}
    config.update(
        purpose="single_bounded_development_candidate", small_training_allowed=True, formal_training_complete=False,
        execution_basis="原用户任务授权试标/链路通过后做n小规模训练；新4张已批准；本配置准入仅覆盖本次600步开发小试",
        seed=20261101, epochs=20, max_optimizer_steps=600, batch=1, long_side=960, stride=32,
        warmup_epochs=2, warmup_steps=60, full_network_steps=540, warmup_parameter_keys=sorted(HEAD),
        optimizer_all_parameters_from_start=True, preserve_optimizer_state_on_unfreeze=True,
        batch_norm="freeze_running_statistics_train_affine", class_weights=None, roi_weights=False,
        augmentation="none", lr_schedule="constant", initialization="fresh_ADE150_not_E_or_smoke",
        evaluation_epochs=[0, 20], primary_checkpoint="last_epoch20", select_best_by_seen=False,
        train_ids=train, seen_dev_ids=["X01", "X14"], independent_test=[], items=items,
        paper_box_positive_train_images=2, paper_box_scope="同一纸箱布置的两视角局部标注，只报告训练拟合",
        protected_sources={"path": protected_path.relative_to(ROOT).as_posix(), "sha256": sha(protected_path),
                           "ids": protected["protected_scene_ids"], "used_for_training_or_selection": False},
        E_baseline={"checkpoint": "models/head_warmup_development_v1/stage_E/last_epoch20.pt",
                    "sha256": sha(ROOT / "models/head_warmup_development_v1/stage_E/last_epoch20.pt"),
                    "cached28_manifest": "results/head_warmup_development_v1/stage_E/artifact_manifest.json",
                    "new_E_forwards": 4},
        wall_time_limit_seconds=1200, stop_on_nonfinite_or_oom=True, no_automatic_extension=True,
        no_default_change=True, no_independent_generalization_claim=True,
        label_flag_scope="源标注training_allowed=false保留历史整体准入状态；本次独立配置已核标签、来源及许可，仅准入有界开发，不放行完整训练/产品验收",
    )
    CFG.mkdir(parents=True)
    OUT.mkdir(parents=True)
    save(CFG / "contract.json", config)
    save(OUT / "admission.json", {"passed": True, "human_reviewed": 32, "train": 30, "seen_dev": 2,
         "independent_test": 0, "training_class_pixels": totals.tolist(), "rows": audits,
         "small_training_allowed": True, "formal_training_complete": False,
         "contract_sha256": sha(CFG / "contract.json")})
    print(json.dumps({"prepared": True, "train": 30, "seen_dev": 2, "max_steps": 600,
                      "train_class_pixels": totals.tolist()}, ensure_ascii=False))


def summarize(cm):
    gt, pred, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    rows = []
    for i in range(len(cm)):
        union = int(gt[i] + pred[i] - tp[i])
        rows.append({"id": i, "TP": int(tp[i]), "FP": int(pred[i] - tp[i]), "FN": int(gt[i] - tp[i]),
                     "GT": int(gt[i]), "predicted": int(pred[i]),
                     "recall": float(tp[i] / gt[i]) if gt[i] else None,
                     "precision": float(tp[i] / pred[i]) if pred[i] else None,
                     "iou": float(tp[i] / union) if union else None})
    supported = [r["id"] for r in rows if r["GT"]]
    def frac(a, b):
        return {"numerator": int(a), "denominator": int(b), "fraction": float(a / b) if b else None}
    return {"valid_pixels": int(cm.sum()), "confusion_matrix": cm.tolist(), "classes": rows,
            "GT_supported_classes": supported,
            "GT_supported_miou": float(np.mean([rows[i]["iou"] for i in supported])),
            "ground_precision": rows[0]["precision"], "ground_recall": rows[0]["recall"],
            "road_to_ground": frac(cm[1, 0], gt[1]), "stairs_to_ground": frac(cm[3, 0], gt[3]),
            "curb_to_ground": frac(cm[4, 0], gt[4])}


def risk_counts(annotation, truth, prediction):
    owner = np.full(truth.shape, -1, np.int16)
    ids = [x["id"] for x in annotation["regions"]]
    for i, region in enumerate(annotation["regions"]):
        owner[region_mask(region, (truth.shape[1], truth.shape[0]))] = i
    rows = []
    for risk in annotation.get("risk_regions", []):
        expected = risk["expected_class_ids"]
        selected = np.isin(owner, [ids.index(x) for x in risk["region_ids"]])
        selected &= region_mask(risk, (truth.shape[1], truth.shape[0])) & (truth != 255) & np.isin(truth, expected)
        n = int(selected.sum())
        rows.append({"id": risk["id"], "risk_type": risk.get("risk_type"), "target_pixels": n,
                     "fine_correct": int(((prediction == truth) & selected).sum()),
                     "parent_correct": int(((BACK[prediction] == BACK[truth]) & selected).sum()),
                     "as_ground": int(((prediction == 0) & selected & (truth != 0)).sum()),
                     "scope": "关联区域最终可见像素；忽略和孔洞排除，不是碰撞事件"})
    return rows


def restore(raw, tx):
    ih, iw = tx["tensor_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    h, w = tx["reference_hw"]
    full = cv2.resize(raw, (iw, ih), interpolation=cv2.INTER_LINEAR)
    full = cv2.resize(full[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)
    assert np.isfinite(full).all()
    return full.argmax(2).astype(np.uint8)


def run():
    config = read(CFG / "contract.json")
    assert config["small_training_allowed"] and config["max_optimizer_steps"] == 600
    if (OUT / "execution_lock.json").exists() or MODELS.exists():
        raise FileExistsError("本次已启动，不追加轮数或覆盖结果")
    verify_inputs(config)
    assert sha(ROOT / config["protected_sources"]["path"]) == config["protected_sources"]["sha256"]
    MODELS.mkdir(parents=True)
    digest = sha(CFG / "contract.json")
    save(OUT / "execution_lock.json", {"contract_sha256": digest, "script_sha256": sha(Path(__file__))})
    (OUT / "executed_source.py").write_bytes(Path(__file__).read_bytes())
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    result = {"completed": False, "optimizer_steps": 0, "new_model_forwards": 0,
              "new_E_forwards": 0, "independent_test": 0, "default_changed": False, "contract_sha256": digest}
    start = time.perf_counter()
    try:
        import torch
        from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
        from ultralytics.utils.loss import SemanticSegmentationLoss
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
        assert torch.cuda.is_available()
        def build(nc, yaml, weights=None):
            trainer = object.__new__(SemanticSegmentationTrainer)
            trainer.data = {"nc": nc, "channels": 3, "names": {i: str(i) for i in range(nc)}}
            trainer.args = SimpleNamespace(cls_remap=False)
            model = trainer.get_model(cfg=copy.deepcopy(yaml), weights=weights, verbose=False)
            model.args = SimpleNamespace(data=config["schema_version"])
            model.model[-1].export = False
            return model
        ckpt = torch.load(ROOT / config["source"]["path"], map_location="cpu", weights_only=False)
        pretrained = (ckpt.get("ema") or ckpt["model"]).float().cpu()
        model = build(13, pretrained.yaml, pretrained)
        model.names = {int(k): v for k, v in config["names"].items()}
        origin, target = pretrained.state_dict(), model.state_dict()
        same = [k for k in target if k in origin and target[k].shape == origin[k].shape]
        reset = {k for k in target if k in origin and target[k].shape != origin[k].shape}
        assert len(same) == 360 and reset == HEAD
        assert all(torch.equal(target[k], origin[k]) for k in same)
        result["pretrained_copy"] = {"same_shape_exact": 360, "new_output_tensors": sorted(reset)}
        del pretrained, ckpt, origin, target
        model.to("cuda").float()
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        parameters = dict(model.named_parameters())
        bn_keys = [k for k in initial if k not in parameters]
        criterion = SemanticSegmentationLoss(model)
        assert criterion.nc == 13 and criterion.ce.weight is None
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        torch.cuda.reset_peak_memory_stats()

        def predict(m, item, counter):
            array, _, tx = pair(item)
            with torch.inference_mode():
                raw = m(torch.from_numpy(array).to("cuda"))
            result[counter] += 1
            raw = raw[0] if isinstance(raw, tuple) else raw
            assert raw.ndim == 4 and torch.isfinite(raw).all()
            return restore(raw[0].float().cpu().numpy().transpose(1, 2, 0), tx)

        def evaluate(label, m=None, E_cache=False):
            folder = OUT / label
            folder.mkdir()
            nc = 10 if E_cache else 13
            groups = {g: {"fine": np.zeros((nc, nc), np.int64), "parent": np.zeros((10, 10), np.int64), "boundary": None}
                      for g in ["old_train26", "new_train4", "seen_dev2"]}
            rows = []
            cache_manifest = read(ROOT / config["E_baseline"]["cached28_manifest"]) if E_cache else []
            cache_hash = {str(Path(r["path"])): r["sha256"] for r in cache_manifest}
            for item in config["items"]:
                truth = np.asarray(Image.open(ROOT / item["mask"]))
                if E_cache and item["group"] != "new_train4":
                    split = "train_development_diagnostic" if item["split"] == "train" else "seen_dev_holdout"
                    p = ROOT / "results/head_warmup_development_v1/stage_E/diagnostics/epoch_20" / split / f"{item['id']}.png"
                    assert sha(p) == cache_hash[str(p.relative_to(ROOT))]
                    pred = np.asarray(Image.open(p))
                else:
                    pred = predict(m, item, "new_E_forwards" if E_cache else "new_model_forwards")
                assert pred.shape == truth.shape and set(np.unique(pred)) <= set(range(nc))
                Image.fromarray(pred).save(folder / f"{item['id']}.png")
                valid = truth != 255
                gt = BACK[truth] if E_cache else truth
                fine = np.bincount(nc * gt[valid].astype(np.int64) + pred[valid], minlength=nc*nc).reshape(nc, nc)
                parent = np.bincount(10 * BACK[truth][valid].astype(np.int64) + BACK[pred][valid], minlength=100).reshape(10,10)
                boundary = boundary_counts(BACK[truth], BACK[pred])
                g = groups[item["group"]]
                g["fine"] += fine
                g["parent"] += parent
                g["boundary"] = boundary if g["boundary"] is None else {k: g["boundary"][k] + v for k, v in boundary.items()}
                a = read(ROOT / item["annotation"])
                roi_pred = pred
                if E_cache:
                    a = copy.deepcopy(a)
                    for reg in a["regions"]:
                        reg["class_id"] = int(BACK[reg["class_id"]])
                    for roi in a["risk_regions"]:
                        roi["expected_class_ids"] = sorted({int(BACK[i]) for i in roi["expected_class_ids"]})
                rows.append({"id": item["id"], "group": item["group"], "fine": None if E_cache else summarize(fine),
                             "parent10": summarize(parent), "risks": risk_counts(a, BACK[truth] if E_cache else truth, roi_pred),
                             "prediction_sha256": sha(folder / f"{item['id']}.png")})
            summary = {name: {"fine13": None if E_cache else summarize(g["fine"]),
                              "parent10": summarize(g["parent"]), "parent_boundary": summarize_boundary(g["boundary"])}
                       for name, g in groups.items()}
            value = {"label": label, "groups": summary, "images": rows,
                     "scope": "仅有效标注像素；新4局部监督，纸箱只在训练图；seen2无纸箱GT；独立测试0"}
            save(folder / "metrics.json", value)
            return value

        model.eval()
        evaluate("initial13", model)
        E_path = ROOT / config["E_baseline"]["checkpoint"]
        assert sha(E_path) == config["E_baseline"]["sha256"]
        E_ckpt = torch.load(E_path, map_location="cpu", weights_only=False)
        E = build(10, E_ckpt["yaml"])
        E.load_state_dict(E_ckpt["state_dict"], strict=True)
        E.to("cuda").float().eval()
        evaluate("E_parent_reference", E, True)
        del E, E_ckpt
        torch.cuda.empty_cache()
        epoch_rows = []
        with (OUT / "steps.jsonl").open("x", encoding="utf-8") as log:
            for epoch in range(1, 21):
                verify_inputs(config)
                assert sha(CFG / "contract.json") == digest
                assert sha(ROOT / config["protected_sources"]["path"]) == config["protected_sources"]["sha256"]
                warm = epoch <= 2
                for name, parameter in parameters.items():
                    parameter.requires_grad_(not warm or name in HEAD)
                model.train()
                for module in model.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()
                ids = config["train_ids"].copy()
                random.Random(config["seed"] + epoch).shuffle(ids)
                lookup = {x["id"]: x for x in config["items"]}
                losses = []
                valid_sum = 0
                for sid in ids:
                    if time.perf_counter() - start > config["wall_time_limit_seconds"]:
                        raise TimeoutError("超过有界运行时间，停止")
                    assert result["optimizer_steps"] < 600
                    item = lookup[sid]
                    array, mask, _ = pair(item)
                    optimizer.zero_grad(set_to_none=True)
                    preds = model(torch.from_numpy(array).to("cuda"))
                    result["new_model_forwards"] += 1
                    loss, parts = criterion(preds, {"semantic_mask": torch.from_numpy(mask.astype(np.int32)[None]).to("cuda")})
                    assert torch.isfinite(loss) and float(loss.detach()) > 0
                    loss.backward()
                    grads = [p.grad for p in parameters.values() if p.grad is not None]
                    assert grads and all(torch.isfinite(g).all() for g in grads)
                    assert sum(float(g.abs().sum()) for g in grads) > 0
                    optimizer.step()
                    result["optimizer_steps"] += 1
                    value = float(loss.detach())
                    losses.append(value)
                    valid_sum += int((mask != 255).sum())
                    log.write(json.dumps({"step": result["optimizer_steps"], "epoch": epoch, "id": sid,
                              "phase": "output_warmup" if warm else "full_network", "loss": value,
                              "parts": {k: float(v) for k,v in parts.items()}, "valid_pixels": int((mask!=255).sum()),
                              "training_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()}, ensure_ascii=False) + "\n")
                    del preds, loss, grads
                log.flush()
                state = model.state_dict()
                assert all(torch.equal(state[k].detach().cpu(), initial[k]) for k in bn_keys)
                if epoch == 2:
                    assert result["optimizer_steps"] == 60
                    assert all(torch.equal(state[k].detach().cpu(), initial[k]) for k in initial if k not in HEAD)
                    result["warmup_non_output_exact"] = True
                    result["optimizer_head_state_present_at_unfreeze"] = all(parameters[k] in optimizer.state for k in HEAD)
                epoch_rows.append({"epoch": epoch, "steps": 30, "cumulative_steps": result["optimizer_steps"],
                                   "phase": "output_warmup" if warm else "full_network",
                                   "mean_loss_per_image": float(np.mean(losses)), "input_valid_pixels": valid_sum})
                save(OUT / "epochs.json", epoch_rows)
                save(OUT / "progress.json", epoch_rows[-1])
                print(json.dumps(epoch_rows[-1], ensure_ascii=False), flush=True)
        assert result["optimizer_steps"] == 600
        model.eval()
        evaluate("last20", model)
        after = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        assert all(torch.equal(after[k], initial[k]) for k in bn_keys)
        result["parameter_tensors_changed"] = sum(not torch.equal(initial[k], after[k]) for k in parameters)
        p = MODELS / "last_epoch20.pt"
        torch.save({"state_dict": after, "yaml": model.yaml, "names": model.names,
                    "schema_version": config["schema_version"], "epoch": 20, "trained_optimizer_steps": 600,
                    "source_pretrained_sha256": config["source"]["sha256"], "contract_sha256": digest,
                    "artifact_role": "development_candidate_not_default"}, p)
        loaded = torch.load(p, map_location="cpu", weights_only=False)
        clone = build(13, loaded["yaml"])
        clone.load_state_dict(loaded["state_dict"], strict=True)
        clone.to("cuda").eval()
        probe = next(x for x in config["items"] if x["id"] == "N04A01")
        a = predict(model, probe, "new_model_forwards")
        b = predict(clone, probe, "new_model_forwards")
        assert np.array_equal(a,b)
        assert all(torch.equal(v.detach().cpu(), loaded["state_dict"][k]) for k,v in clone.state_dict().items())
        result.update(completed=True, engineering_pass=True, strict_reload_state_exact=True,
                      reload_original_mask_exact=True, buffer_tensors_changed=0,
                      checkpoint=p.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(p), checkpoint_bytes=p.stat().st_size,
                      gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      elapsed_seconds=time.perf_counter()-start)
        verify_inputs(config)
        assert sha(E_path) == config["E_baseline"]["sha256"]
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter()-start)
        save(OUT / "result.json", result)
        raise
    save(OUT / "result.json", result)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    if a.prepare==a.run:
        p.error("选择--prepare或--run")
    prepare() if a.prepare else run()

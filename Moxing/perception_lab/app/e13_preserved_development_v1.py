"""E保留初始化的受控开发对照；其余流程源自上轮已执行代码。"""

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
from semantic13_smoke_v1 import pair, verify_inputs as verify_basic_inputs
from semantic10_metrics_v1 import boundary_counts, summarize_boundary

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/e13_preserved_development_v1"
OUT = ROOT / "results/e13_preserved_development_v1"
MODELS = ROOT / "models/e13_preserved_development_v1"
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


def verify_inputs(config):
    verify_basic_inputs(config)
    init = config["initialization_checkpoint"]
    assert sha(ROOT / init["path"]) == init["sha256"]
    assert sha(ROOT / init["gate_path"]) == init["gate_sha256"]
    assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
    assert sha(ROOT / config["E_reference_metrics"]["path"]) == config["E_reference_metrics"]["sha256"]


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
        # 架构构造后以已过门槛的E整套状态覆盖，不沿用随机输出初态。
        init = torch.load(ROOT / config["initialization_checkpoint"]["path"], map_location="cpu", weights_only=False)
        assert init["source_E_sha256"] == config["E_baseline"]["sha256"]
        assert init["row_mapping"] == list(range(10)) + [5, 5, 8]
        model.load_state_dict(init["state_dict"], strict=True)
        assert all(torch.equal(v, init["state_dict"][k]) for k, v in model.state_dict().items())
        result["pretrained_copy"]["role"] = "architecture_construction_before_E_state_override"
        result["initialization"] = config["initialization"]
        result["prior_project_optimizer_steps"] = 520
        result["E_expanded_state_exact"] = True
        del init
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
        # 同一批数据和GT复用32份E输出；只检查新初始化，不重跑E推理。
        reference_dir = (ROOT / config["E_reference_metrics"]["path"]).parent
        differences = []
        for item in config["items"]:
            old_path = reference_dir / f"{item['id']}.png"
            old = np.asarray(Image.open(old_path))
            new = np.asarray(Image.open(OUT / "initial13" / f"{item['id']}.png"))
            assert old.shape == new.shape
            differences.append({"id": item["id"], "different_pixels": int((old != BACK[new]).sum()),
                                "original_pixels": int(old.size), "E_prediction_sha256": sha(old_path)})
        save(OUT / "initial_parent_gate.json", {"rows": differences,
             "passed": all(x["different_pixels"] == 0 for x in differences)})
        assert all(x["different_pixels"] == 0 for x in differences), "初态父类硬分类未保住，停止在更新前"
        result["initial_parent_gate_all32"] = True
        result["reused_E_predictions"] = 32
        # 与前轮构造相同E模型以保留训练开始前的随机数消耗，不作前向。
        E_ckpt = torch.load(E_path, map_location="cpu", weights_only=False)
        E = build(10, E_ckpt["yaml"])
        E.load_state_dict(E_ckpt["state_dict"], strict=True)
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
    run()

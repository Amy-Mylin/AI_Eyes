"""只优化已保留E的十三类输出新三行；固定720步，冻结不变量失败即停。"""

import copy
import hashlib
import importlib.metadata as metadata
import json
import os
import random
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from e13_preserved_development_v1 import BACK, HEAD, ROOT, read, restore, risk_counts, save, sha, summarize
from semantic13_smoke_v1 import pair, verify_inputs as verify_basic_inputs
from semantic10_metrics_v1 import boundary_counts, summarize_boundary

CFG = ROOT / "configs/e13_newrows_development_v1"
OUT = ROOT / "results/e13_newrows_development_v1"
MODELS = ROOT / "models/e13_newrows_development_v1"


def verify_inputs(config):
    verify_basic_inputs(config)
    for record in [config["initialization_checkpoint"], config["input_manifest"],
                   config["E_reference_metrics"], config["previous_contract"], config["protected_sources"]]:
        assert sha(ROOT / record["path"]) == record["sha256"]
    init = config["initialization_checkpoint"]
    assert sha(ROOT / init["gate_path"]) == init["gate_sha256"]
    assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
    assert {k: metadata.version(k) for k in config["software"]} == config["software"]
    assert not any(x["id"] in config["protected_sources"]["ids"] for x in config["items"])


def row_step(optimizer, parameters, lr, decay):
    import torch
    # AdamW组内衰减为0，避免旧行即使梯度为0仍被缩放；只手动衰减新行。
    assert all(g["weight_decay"] == 0 for g in optimizer.param_groups)
    with torch.no_grad():
        for p in parameters:
            assert p.grad is not None and torch.count_nonzero(p.grad[:10]) == 0
            p[10:13].mul_(1 - lr * decay)
    optimizer.step()
    for p in parameters:
        assert torch.count_nonzero(optimizer.state[p]["exp_avg"][:10]) == 0
        assert torch.count_nonzero(optimizer.state[p]["exp_avg_sq"][:10]) == 0


def optimizer_gate():
    import torch
    start = torch.arange(1, 27, dtype=torch.float32).reshape(13, 2)
    ordinary = torch.nn.Parameter(start.clone())
    standard = torch.optim.AdamW([ordinary], lr=1e-4, weight_decay=.01)
    ordinary.grad = torch.zeros_like(ordinary)
    standard.step()
    assert not torch.equal(ordinary[:10], start[:10])
    safe = torch.nn.Parameter(start.clone())
    controlled = torch.optim.AdamW([safe], lr=1e-4, weight_decay=0)
    for _ in range(3):
        safe.grad = torch.ones_like(safe)
        safe.grad[:10].zero_()
        row_step(controlled, [safe], 1e-4, .01)
        assert torch.equal(safe[:10], start[:10])
    assert not torch.equal(safe[10:], start[10:])
    # 与独立的三行AdamW正向参照一致，既不冻结新行，也不丢掉新行衰减。
    reference = torch.nn.Parameter(start[10:].clone())
    reference_opt = torch.optim.AdamW([reference], lr=1e-4, weight_decay=.01)
    for _ in range(3):
        reference.grad = torch.ones_like(reference)
        reference_opt.step()
    assert torch.equal(safe[10:], reference)
    value = {"passed": True, "ordinary_zero_grad_old_rows_changed": True,
             "controlled_old_rows_exact_after_3_steps": True, "new_rows_equal_independent_AdamW": True,
             "old_moments_zero": True, "model_forwards": 0}
    save(OUT / "optimizer_invariant_gate.json", value)


def run():
    config = read(CFG / "contract.json")
    assert config["small_training_allowed"] and config["max_optimizer_steps"] == 720
    assert config["trainable_rows"] == [10, 11, 12] and set(config["trainable_parameter_keys"]) == HEAD
    assert config["seed"] == 20261101 and len(config["train_ids"]) == 36 and len(config["items"]) == 38
    assert not MODELS.exists() and not (OUT / "execution_lock.json").exists(), "已启动过，禁止覆盖/重启/加轮"
    verify_inputs(config)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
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
    optimizer_gate()
    MODELS.mkdir(parents=True)
    digest = sha(CFG / "contract.json")
    save(OUT / "execution_lock.json", {"contract_sha256": digest, "script_sha256": sha(Path(__file__))})
    (OUT / "executed_source.py").write_bytes(Path(__file__).read_bytes())
    result = {"completed": False, "optimizer_steps": 0, "new_model_forwards": 0, "new_E_forwards": 0,
              "reused_E_predictions": 32, "independent_test": 0, "default_changed": False,
              "contract_sha256": digest, "prior_project_optimizer_steps": 520}
    start = time.perf_counter()
    try:
        def build(nc, yaml):
            trainer = object.__new__(SemanticSegmentationTrainer)
            trainer.data = {"nc": nc, "channels": 3, "names": {i: str(i) for i in range(nc)}}
            trainer.args = SimpleNamespace(cls_remap=False)
            m = trainer.get_model(cfg=copy.deepcopy(yaml), verbose=False)
            m.args = SimpleNamespace(data=config["schema_version"])
            m.model[-1].export = False
            return m
        init = torch.load(ROOT / config["initialization_checkpoint"]["path"], map_location="cpu", weights_only=False)
        assert init["source_E_sha256"] == config["E_baseline"]["sha256"]
        assert init["row_mapping"] == list(range(10)) + [5, 5, 8]
        model = build(13, init["yaml"])
        model.load_state_dict(init["state_dict"], strict=True)
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        assert all(torch.equal(v, init["state_dict"][k]) for k, v in initial.items())
        model.names = {int(k): v for k, v in config["names"].items()}
        model.to("cuda").float()
        parameters = dict(model.named_parameters())
        for name, p in parameters.items():
            p.requires_grad_(name in HEAD)
        assert {k for k, p in parameters.items() if p.requires_grad} == HEAD
        head_parameters = [parameters[k] for k in sorted(HEAD)]
        for p in head_parameters:
            assert p.shape[0] == 13
            def mask_old(grad):
                grad = grad.clone()
                grad[:10].zero_()
                return grad
            p.register_hook(mask_old)
        model.class_weights = torch.tensor(config["class_weights"], device="cuda", dtype=torch.float32)
        criterion = SemanticSegmentationLoss(model)
        assert criterion.nc == 13 and criterion.ce.weight is not None
        assert torch.equal(criterion.ce.weight, model.class_weights)
        optimizer = torch.optim.AdamW(head_parameters, lr=config["lr"], weight_decay=0)
        torch.cuda.reset_peak_memory_stats()
        state_checks = []

        def state_gate(label):
            state = model.state_dict()
            non_output = [k for k in initial if k not in HEAD]
            assert all(torch.equal(state[k].detach().cpu(), initial[k]) for k in non_output), "非输出状态漂移，停止"
            assert all(torch.equal(state[k][:10].detach().cpu(), initial[k][:10]) for k in HEAD), "旧10行漂移，停止"
            for p in head_parameters:
                if p in optimizer.state:
                    assert all(torch.count_nonzero(optimizer.state[p][key][:10]) == 0 for key in ["exp_avg", "exp_avg_sq"])
            assert all(p.grad is None for k, p in parameters.items() if k not in HEAD)
            value = {"label": label, "step": result["optimizer_steps"], "non_output_tensors_exact": len(non_output),
                     "old10_rows_exact": True, "BN_and_all_buffers_exact": True, "old_optimizer_moments_zero": True}
            state_checks.append(value)
            save(OUT / "state_invariants.json", {"passed": True, "checks": state_checks})

        def predict(m, item, counter):
            array, _, tx = pair(item)
            with torch.inference_mode():
                raw = m(torch.from_numpy(array).to("cuda"))
            result[counter] += 1
            raw = raw[0] if isinstance(raw, tuple) else raw
            assert raw.ndim == 4 and torch.isfinite(raw).all()
            raw = raw[0].float().cpu().numpy()
            return restore(raw.transpose(1, 2, 0), tx), raw

        # 原32只读缓存；新增六张才执行E，不对保护素材推理。
        reference_dir = (ROOT / config["E_reference_metrics"]["path"]).parent
        reference_metrics = read(ROOT / config["E_reference_metrics"]["path"])
        reference_hashes = {x["id"]: x["prediction_sha256"] for x in reference_metrics["images"]}
        e_paths = {}
        for item in config["items"]:
            if item["group"] != "new_train6":
                path = reference_dir / f"{item['id']}.png"
                assert sha(path) == reference_hashes[item["id"]]
                e_paths[item["id"]] = path
        e_folder = OUT / "E_new6_reference"
        e_folder.mkdir()
        E_ckpt = torch.load(ROOT / config["E_baseline"]["checkpoint"], map_location="cpu", weights_only=False)
        E = build(10, E_ckpt["yaml"])
        E.load_state_dict(E_ckpt["state_dict"], strict=True)
        E.to("cuda").float().eval()
        for item in config["items"]:
            if item["group"] == "new_train6":
                pred, _ = predict(E, item, "new_E_forwards")
                path = e_folder / f"{item['id']}.png"
                Image.fromarray(pred).save(path)
                e_paths[item["id"]] = path
        del E, E_ckpt, init
        torch.cuda.empty_cache()
        save(OUT / "E_reference_manifest.json", [{"id": sid, "path": p.relative_to(ROOT).as_posix(),
                                                  "sha256": sha(p)} for sid, p in e_paths.items()])
        initial_logits, logit_rows, subset_rows = {}, [], []

        def evaluate(label, use_E=False):
            folder = OUT / label
            folder.mkdir()
            nc = 10 if use_E else 13
            groups = {g: {"fine": np.zeros((nc, nc), np.int64), "parent": np.zeros((10, 10), np.int64),
                          "boundary": None} for g in config["data_groups"]}
            rows = []
            for item in config["items"]:
                sid = item["id"]
                truth = np.asarray(Image.open(ROOT / item["mask"]))
                E_mask = np.asarray(Image.open(e_paths[sid]))
                if use_E:
                    pred = E_mask
                else:
                    pred, raw = predict(model, item, "new_model_forwards")
                    old = raw[:10].copy()
                    if label == "initial13":
                        initial_logits[sid] = old
                        assert np.array_equal(BACK[pred], E_mask), f"{sid}初态父类未保留E，停止"
                    else:
                        original = initial_logits[sid]
                        row = {"id": sid, "shape": list(old.shape), "array_equal": bool(np.array_equal(old, original)),
                               "max_absolute_difference": float(np.max(np.abs(old - original))),
                               "initial_raw_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
                               "last_raw_sha256": hashlib.sha256(old.tobytes()).hexdigest()}
                        logit_rows.append(row)
                        assert row["array_equal"], "旧10行logits数值漂移，停止"
                        added = int(((pred == 0) & (E_mask != 0)).sum())
                        subset_rows.append({"id": sid, "added_ground_pixels": added,
                            "E_ground_pixels_all": int((E_mask == 0).sum()), "final_ground_pixels_all": int((pred == 0).sum()),
                            "E_ground_removed_all": int(((E_mask == 0) & (pred != 0)).sum())})
                        assert added == 0, "ground非E子集，停止"
                    Image.fromarray(pred).save(folder / f"{sid}.png")
                assert pred.shape == truth.shape and set(np.unique(pred)) <= set(range(nc))
                valid = truth != 255
                gt = BACK[truth] if use_E else truth
                fine = np.bincount(nc * gt[valid].astype(np.int64) + pred[valid], minlength=nc*nc).reshape(nc, nc)
                parent = np.bincount(10 * BACK[truth][valid].astype(np.int64) + BACK[pred][valid], minlength=100).reshape(10, 10)
                boundary = boundary_counts(BACK[truth], BACK[pred])
                group = groups[item["group"]]
                group["fine"] += fine
                group["parent"] += parent
                group["boundary"] = boundary if group["boundary"] is None else {k: group["boundary"][k] + v for k, v in boundary.items()}
                a = read(ROOT / item["annotation"])
                if use_E:
                    a = copy.deepcopy(a)
                    for r in a["regions"]:
                        r["class_id"] = int(BACK[r["class_id"]])
                    for r in a["risk_regions"]:
                        r["expected_class_ids"] = sorted({int(BACK[c]) for c in r["expected_class_ids"]})
                rows.append({"id": sid, "group": item["group"], "fine": None if use_E else summarize(fine),
                    "parent10": summarize(parent), "risks": risk_counts(a, gt, pred),
                    "prediction_sha256": sha(e_paths[sid] if use_E else folder / f"{sid}.png")})
            value = {"label": label, "groups": {g: {"fine13": None if use_E else summarize(v["fine"]),
                "parent10": summarize(v["parent"]), "parent_boundary": summarize_boundary(v["boundary"])} for g, v in groups.items()},
                "images": rows, "scope": "有效GT相同，255排除；36训练＋seen2开发诊断，独立test0"}
            save(folder / "metrics.json", value)
            return value

        model.eval()
        evaluate("E_parent_reference", True)
        evaluate("initial13")
        np.savez_compressed(OUT / "initial_old10_raw_logits.npz", **initial_logits)
        probes = [{"id": sid, "shape": list(raw.shape), "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                   "sample_rows10_cols3": raw[:, [0, raw.shape[1] // 2, raw.shape[1] - 1],
                                                [0, raw.shape[2] // 2, raw.shape[2] - 1]].tolist()}
                  for sid, raw in initial_logits.items()]
        save(OUT / "initial_parent_gate.json", {"passed": True, "images": 38, "all_parent_masks_equal_E": True,
             "old10_raw_probe": probes, "raw_archive_sha256": sha(OUT / "initial_old10_raw_logits.npz")})
        state_gate("before_first_step")
        print("起始门槛通过：38图父类mask=E；旧10行raw已保存。", flush=True)
        train_start = time.perf_counter()
        epochs = []
        lookup = {x["id"]: x for x in config["items"]}
        with (OUT / "steps.jsonl").open("x", encoding="utf-8") as log:
            for epoch in range(1, 21):
                verify_inputs(config)
                assert sha(CFG / "contract.json") == digest
                model.train()
                for module in model.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()
                ids = config["train_ids"].copy()
                random.Random(config["seed"] + epoch).shuffle(ids)
                losses = []
                for sid in ids:
                    assert result["optimizer_steps"] < 720
                    if time.perf_counter() - train_start > config["wall_time_limit_seconds"]:
                        raise TimeoutError("训练计时超过20分钟，停止；不重启或延长")
                    array, mask, _ = pair(lookup[sid])
                    optimizer.zero_grad(set_to_none=True)
                    preds = model(torch.from_numpy(array).to("cuda"))
                    result["new_model_forwards"] += 1
                    assert isinstance(preds, tuple) and len(preds) == 2
                    loss, parts = criterion(preds, {"semantic_mask": torch.from_numpy(mask.astype(np.int32)[None]).to("cuda")})
                    assert torch.isfinite(loss) and float(loss.detach()) > 0
                    loss.backward()
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head_parameters)
                    assert sum(float(p.grad[10:].abs().sum()) for p in head_parameters) > 0
                    row_step(optimizer, head_parameters, config["lr"], config["new_rows_decoupled_weight_decay"])
                    result["optimizer_steps"] += 1
                    if result["optimizer_steps"] == 1:
                        state_gate("after_first_step")
                    losses.append(float(loss.detach()))
                    log.write(json.dumps({"step": result["optimizer_steps"], "epoch": epoch, "id": sid,
                        "phase": "new_rows_only", "loss": losses[-1], "parts": {k: float(v) for k, v in parts.items()},
                        "valid_pixels": int((mask != 255).sum()), "training_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()}) + "\n")
                    del preds, loss
                log.flush()
                state_gate(f"epoch_{epoch}")
                epochs.append({"epoch": epoch, "steps": 36, "cumulative_steps": result["optimizer_steps"],
                               "mean_loss_per_image": float(np.mean(losses)), "training_seconds": time.perf_counter() - train_start})
                save(OUT / "epochs.json", epochs)
                save(OUT / "progress.json", epochs[-1])
                print(json.dumps(epochs[-1]), flush=True)
        result["training_elapsed_seconds"] = time.perf_counter() - train_start
        assert result["optimizer_steps"] == 720
        model.eval()
        evaluate("last20")
        save(OUT / "final_old10_logits_gate.json", {"passed": True, "rows": logit_rows})
        save(OUT / "ground_subset_gate.json", {"passed": True, "rows": subset_rows,
             "scope": "仅证明新类别竞争不会增加E地面；地面召回下降和障碍误报须另外评价"})
        state_gate("final")
        after = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        changes = []
        for key in sorted(HEAD):
            changes.append({"key": key, "rows": [{"row": i,
                "changed_values": int(torch.count_nonzero(after[key][i] != initial[key][i])),
                "max_abs_change": float((after[key][i] - initial[key][i]).abs().max())} for i in range(13)]})
        save(OUT / "output_row_changes.json", changes)
        p = MODELS / "last_epoch20.pt"
        torch.save({"state_dict": after, "yaml": model.yaml, "names": model.names, "schema_version": config["schema_version"],
            "epoch": 20, "trained_optimizer_steps": 720, "prior_project_optimizer_steps": 520,
            "source_E_sha256": config["E_baseline"]["sha256"], "initialization_sha256": config["initialization_checkpoint"]["sha256"],
            "contract_sha256": digest, "artifact_role": "development_candidate_not_default"}, p)
        loaded = torch.load(p, map_location="cpu", weights_only=False)
        clone = build(13, loaded["yaml"])
        clone.load_state_dict(loaded["state_dict"], strict=True)
        assert all(torch.equal(v, after[k]) for k, v in clone.state_dict().items())
        clone.to("cuda").eval()
        probe = lookup["N04A01"]
        reloaded, _ = predict(clone, probe, "new_model_forwards")
        assert np.array_equal(reloaded, np.asarray(Image.open(OUT / "last20/N04A01.png")))
        verify_inputs(config)
        result.update(completed=True, engineering_pass=True, initial_all38_parent_equal_E=True,
            final_all38_old10_raw_exact=True, final_all38_ground_subset_E=True,
            non_output_tensors_changed=0, old_output_rows_changed=0, buffer_tensors_changed=0,
            parameter_tensors_changed=sum(not torch.equal(initial[k], after[k]) for k in parameters),
            strict_reload_state_exact=True, strict_reload_original_mask_exact=True,
            checkpoint=p.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(p), checkpoint_bytes=p.stat().st_size,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            elapsed_seconds=time.perf_counter() - start)
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - start)
        save(OUT / "result.json", result)
        raise
    save(OUT / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()

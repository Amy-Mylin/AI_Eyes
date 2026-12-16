"""五图父5开放与冻结配对小拟合；复用既有数据、loss、恢复和评价口径。"""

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

from diagnose_e13_newrows_logits_v1 import describe
from e13_newrows_development_v1 import verify_inputs as verify_source
from e13_preserved_development_v1 import BACK, HEAD, ROOT, read, save, sha, summarize
from semantic13_smoke_v1 import pair

CFG = ROOT / "configs/parent5_fit_probe_v1"
OUT = ROOT / "results/parent5_fit_probe_v1"
SOURCE_CFG = ROOT / "configs/e13_newrows_development_v1/contract.json"
IDS = ["N04A01", "N04A02", "N04B01", "N04B02", "N04B05"]
CACHE = ROOT / "results/e13_newrows_development_v1"


def continuous(raw, tx):
    ih, iw = tx["tensor_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    h, w = tx["reference_hw"]
    full = cv2.resize(raw.transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(full[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)


def prepare():
    assert not CFG.exists() and not OUT.exists(), "配对实验已准备或运行，禁止覆盖/重开"
    source = read(SOURCE_CFG)
    verify_source(source)
    items = [copy.deepcopy(next(x for x in source["items"] if x["id"] == sid)) for sid in IDS]
    assert all(x["split"] == "train" for x in items)
    gate = read(CACHE / "initial_parent_gate.json")
    assert gate["passed"] and gate["all_parent_masks_equal_E"]
    assert sha(CACHE / "initial_old10_raw_logits.npz") == gate["raw_archive_sha256"]
    assert source["initialization_checkpoint"]["sha256"] == "80b60ed295b6194eb9518045586b7a49a5e4152bc65e765cb0cea30bc3647528"
    masks = {x["id"]: x["prediction_sha256"] for x in read(CACHE / "initial13/metrics.json")["images"]}
    probes = {x["id"]: x for x in gate["old10_raw_probe"]}
    paper, negative = 0, 0
    input_rows = []
    references = []
    for item in items:
        gt = np.asarray(Image.open(ROOT / item["mask"]))
        paper += int((gt == 11).sum())
        negative += int(np.isin(gt, [5, 10]).sum())
        _, mask, tx = pair(item)
        input_rows.append({"id": item["id"], "GT_paper": int((gt == 11).sum()),
            "GT5_10_negative": int(np.isin(gt, [5, 10]).sum()), "valid_input_pixels": int((mask != 255).sum()),
            "training_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(), "transform": tx})
        path = CACHE / "initial13" / f"{item['id']}.png"
        assert sha(path) == masks[item["id"]]
        references.append({"id": item["id"], "mask": path.relative_to(ROOT).as_posix(),
                           "mask_sha256": sha(path), "old10_raw_sha256": probes[item["id"]]["sha256"]})
    assert paper == 223664 and negative == 833239
    config = {"purpose": "paired_five_training_image_parent5_constraint_probe_not_deployment",
        "source_contract": {"path": SOURCE_CFG.relative_to(ROOT).as_posix(), "sha256": sha(SOURCE_CFG)},
        "initialization_checkpoint": source["initialization_checkpoint"], "E_baseline": source["E_baseline"],
        "protected_sources": source["protected_sources"], "names": source["names"], "schema_version": source["schema_version"],
        "software": source["software"], "loss_source": source["loss_source"], "class_weights": source["class_weights"],
        "class_weight_origin": "原36训练输入计数；不使用五图重算或seen2选择", "class_weight_derivation": source["class_weight_derivation"],
        "items": items, "train_ids": IDS, "arms": {"A": [10, 11, 12], "B": [5, 10, 11, 12]},
        "trainable_parameter_keys": sorted(HEAD), "seed": 20261101, "epochs_per_arm": 20, "steps_per_arm": 100,
        "total_training_steps": 200, "lr": 1e-4, "optimizer": "AdamW", "optimizer_weight_decay": 0,
        "allowed_rows_decoupled_decay": .01, "batch": 1, "precision": "FP32", "long_side": 960, "stride": 32,
        "augmentation": "none", "batch_norm": "all_parameters_and_buffers_frozen_except_allowed_output_rows",
        "loss": "同一SemanticSegmentationLoss主CE+Dice+aux0.4，ignore255，CE按有效目标权重和归一",
        "cache": {"old10_raw": (CACHE / "initial_old10_raw_logits.npz").relative_to(ROOT).as_posix(),
            "old10_raw_archive_sha256": gate["raw_archive_sha256"], "references": references,
            "baseline_reconstruction": "initial13完整raw=[旧10,旧5,旧5,旧8]；核原图argmax与已存initial13 mask完全相同"},
        "original_GT_paper_pixels": paper, "original_valid_GT5_10_pixels": negative, "input_rows": input_rows,
        "max_real_image_forwards": 217, "initial_real_forwards_planned": 0, "final_forwards_planned": 10,
        "reload_forwards_planned": 2, "wall_time_limit_per_arm_seconds": 600,
        "no_best_selection_or_extension": True, "independent_test": 0, "default_change": False,
        "causal_scope": "仅本次A/B之间父5允许行集合差异；不得与历史36图720步单变量比较",
        "source_dependencies": [{"path": f"app/{p}", "sha256": sha(ROOT / "app" / p)} for p in [
            "semantic13_smoke_v1.py", "e13_preserved_development_v1.py", "e13_newrows_development_v1.py",
            "diagnose_e13_newrows_logits_v1.py"]], "runner_sha256": sha(Path(__file__))}
    CFG.mkdir(parents=True)
    OUT.mkdir(parents=True)
    save(CFG / "contract.json", config)
    return config


def run():
    config = prepare()
    digest = sha(CFG / "contract.json")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics.nn.tasks import BaseModel
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
    from ultralytics.utils.loss import SemanticSegmentationLoss
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    result = {"completed": False, "contract_sha256": digest, "new_training_steps": 0, "real_image_forwards": 0,
              "initial_real_image_forwards": 0, "constructor_dummy_forward_calls": [], "arms": {},
              "independent_test": 0, "default_changed": False, "third_training_started": False}
    save(OUT / "execution_lock.json", {"contract_sha256": digest, "runner_sha256": sha(Path(__file__))})
    start = time.perf_counter()

    def verify():
        assert sha(CFG / "contract.json") == digest and sha(Path(__file__)) == config["runner_sha256"]
        for r in [config["source_contract"], config["initialization_checkpoint"], config["protected_sources"]]:
            assert sha(ROOT / r["path"]) == r["sha256"]
        assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
        assert sha(Path(config["loss_source"]["path"])) == config["loss_source"]["sha256"]
        assert all(sha(ROOT / d["path"]) == d["sha256"] for d in config["source_dependencies"])
        for item in config["items"]:
            assert all(sha(ROOT / item[k]) == h for k, h in item["binding"].items())

    def make_model(init, arm):
        trainer = object.__new__(SemanticSegmentationTrainer)
        trainer.data = {"nc": 13, "channels": 3, "names": {i: str(i) for i in range(13)}}
        trainer.args = SimpleNamespace(cls_remap=False)
        original_forward = BaseModel.forward
        def record_dummy(self, x, *args, **kwargs):
            assert x.device.type == "cpu" and tuple(x.shape) == (1, 3, 256, 256) and torch.count_nonzero(x) == 0
            result["constructor_dummy_forward_calls"].append({"arm": arm, "shape": list(x.shape), "all_zero": True})
            return original_forward(self, x, *args, **kwargs)
        BaseModel.forward = record_dummy
        try:
            model = trainer.get_model(cfg=copy.deepcopy(init["yaml"]), verbose=False)
        finally:
            BaseModel.forward = original_forward
        model.args = SimpleNamespace(data=config["schema_version"])
        model.model[-1].export = False
        model.names = {int(k): v for k, v in config["names"].items()}
        model.load_state_dict(init["state_dict"], strict=True)
        assert all(torch.equal(v, init["state_dict"][k]) for k, v in model.state_dict().items())
        return model.to("cuda").float()

    def assess(raw, item, initial_mask):
        _, _, tx = pair(item)
        truth = np.asarray(Image.open(ROOT / item["mask"]))
        full = continuous(raw, tx)
        pred = full.argmax(2).astype(np.uint8)
        valid = truth != 255
        cm = np.bincount(13 * truth[valid].astype(np.int64) + pred[valid], minlength=169).reshape(13, 13)
        parent = np.zeros((10, 10), np.int64)
        for i in range(13):
            for j in range(13):
                parent[BACK[i], BACK[j]] += cm[i, j]
        logits = full[:, :, [5, 10, 11]]
        old, new = initial_mask == 0, pred == 0
        ground = {"E_ground_all": int(old.sum()), "E_ground_retained_all": int((old & new).sum()),
            "E_ground_valid": int((old & valid).sum()), "E_ground_retained_valid": int((old & new & valid).sum()),
            "lost_true_ground": int((old & ~new & (truth == 0)).sum()),
            "removed_false_ground": int((old & ~new & valid & (truth != 0)).sum()),
            "new_ground_all": int((~old & new).sum()), "new_ground_valid": int((~old & new & valid).sum()),
            "new_true_ground": int((~old & new & (truth == 0)).sum()),
            "new_false_ground": int((~old & new & valid & (truth != 0)).sum())}
        value = {"id": item["id"], "transform": tx, "fine13": summarize(cm), "parent10": summarize(parent),
            "paper_GT": int((truth == 11).sum()), "paper_TP": int(cm[11, 11]),
            "GT5_10_negative": int(np.isin(truth, [5, 10]).sum()), "paper_FP_on_GT5_10": int(cm[5, 11] + cm[10, 11]),
            "paper_FP_all_valid": int(cm[:, 11].sum() - cm[11, 11]), "ground": ground,
            "paper_margin": describe(logits[truth == 11]), "GT5_10_margin": describe(logits[np.isin(truth, [5, 10])])}
        return pred, value, logits[truth == 11].copy(), logits[np.isin(truth, [5, 10])].copy()

    def aggregate(rows, positive, negative):
        cm = sum((np.asarray(r["fine13"]["confusion_matrix"]) for r in rows), start=np.zeros((13, 13), np.int64))
        parent = sum((np.asarray(r["parent10"]["confusion_matrix"]) for r in rows), start=np.zeros((10, 10), np.int64))
        ground = {key: sum(r["ground"][key] for r in rows) for key in rows[0]["ground"]}
        ground["E_ground_retention_all_fraction"] = ground["E_ground_retained_all"] / ground["E_ground_all"]
        ground["E_ground_retention_valid_fraction"] = ground["E_ground_retained_valid"] / ground["E_ground_valid"]
        return {"fine13": summarize(cm), "parent10": summarize(parent), "ground": ground,
            **{k: sum(r[k] for r in rows) for k in ["paper_GT", "paper_TP", "GT5_10_negative", "paper_FP_on_GT5_10", "paper_FP_all_valid"]},
            "paper_margin": describe(np.concatenate(positive)), "GT5_10_margin": describe(np.concatenate(negative))}

    try:
        verify()
        assert {k: metadata.version(k) for k in config["software"]} == config["software"]
        init = torch.load(ROOT / config["initialization_checkpoint"]["path"], map_location="cpu", weights_only=False)
        assert init["row_mapping"] == list(range(10)) + [5, 5, 8]
        initial_raw, initial_masks = {}, {}
        with np.load(ROOT / config["cache"]["old10_raw"]) as arrays:
            for ref in config["cache"]["references"]:
                sid = ref["id"]
                old = arrays[sid]
                assert hashlib.sha256(old.tobytes()).hexdigest() == ref["old10_raw_sha256"]
                initial_raw[sid] = np.concatenate([old, old[[5, 5, 8]]], axis=0)
                initial_masks[sid] = np.asarray(Image.open(ROOT / ref["mask"]))
                assert sha(ROOT / ref["mask"]) == ref["mask_sha256"]
        base_rows, positives, negatives = [], [], []
        for item in config["items"]:
            pred, row, pos, neg = assess(initial_raw[item["id"]], item, initial_masks[item["id"]])
            assert np.array_equal(pred, initial_masks[item["id"]])
            base_rows.append(row)
            positives.append(pos)
            negatives.append(neg)
        baseline = {"rows": base_rows, "summary": aggregate(base_rows, positives, negatives), "new_real_image_forwards": 0}
        save(OUT / "initial_cache_metrics.json", baseline)
        print("准备门槛通过：初态5图mask/raw来源一致，纸箱223664／负例833239；基线新增前向0。", flush=True)
        step_pairs = {}
        for arm, allowed_rows in config["arms"].items():
            arm_start = time.perf_counter()
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            torch.cuda.manual_seed_all(config["seed"])
            model = make_model(init, arm)
            initial = init["state_dict"]
            params = dict(model.named_parameters())
            for key, parameter in params.items():
                parameter.requires_grad_(key in HEAD)
            allowed = torch.tensor(allowed_rows, device="cuda", dtype=torch.long)
            prohibited_rows = [i for i in range(13) if i not in allowed_rows]
            prohibited = torch.tensor(prohibited_rows, device="cuda", dtype=torch.long)
            heads = [params[k] for k in sorted(HEAD)]
            for p in heads:
                def mask_rows(grad):
                    return grad.clone().index_fill_(0, prohibited, 0)
                p.register_hook(mask_rows)
            model.class_weights = torch.tensor(config["class_weights"], device="cuda", dtype=torch.float32)
            criterion = SemanticSegmentationLoss(model)
            assert torch.equal(criterion.ce.weight, model.class_weights)
            optimizer = torch.optim.AdamW(heads, lr=config["lr"], weight_decay=0)
            folder = OUT / arm
            folder.mkdir()
            checks, steps = [], []
            arm_result = {"allowed_rows": allowed_rows, "optimizer_steps": 0, "real_image_forwards": 0,
                "dropout_modules": [k for k, m in model.named_modules() if isinstance(m, torch.nn.modules.dropout._DropoutNd)],
                "CPU_RNG_before_training_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                "CUDA_RNG_before_training_sha256": hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()}
            result["arms"][arm] = arm_result

            def invariant(label):
                state = model.state_dict()
                assert all(torch.equal(v.detach().cpu(), initial[k]) for k, v in state.items() if k not in HEAD)
                assert all(torch.equal(state[k][prohibited].detach().cpu(), initial[k][prohibited_rows]) for k in HEAD)
                assert all(p.grad is None for k, p in params.items() if k not in HEAD)
                for p in heads:
                    if p in optimizer.state:
                        assert all(torch.count_nonzero(optimizer.state[p][key][prohibited]) == 0 for key in ["exp_avg", "exp_avg_sq"])
                checks.append({"label": label, "step": arm_result["optimizer_steps"], "non_output_and_BN_exact": True,
                    "prohibited_rows_exact": True, "prohibited_optimizer_moments_zero": True})
                save(folder / "invariants.json", checks)

            invariant("initial")
            with (folder / "steps.jsonl").open("x", encoding="utf-8") as stream:
                for epoch in range(1, 21):
                    verify()
                    model.train()
                    for m in model.modules():
                        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                            m.eval()
                    ids = IDS.copy()
                    random.Random(config["seed"] + epoch).shuffle(ids)
                    for sid in ids:
                        if time.perf_counter() - arm_start > config["wall_time_limit_per_arm_seconds"]:
                            raise TimeoutError("单臂超过10分钟，停止且不重开")
                        assert arm_result["optimizer_steps"] < 100
                        item = next(x for x in config["items"] if x["id"] == sid)
                        array, mask, _ = pair(item)
                        optimizer.zero_grad(set_to_none=True)
                        preds = model(torch.from_numpy(array).to("cuda"))
                        arm_result["real_image_forwards"] += 1
                        result["real_image_forwards"] += 1
                        assert isinstance(preds, tuple) and len(preds) == 2
                        loss, parts = criterion(preds, {"semantic_mask": torch.from_numpy(mask.astype(np.int32)[None]).to("cuda")})
                        assert torch.isfinite(loss) and float(loss.detach()) > 0
                        loss.backward()
                        assert all(p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad[prohibited]) == 0 for p in heads)
                        # 沿用已验row_step，仅把连续新三行改成显式允许行集合；index_copy避免高级索引副本丢失衰减。
                        with torch.no_grad():
                            for p in heads:
                                p.index_copy_(0, allowed, p.index_select(0, allowed) * (1 - config["lr"] * config["allowed_rows_decoupled_decay"]))
                        optimizer.step()
                        for p in heads:
                            assert all(torch.count_nonzero(optimizer.state[p][key][prohibited]) == 0 for key in ["exp_avg", "exp_avg_sq"])
                        arm_result["optimizer_steps"] += 1
                        result["new_training_steps"] += 1
                        row = {"step": arm_result["optimizer_steps"], "epoch": epoch, "id": sid, "phase": "allowed_output_rows",
                            "training_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(), "valid_input_pixels": int((mask != 255).sum()),
                            "loss": float(loss.detach()), "parts": {k: float(v) for k, v in parts.items()}}
                        steps.append(row)
                        stream.write(json.dumps(row) + "\n")
                        if arm_result["optimizer_steps"] == 1:
                            invariant("first_step")
                        del preds, loss
                    stream.flush()
                    invariant(f"epoch_{epoch}")
            assert arm_result["optimizer_steps"] == 100
            step_pairs[arm] = steps
            model.eval()
            rows, positives, negatives = [], [], []
            for item in config["items"]:
                array, _, _ = pair(item)
                with torch.inference_mode():
                    raw = model(torch.from_numpy(array).to("cuda"))
                arm_result["real_image_forwards"] += 1
                result["real_image_forwards"] += 1
                assert torch.isfinite(raw).all() and raw.dtype == torch.float32
                raw = raw[0].cpu().numpy()
                sid = item["id"]
                assert np.array_equal(raw[prohibited_rows], initial_raw[sid][prohibited_rows]), "禁止行raw发生漂移"
                np.savez_compressed(folder / f"{sid}_raw13.npz", logits=raw[None])
                pred, row, pos, neg = assess(raw, item, initial_masks[sid])
                if arm == "A":
                    assert row["ground"]["new_ground_all"] == 0, "A地面不再为E子集"
                Image.fromarray(pred).save(folder / f"{sid}.png")
                row.update(raw13_sha256=sha(folder / f"{sid}_raw13.npz"), mask_sha256=sha(folder / f"{sid}.png"),
                           prohibited_raw_rows_exact=True)
                rows.append(row)
                positives.append(pos)
                negatives.append(neg)
            summary = aggregate(rows, positives, negatives)
            save(folder / "metrics.json", {"rows": rows, "summary": summary,
                 "raw_scope": "完整13类原始低分辨率FP32 logits＋transform；同一连续恢复可重算原图分数，不需再前向"})
            after = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            invariant("final")
            changes = [{"key": k, "rows": [{"row": i,
                "changed_values": int(torch.count_nonzero(after[k][i] != initial[k][i])),
                "max_absolute_difference": float((after[k][i] - initial[k][i]).abs().max())} for i in range(13)]} for k in sorted(HEAD)]
            save(folder / "row_changes.json", changes)
            if arm == "A":
                assert all(torch.equal(after[k][5], initial[k][5]) for k in HEAD)
            else:
                assert all(not torch.equal(after[k][5], initial[k][5]) for k in HEAD)
            delta_path = folder / "final_allowed_rows_delta.pt"
            torch.save({"source_initial_sha256": config["initialization_checkpoint"]["sha256"], "contract_sha256": digest,
                "arm": arm, "allowed_rows": allowed_rows, "optimizer_steps": 100,
                "deltas": {k: after[k][allowed_rows] - initial[k][allowed_rows] for k in sorted(HEAD)},
                "allowed_row_values": {k: after[k][allowed_rows] for k in sorted(HEAD)},
                "role": "fitting_diagnostic_not_deployment"}, delta_path)
            # 同存允许行终值以免浮点减后再加丢末位；不保存整网，delta另供审查。
            model.load_state_dict(init["state_dict"], strict=True)
            saved = torch.load(delta_path, map_location="cpu", weights_only=False)
            with torch.no_grad():
                for k, rows_value in saved["allowed_row_values"].items():
                    params[k].index_copy_(0, allowed, rows_value.to("cuda"))
            assert all(torch.equal(v.detach().cpu(), after[k]) for k, v in model.state_dict().items()), "delta重载state未逐值一致"
            probe = config["items"][0]
            array, _, _ = pair(probe)
            with torch.inference_mode():
                reloaded = model(torch.from_numpy(array).to("cuda"))[0].cpu().numpy()
            arm_result["real_image_forwards"] += 1
            result["real_image_forwards"] += 1
            with np.load(folder / f"{probe['id']}_raw13.npz") as archive:
                assert np.array_equal(reloaded, archive["logits"][0])
            assert time.perf_counter() - arm_start < config["wall_time_limit_per_arm_seconds"]
            arm_result.update(completed=True, strict_delta_reload_state_and_raw_exact=True,
                parent5_changed=arm == "B", prohibited_rows_and_non_output_changed=0,
                elapsed_seconds=time.perf_counter() - arm_start, delta_sha256=sha(delta_path),
                summary={k: summary[k] for k in ["paper_GT", "paper_TP", "GT5_10_negative", "paper_FP_on_GT5_10", "paper_FP_all_valid", "ground"]})
            save(folder / "result.json", arm_result)
            print(json.dumps({"arm": arm, **arm_result}, ensure_ascii=False), flush=True)
            del model, criterion, optimizer, params, heads, after
            torch.cuda.empty_cache()
        paired_keys = ["step", "epoch", "id", "phase", "training_mask_sha256", "valid_input_pixels"]
        assert len(step_pairs["A"]) == len(step_pairs["B"]) == 100
        assert all(all(a[k] == b[k] for k in paired_keys) for a, b in zip(step_pairs["A"], step_pairs["B"]))
        assert all(result["arms"]["A"][k] == result["arms"]["B"][k] for k in [
            "CPU_RNG_before_training_sha256", "CUDA_RNG_before_training_sha256", "dropout_modules"])
        assert result["new_training_steps"] == 200 and result["real_image_forwards"] == 212
        assert len(result["constructor_dummy_forward_calls"]) == 2
        verify()
        result.update(completed=True, paired_order_GT_phase_exact=True, only_allowed_row_set_differs=True,
                      elapsed_seconds=time.perf_counter() - start)
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - start)
        save(OUT / "result.json", result)
        raise
    save(OUT / "result.json", result)
    report(config, result, baseline)


def report(config, result, baseline):
    arms = {arm: read(OUT / arm / "metrics.json") for arm in ["A", "B"]}
    table = ["|阶段|纸箱TP/GT|GT5/10上的纸箱FP/负例|父类mIoU|地面P/R|E地面保留|失去真地面|新增误地面|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, metrics in [("初态缓存", baseline), ("A仅新3行", arms["A"]), ("B额外开放5", arms["B"])]:
        s = metrics["summary"]
        m, g = s["parent10"], s["ground"]
        table.append(f"|{name}|{s['paper_TP']:,}/{s['paper_GT']:,}|{s['paper_FP_on_GT5_10']:,}/{s['GT5_10_negative']:,}|{m['GT_supported_miou']:.2%}|{m['ground_precision']:.2%}/{m['ground_recall']:.2%}|{g['E_ground_retention_all_fraction']:.2%}|{g['lost_true_ground']:,}|{g['new_false_ground']:,}|")
    image_table = ["|图|A纸箱TP/GT|B纸箱TP/GT|A纸箱FP（GT5/10）|B纸箱FP（GT5/10）|", "|---|---:|---:|---:|---:|"]
    for a, b in zip(arms["A"]["rows"], arms["B"]["rows"]):
        image_table.append(f"|{a['id']}|{a['paper_TP']:,}/{a['paper_GT']:,}|{b['paper_TP']:,}/{b['paper_GT']:,}|{a['paper_FP_on_GT5_10']:,}|{b['paper_FP_on_GT5_10']:,}|")
    margins = {arm: {group: m["summary"][group]["margin11_minus_max5_10"] for group in ["paper_margin", "GT5_10_margin"]} for arm, m in arms.items()}
    a, b = (arms[x]["summary"] for x in ["A", "B"])
    conclusion = (f"A纸箱训练召回{a['paper_TP']/a['paper_GT']:.2%}，B为{b['paper_TP']/b['paper_GT']:.2%}；"
        f"B相对A纸箱TP变化{b['paper_TP']-a['paper_TP']:+,}，GT5/10上的纸箱FP变化{b['paper_FP_on_GT5_10']-a['paper_FP_on_GT5_10']:+,}。"
        "只在本次配对内解释父5开放的影响；没有采用默认、选阈值或启动第三项训练。")
    text = "# 五图父5冻结与开放的100步配对诊断\n\n" + conclusion + "\n\n"
    text += "同一E扩展13初态，每臂重设seed20261101、全新AdamW，数据/顺序/CE权重/CE+Dice+aux0.4/模式一致；A仅10/11/12，B仅额外允许5。8仍冻结，本实验不判断树木根因。主/aux允许行梯度和0.01衰减、其余行梯度/矩为0，全部非输出/BN冻结，lr1e-4。\n\n"
    text += "\n".join(table) + "\n\n" + "\n".join(image_table)
    text += "\n\n纸箱margin为logit11-max(logit5,logit10)，分布q10/median/q90及分母：\n\n```json\n" + json.dumps(margins, ensure_ascii=False, indent=2) + "\n```\n\n"
    text += "A地面子集检查通过；B不作该保证。每图新增地面全图/有效GT、失去真地面、去掉误地面、新增真/误地面、完整13类和父10类混淆均在A/B metrics.json。末轮保存完整13通道低分辨率raw和transform，可按同一连续恢复重算原图margin，无需补前向。\n\n"
    text += f"实际各100步、合计{result['new_training_steps']}更新，真实图前向{result['real_image_forwards']}＝训练200＋末轮10＋delta严格重载2；初态5图mask/raw缓存重构完全相同，新增基线前向0。CPU构造器内部全零dummy-forward另计2次。两臂100步ID/maskSHA/phase/有效像素逐项一致，A父5不变、B父5四tensor均实际更新、其余禁止行和BN/非输出零变化；源初态+保存delta严格重载state及N04A01完整raw逐值一致。\n\n"
    text += "这是同物体多视角训练小拟合，独立test0；不可报泛化、在线检测或与36图720步单因果比较。两臂都能拟合时应查完整分布/优化，只有B改善时支持父5约束有影响但仍须评估FP/地面代价；都失败也不证明特征不可分或n容量不足。未跑seen2/庭院、未改标签/既有代码/默认，未追加轮次。\n\n"
    text += "复现命令（工程根目录）：`.venv/Scripts/python.exe app/parent5_fit_probe_v1.py`。目录已存在会拒绝覆盖/重启。固定合同见`../../configs/parent5_fit_probe_v1/contract.json`；实际运行见`result.json`，每臂包含steps、invariants、row_changes、metrics、5张PNG/raw与允许行delta。\n"
    (OUT / "配对诊断报告.md").write_text(text, encoding="utf-8")
    save(OUT / "comparison.json", {"conclusion": conclusion, "initial": baseline["summary"],
        "A": arms["A"]["summary"], "B": arms["B"]["summary"], "only_allowed_row_set_differs": True})
    print(conclusion)


if __name__ == "__main__":
    run()

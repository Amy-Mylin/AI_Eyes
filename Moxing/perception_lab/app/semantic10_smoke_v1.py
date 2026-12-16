"""一次性8步工程训练检查；只用锁定的公开复核图，不解锁正式训练。"""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

from training_gate_v1 import ROOT, CONFIG, audit, read, save, sha
from semantic10_probe_v1 import build_model, source_model, prepare, restore, tensor_sha

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics.utils.loss import SemanticSegmentationLoss

OUT = ROOT / "results/semantic10_smoke_v1"
MODELS = ROOT / "models/semantic10_smoke_v1"
TRAIN = ["X04", "X05", "X06", "X07", "X08", "X13", "X17", "X22"]
VAL = ["X01", "X14"]


def paired(item, hw):
    with Image.open(ROOT / item["image"]) as im:
        image = np.asarray(im.convert("RGB"))
    with Image.open(ROOT / item["mask"]) as im:
        mask = np.asarray(im).copy()
    if mask.shape != image.shape[:2]:
        raise ValueError("标签与图像尺寸不一致")
    array, tx = prepare(image, hw)
    ih, iw = hw
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    small = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    padded = np.full((ih, iw), 255, dtype=np.uint8)
    padded[top:top + nh, left:left + nw] = small
    return array, padded, mask, tx


def class_metrics(confusion):
    rows = []
    for k in range(10):
        tp = int(confusion[k, k])
        support = int(confusion[k].sum())
        predicted = int(confusion[:, k].sum())
        union = support + predicted - tp
        rows.append({"id": k, "target_pixels": support, "predicted_pixels": predicted,
                     "true_positive_pixels": tp, "union_pixels": union,
                     "recall": tp / support if support else None,
                     "iou": tp / union if union else None})
    return rows


def main():
    config = read(CONFIG)
    gate = audit(ROOT, config, purpose="smoke_debug")
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "admission_at_start.json", gate)
    if gate["blocked"]:
        raise RuntimeError("smoke数据未准入，不启动训练")
    probe = read(ROOT / "results/semantic10_probe_v1/probe.json")
    self_test = read(ROOT / "results/training_preflight_v1/gate_self_test.json")
    if not probe["all_pass"] or not self_test["all_pass"]:
        raise RuntimeError("无更新探针或门禁回归未通过")
    contract = read(ROOT / config["training_contract"]["path"])
    # 入口再次固定授权范围，不能只依靠上一次审计文件中的true。
    if (contract["max_epochs"] != 1 or contract["max_optimizer_steps"] != 8
            or contract["batch"] != 1 or contract["train"] != TRAIN
            or contract["debug_validation"] != VAL or contract["final_test"] != []
            or contract["input_hw"] != [480, 640] or contract["precision"] != "FP32"):
        raise RuntimeError("超出一次8步授权")
    active = {x["id"]: x for x in config["items"] if x["split"] in {"train", "val"}}
    if set(active) != set(TRAIN + VAL) or any(x.startswith("C") for x in active):
        raise RuntimeError("输入名单不符合授权")
    if not torch.cuda.is_available():
        raise RuntimeError("本批固定GPU FP32，GPU不可用时不擅自更换训练条件")
    MODELS.mkdir(parents=True, exist_ok=True)
    # 独占创建避免脚本重跑无意再次执行真实训练；失败也保留已用步数。
    lock = OUT / "single_authorized_attempt.json"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"authorized_max_steps": 8, "automatic_rerun_allowed": False,
                   "scope": "one epoch engineering smoke only"}, stream)
    result = {"artifact_role": "debug_only_training_smoke", "formal_train_ready": False,
              "epochs_authorized": 1, "steps_authorized": 8, "optimizer_steps": 0,
              "train_ids": TRAIN, "debug_validation_ids": VAL, "final_test_ids": [],
              "source_weights_sha256": sha(ROOT / config["initialization"]["path"]),
              "admission_config_sha256": sha(CONFIG), "training_contract_sha256": sha(ROOT / config["training_contract"]["path"]),
              "seed": contract["seed"], "precision": "FP32", "device": torch.cuda.get_device_name(0),
              "process_environment": {"CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                                      "scope": "仅测试子进程，未改全局环境"},
              "bn_strategy": "冻结running_mean/running_var/num_batches_tracked；affine参数可训练",
              "data_augmentation": "全部关闭；全画幅等比fit，RGB114，mask nearest+255", "steps": [],
              "source_files": {sid: gate_item["files"] for sid in TRAIN + VAL
                               for gate_item in gate["items"] if gate_item["id"] == sid}}
    started = time.perf_counter()
    try:
        seed = contract["seed"]
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        source = source_model()
        model = build_model(source).to("cuda").float()
        del source
        model.requires_grad_(True)
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        criterion = SemanticSegmentationLoss(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=contract["weight_decay"])
        torch.cuda.reset_peak_memory_stats()
        order = TRAIN.copy()
        random.Random(seed).shuffle(order)
        for step, sid in enumerate(order, 1):
            if step > 8:
                raise RuntimeError("硬步数上限")
            array, mask, original_mask, tx = paired(active[sid], tuple(contract["input_hw"]))
            tensor = torch.from_numpy(array).to("cuda")
            target = torch.from_numpy(mask.astype(np.int32)[None]).to("cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(tensor)
            loss, parts = criterion(logits, {"semantic_mask": target})
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("非有限损失，停止")
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise RuntimeError("梯度为空或非有限，停止")
            grad_norm = math.sqrt(sum(float(g.detach().float().square().sum()) for g in gradients))
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError("无有效梯度，停止")
            optimizer.step()
            result["optimizer_steps"] = step
            counts = np.bincount(mask.ravel(), minlength=256)
            result["steps"].append({"step": step, "id": sid, "loss": float(loss.detach()),
                                    "parts": {k: float(v) for k, v in parts.items()}, "gradient_l2": grad_norm,
                                    "input_tensor_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                                    "training_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                                    "training_mask_valid_pixels": int((mask != 255).sum()),
                                    "training_mask_ignore_pixels": int(counts[255]),
                                    "training_mask_class_pixels": counts[:10].tolist(), "transform": tx})
            save(OUT / "run.json", result)
        after = model.state_dict()
        parameter_keys = set(dict(model.named_parameters()))
        differences = []
        for key, value in after.items():
            current = value.detach().cpu()
            delta = current.float() - before[key].float()
            differences.append({"key": key, "kind": "parameter" if key in parameter_keys else "buffer",
                                "before_sha256": tensor_sha(before[key]), "after_sha256": tensor_sha(current),
                                "changed_elements": int((current != before[key]).sum()), "max_abs_change": float(delta.abs().max())})
        save(OUT / "parameter_changes.json", differences)
        changed_parameters = [x for x in differences if x["kind"] == "parameter" and x["changed_elements"] > 0]
        changed_buffers = [x for x in differences if x["kind"] == "buffer" and x["changed_elements"] > 0]
        if not changed_parameters or changed_buffers:
            raise RuntimeError("参数未更新或冻结BN缓冲发生修改")
        model.eval()
        weights = MODELS / "yolo26n_semantic10_8steps_debug_only.pt"
        torch.save({"artifact_role": "engineering_debug_only", "trained_optimizer_steps": 8, "formal_training_completed": False,
                    "state_dict": {k: v.detach().cpu() for k, v in after.items()}, "yaml": model.yaml,
                    "names": model.names, "schema": config["taxonomy"], "seed": seed,
                    "source_weights_sha256": result["source_weights_sha256"], "contract_sha256": result["training_contract_sha256"]}, weights)
        reload_model = build_model(source_model()).to("cuda").float().eval()
        reload_model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        if not all(torch.equal(v, reload_model.state_dict()[k]) for k, v in model.state_dict().items()):
            raise RuntimeError("保存再加载后的参数不一致")
        confusion = np.zeros((10, 10), dtype=np.int64)
        val_rows = []
        for sid in VAL:
            array, _, original_mask, tx = paired(active[sid], tuple(contract["input_hw"]))
            tensor = torch.from_numpy(array).to("cuda")
            with torch.inference_mode():
                logits = model(tensor)
                restored_logits = reload_model(tensor)
            equal = torch.equal(logits, restored_logits)
            prediction = restore(logits.cpu().numpy(), tx)
            valid = original_mask != 255
            flat = original_mask[valid].astype(np.int64) * 10 + prediction[valid].astype(np.int64)
            cm = np.bincount(flat, minlength=100).reshape(10, 10)
            confusion += cm
            path = OUT / "validation_masks" / (sid + "_debug_prediction.png")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prediction).save(path)
            with Image.open(path) as saved:
                roundtrip = np.array_equal(prediction, np.asarray(saved))
                png_wh, png_mode = saved.size, saved.mode
            val_rows.append({"id": sid, "reloaded_logits_bit_exact": equal,
                             "reloaded_max_abs_error": float((logits - restored_logits).abs().max()),
                             "png": str(path), "png_sha256": sha(path), "png_wh": png_wh,
                             "png_mode": png_mode, "png_roundtrip_exact": roundtrip,
                             "allowed_output_ids": sorted(int(v) for v in np.unique(prediction)),
                             "total_pixels": int(original_mask.size), "valid_pixels": int(valid.sum()),
                             "ignore_pixels": int((~valid).sum()), "ignore_fraction": float((~valid).mean()),
                             "class_metrics": class_metrics(cm)})
        result.update(completed=True, elapsed_seconds=time.perf_counter() - started,
                      changed_parameter_tensors=len(changed_parameters), changed_buffer_tensors=len(changed_buffers),
                      peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                      weights={"path": str(weights), "sha256": sha(weights), "bytes": weights.stat().st_size},
                      validation={"purpose": "开发链路调试，反复检查过的公开图；不是新独立泛化结果",
                                  "samples": val_rows, "confusion_matrix": confusion.tolist(), "class_metrics": class_metrics(confusion)},
                      source_weights_unchanged=sha(ROOT / config["initialization"]["path"]) == result["source_weights_sha256"],
                      untested=["正式多场次训练", "新独立测试", "校园人工真值", "训练后ONNX/RKNN和整机部署", "避障/距离/通行能力"])
        result["all_engineering_checks_pass"] = (result["optimizer_steps"] == 8 and result["source_weights_unchanged"]
                                                and all(x["reloaded_logits_bit_exact"] and x["png_roundtrip_exact"] for x in val_rows))
        save(OUT / "run.json", result)
        print(json.dumps({k: result[k] for k in ("completed", "optimizer_steps", "elapsed_seconds", "changed_parameter_tensors", "peak_gpu_allocated_bytes", "all_engineering_checks_pass")}, ensure_ascii=False))
    except Exception as exc:
        result.update(completed=False, error=repr(exc), elapsed_seconds=time.perf_counter() - started)
        save(OUT / "run.json", result)
        raise


if __name__ == "__main__":
    main()

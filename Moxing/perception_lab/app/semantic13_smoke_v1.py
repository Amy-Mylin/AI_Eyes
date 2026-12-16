"""已审十三类标签的有界链路检查；一轮26步，不承担完整质量验收。"""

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

from annotation_pilot_v1 import rasterize, review_is_current

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/semantic13_smoke_v1"
OUT = ROOT / "results/semantic13_smoke_v1"
WEIGHTS = ROOT / "models/semantic13_smoke_v1"
SOURCE = ROOT / "models/ade20k_candidate_v1/yolo26n-sem-ade20k.pt"
SOURCE_SHA = "68ac71bef2868c987fff7cd7c49cb656922f6d8447ad21af3893305577435000"
PRIOR = {"C05", "C06", "C17", "X14"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(item):
    rgb = np.asarray(Image.open(ROOT / item["image"]).convert("RGB"))
    truth = np.asarray(Image.open(ROOT / item["mask"]))
    assert truth.dtype == np.uint8 and truth.shape == rgb.shape[:2]
    assert set(np.unique(truth)) <= set(range(13)) | {255}
    h, w = truth.shape
    gain = 960 / max(h, w)
    nh, nw = round(h * gain), round(w * gain)
    ih, iw = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
    top, left = (ih - nh) // 2, (iw - nw) // 2
    rgb_small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(rgb_small, top, ih - nh - top, left, iw - nw - left,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    small = cv2.resize(truth, (nw, nh), interpolation=cv2.INTER_NEAREST)
    mask = np.full((ih, iw), 255, np.uint8)
    mask[top:top + nh, left:left + nw] = small
    assert np.array_equal(mask[top:top + nh, left:left + nw], small)
    assert np.all(mask[:top] == 255) and np.all(mask[:, :left] == 255)
    array = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return array, mask, {"reference_hw": [h, w], "tensor_hw": [ih, iw],
                         "valid_hw": [nh, nw], "pad_top_left": [top, left], "crop": False}


def prepare():
    if CFG.exists() or OUT.exists() or WEIGHTS.exists():
        raise FileExistsError("检查目录已存在，不覆盖已有准备或运行")
    assert sha(SOURCE) == SOURCE_SHA
    old = read(ROOT / "configs/development_pilot_v1/contract.json")
    ids = old["train"] + old["debug_validation"]
    approved4 = read(ROOT / "results/semantic13_annotation_pilot_v1/human_review_first_four_20261102.json")
    approved24 = read(ROOT / "results/semantic13_expansion_v1/human_review_new24_20261103.json")
    schema = read(ROOT / "data/semantic13_expansion_v1/label_schema_draft.json")
    items, rows = [], []
    totals = {k: np.zeros(13, np.int64) for k in ["train_working", "train_input", "seen_working", "seen_input"]}
    for sid in ids:
        data = ROOT / ("data/semantic13_annotation_pilot_v1" if sid in PRIOR else "data/semantic13_expansion_v1")
        a_path, m_path = data / "annotations" / f"{sid}.json", data / "masks" / f"{sid}.png"
        a = read(a_path)
        proof = approved4 if sid in PRIOR else approved24
        record = next(r for r in proof["records"] if r["id"] == sid)
        assert sha(a_path) == record["annotation_sha256_after_review"]
        assert sha(m_path) == record["mask_sha256"]
        assert a["human_review"]["status"] == "approved" and a["is_human_ground_truth"]
        if sid not in PRIOR:
            assert review_is_current(a)
        image = ROOT / "results/development_pilot_v1/frozen_inputs" / sid / "image.png"
        truth = np.asarray(Image.open(m_path))
        assert np.array_equal(rasterize(a, Image.open(image).size), truth)
        split = "train" if sid in old["train"] else "seen"
        item = {"id": sid, "split": split,
                "image": image.relative_to(ROOT).as_posix(), "mask": m_path.relative_to(ROOT).as_posix(),
                "annotation": a_path.relative_to(ROOT).as_posix(),
                "approval": (ROOT / a["human_review"]["event"]).relative_to(ROOT).as_posix()}
        item["binding"] = {key: sha(ROOT / item[key]) for key in ["image", "mask", "annotation", "approval"]}
        _, mask, transform = pair(item)
        working_count = np.bincount(truth[truth != 255], minlength=13)
        input_count = np.bincount(mask[mask != 255], minlength=13)
        totals[split + "_working"] += working_count
        totals[split + "_input"] += input_count
        rows.append({"id": sid, "split": split, "working_class_pixels": working_count.tolist(),
                     "input_class_pixels": input_count.tolist(), "transform": transform,
                     "vanished_classes": [i for i in range(13) if working_count[i] and not input_count[i]]})
        items.append(item)
    loss_path = Path(metadata.distribution("ultralytics").locate_file("ultralytics/utils/loss.py"))
    config = {
        "purpose": "engineering_smoke_only", "engineering_smoke_allowed": True,
        "execution_basis": "原任务已授权试标复核后先做1至3轮链路检查；本次24张像素批准只作数据依据，不扩大为完整训练批准",
        "full_training_allowed": False, "epochs": 1, "max_optimizer_steps": 26,
        "train_ids": old["train"], "seen_dev_ids": old["debug_validation"], "independent_test": [],
        "model": "YOLO26n-sem", "nc": 13, "schema_version": "pilot-v0.3-draft1",
        "names": {r["id"]: r["name"] for r in schema["classes"]},
        "source": {"path": SOURCE.relative_to(ROOT).as_posix(), "sha256": SOURCE_SHA,
                   "url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-sem-ade20k.pt",
                   "release": "v8.4.0", "native_classes": 150, "license": "AGPL-3.0 / enterprise路线，沿用个人本地研发许可范围"},
        "license_scope": {"path": "results/pretrain_source_R1_v1/license_scope.json",
                          "sha256": sha(ROOT / "results/pretrain_source_R1_v1/license_scope.json")},
        "initialization": "预训练小模型初始化，不是完全从零训练；不使用D/E已训练权重",
        "seed": 20261103, "batch": 1, "long_side": 960, "stride": 32,
        "precision": "FP32", "optimizer": "AdamW", "lr": 1e-4, "weight_decay": .01,
        "loss": "现有SemanticSegmentationLoss，CE+Dice+辅助CE；不加新类别权重",
        "loss_source": {"path": str(loss_path), "sha256": sha(loss_path)},
        "class_weights": None, "augmentation": "none", "batch_norm": "冻结运行统计、训练仿射参数",
        "paper_box_positive_images": 0, "paper_box_quality_claim": False,
        "independent_generalization_claim": False, "no_deployment": True,
        "stop_on_nonfinite_or_oom": True, "wall_time_limit_seconds": 600,
        "software": {name: metadata.version(name) for name in ["torch", "ultralytics", "opencv-python", "numpy", "Pillow"]},
        "items": items,
    }
    CFG.mkdir(parents=True)
    OUT.mkdir(parents=True)
    save(CFG / "contract.json", config)
    save(OUT / "label_audit.json", {"passed": True, "rows": rows,
         "totals": {k: v.tolist() for k, v in totals.items()},
         "loss_implementation": "已读本地代码：将预测双线性放大到标签尺寸，forward未调用_resize_masks；不能归因于标签缩至输出格消失",
         "loss_source_sha256": sha(loss_path), "new_optimizer_steps": 0})
    save(OUT / "preparation.json", {"passed": True, "human_approved_images": 28,
         "train_images": 26, "seen_dev_images": 2, "independent_test": 0,
         "engineering_smoke_allowed": True, "full_training_allowed": False,
         "contract_sha256": sha(CFG / "contract.json")})
    print(json.dumps({"prepared": True, "train_input_class_pixels": totals["train_input"].tolist()}, ensure_ascii=False))


def verify_inputs(config):
    assert sha(ROOT / config["source"]["path"]) == config["source"]["sha256"]
    assert sha(ROOT / config["license_scope"]["path"]) == config["license_scope"]["sha256"]
    assert sha(Path(config["loss_source"]["path"])) == config["loss_source"]["sha256"]
    for item in config["items"]:
        assert all(sha(ROOT / item[key]) == digest for key, digest in item["binding"].items())


def run():
    config = read(CFG / "contract.json")
    assert config["engineering_smoke_allowed"] and not config["full_training_allowed"]
    assert config["epochs"] == 1 and config["max_optimizer_steps"] == 26
    if (OUT / "execution_lock.json").exists() or WEIGHTS.exists():
        raise FileExistsError("已运行过，不自动追加步数")
    verify_inputs(config)
    WEIGHTS.mkdir(parents=True)
    contract_sha = sha(CFG / "contract.json")
    save(OUT / "execution_lock.json", {"contract_sha256": contract_sha, "script_sha256": sha(Path(__file__)),
         "purpose": "one_epoch_26_step_engineering_smoke", "full_training_allowed": False})
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    result = {"completed": False, "engineering_pass": False, "optimizer_steps": 0,
              "model_forwards": 0, "purpose": config["purpose"], "contract_sha256": contract_sha,
              "paper_box_positive_images": 0, "independent_test": 0, "no_quality_acceptance": True}
    start = time.perf_counter()
    try:
        import torch
        import torch.nn.functional as F
        from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
        from ultralytics.utils.loss import SemanticSegmentationLoss
        assert torch.cuda.is_available()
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
        checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=False)
        source = (checkpoint.get("ema") or checkpoint["model"]).float().cpu()
        trainer = object.__new__(SemanticSegmentationTrainer)
        trainer.data = {"nc": 13, "channels": 3, "names": {int(k): v for k, v in config["names"].items()}}
        trainer.args = SimpleNamespace(cls_remap=False)
        model = trainer.get_model(cfg=copy.deepcopy(source.yaml), weights=source, verbose=False)
        model.names = dict(trainer.data["names"])
        model.args = SimpleNamespace(data=config["schema_version"])
        model.model[-1].export = False
        old_state, state = source.state_dict(), model.state_dict()
        same = [k for k in state if k in old_state and state[k].shape == old_state[k].shape]
        reset = [k for k in state if k in old_state and state[k].shape != old_state[k].shape]
        assert len(same) == 360 and len(reset) == 4
        assert all(torch.equal(state[k], old_state[k]) for k in same)
        result["transfer"] = {"copied_state_tensors": len(same), "reset_output_tensors": reset,
                              "target_nc": 13, "initialization_from_pretrained": True}
        del source, checkpoint, old_state, state
        model.to("cuda").float().requires_grad_(True)
        before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        criterion = SemanticSegmentationLoss(model)
        assert criterion.nc == 13 and criterion.ce.weight is None
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        items = {x["id"]: x for x in config["items"]}
        order = config["train_ids"].copy()
        random.Random(config["seed"] + 1).shuffle(order)
        torch.cuda.reset_peak_memory_stats()
        with (OUT / "steps.jsonl").open("x", encoding="utf-8") as log:
            for sid in order:
                if time.perf_counter() - start > config["wall_time_limit_seconds"]:
                    raise TimeoutError("超过有界检查时间，停止，不自动追加")
                assert result["optimizer_steps"] < 26
                assert sha(CFG / "contract.json") == contract_sha
                item = items[sid]
                assert sha(ROOT / item["mask"]) == item["binding"]["mask"]
                array, mask, tx = pair(item)
                x = torch.from_numpy(array).to("cuda")
                target = torch.from_numpy(mask.astype(np.int32)[None]).to("cuda")
                optimizer.zero_grad(set_to_none=True)
                preds = model(x)
                result["model_forwards"] += 1
                main = preds[0] if isinstance(preds, tuple) else preds
                assert main.ndim == 4 and main.shape[1] == 13 and torch.isfinite(main).all()
                main.retain_grad()
                loss, parts = criterion(preds, {"semantic_mask": target})
                assert torch.isfinite(loss) and float(loss.detach()) > 0
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                assert gradients and all(torch.isfinite(g).all() for g in gradients)
                assert sum(float(g.detach().abs().sum()) for g in gradients) > 0
                counts = np.bincount(mask[mask != 255], minlength=13)
                with torch.no_grad():
                    enlarged = F.interpolate(main.detach(), size=target.shape[1:], mode="bilinear", align_corners=False)
                    pixel_ce = F.cross_entropy(enlarged, target.long(), ignore_index=255, reduction="none")
                    class_ce = {str(i): float(pixel_ce[target == i].mean()) for i in range(13) if counts[i]}
                    grad_norm = [float(v) for v in main.grad.detach().square().sum(dim=(0, 2, 3)).sqrt().cpu()]
                optimizer.step()
                result["optimizer_steps"] += 1
                row = {"step": result["optimizer_steps"], "epoch": 1, "id": sid,
                       "loss": float(loss.detach()), "parts": {k: float(v) for k, v in parts.items()},
                       "input_tensor_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                       "training_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                       "input_hw": list(mask.shape), "class_pixels": counts.tolist(),
                       "main_CE_mean_by_present_class": class_ce,
                       "main_output_channel_gradient_norm": grad_norm, "transform": tx}
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                save(OUT / "progress.json", {"step": result["optimizer_steps"], "max_steps": 26, "id": sid})
                print(f"step {result['optimizer_steps']}/26 {sid} loss={row['loss']:.5f}", flush=True)
                del preds, main, loss, enlarged, pixel_ce, x, target, gradients
        assert result["optimizer_steps"] == 26
        after = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        parameter_keys = set(dict(model.named_parameters()))
        changed = [k for k in before if not torch.equal(before[k], after[k])]
        assert any(k in parameter_keys for k in changed)
        assert not any(k not in parameter_keys for k in changed)
        result["parameter_tensors_changed"] = len([k for k in changed if k in parameter_keys])
        result["buffer_tensors_changed"] = 0
        ckpt_path = WEIGHTS / "chain_check_epoch1.pt"
        torch.save({"state_dict": after, "model_yaml": copy.deepcopy(model.yaml), "nc": 13,
                    "names": model.names, "schema_version": config["schema_version"], "optimizer_steps": 26,
                    "source_sha256": SOURCE_SHA, "contract_sha256": contract_sha,
                    "purpose": "engineering_smoke_not_deployment_or_quality_acceptance"}, ckpt_path)
        model.eval()
        reference_array, _, _ = pair(items["C05"])
        with torch.inference_mode():
            reference = model(torch.from_numpy(reference_array).to("cuda"))
            result["model_forwards"] += 1
            reference = (reference[0] if isinstance(reference, tuple) else reference).cpu()
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        reloaded = trainer.get_model(cfg=copy.deepcopy(loaded["model_yaml"]), weights=None, verbose=False)
        reloaded.load_state_dict(loaded["state_dict"], strict=True)
        reloaded.to("cuda").float().eval()
        with torch.inference_mode():
            check = reloaded(torch.from_numpy(reference_array).to("cuda"))
            result["model_forwards"] += 1
            check = (check[0] if isinstance(check, tuple) else check).cpu()
        assert torch.equal(reference, check)
        result["strict_reload_output_exact"] = True
        result["validation"] = []
        for sid in config["seen_dev_ids"]:
            array, _, tx = pair(items[sid])
            with torch.inference_mode():
                logits = model(torch.from_numpy(array).to("cuda"))
                result["model_forwards"] += 1
                logits = logits[0] if isinstance(logits, tuple) else logits
            assert logits.shape[1] == 13 and torch.isfinite(logits).all()
            raw = logits[0].float().cpu().numpy().transpose(1, 2, 0)
            ih, iw = tx["tensor_hw"]
            nh, nw = tx["valid_hw"]
            top, left = tx["pad_top_left"]
            h, w = tx["reference_hw"]
            full = cv2.resize(raw, (iw, ih), interpolation=cv2.INTER_LINEAR)
            full = cv2.resize(full[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)
            mask = full.argmax(2).astype(np.uint8)
            Image.fromarray(mask).save(OUT / f"{sid}_validation_mask.png")
            assert np.array_equal(mask, np.asarray(Image.open(OUT / f"{sid}_validation_mask.png")))
            result["validation"].append({"id": sid, "finite_13channel_output": True,
                                         "original_mask_hw": list(mask.shape), "class_ids": [int(i) for i in np.unique(mask)],
                                         "scope": "仅开发输出格式与坐标检查，不作独立测试或细类效果验收"})
        verify_inputs(config)
        result.update(completed=True, engineering_pass=True, checkpoint=str(ckpt_path.relative_to(ROOT)),
                      checkpoint_sha256=sha(ckpt_path), checkpoint_bytes=ckpt_path.stat().st_size,
                      gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      elapsed_seconds=time.perf_counter() - start)
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - start)
        save(OUT / "result.json", result)
        raise
    save(OUT / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ["validation", "transfer"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.prepare == args.run:
        parser.error("只能选择--prepare或--run其中一个")
    prepare() if args.prepare else run()

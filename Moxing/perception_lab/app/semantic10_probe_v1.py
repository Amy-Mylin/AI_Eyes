"""十类未训练接口探针：审计迁移、算子合同和连续logits导出，不评价准确率。"""
import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from training_gate_v1 import ROOT, CONFIG, read, save, sha

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
from ultralytics.utils.loss import SemanticSegmentationLoss

OUT = ROOT / "results/semantic10_probe_v1"
MODELS = ROOT / "models/semantic10_probe_v1"
SEED = 20261101
torch.set_num_threads(4)
cv2.setNumThreads(2)


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def source_model():
    ckpt = torch.load(ROOT / "models/yolo26n-sem.pt", map_location="cpu", weights_only=False)
    return (ckpt.get("ema") or ckpt["model"]).float().cpu()


def build_model(source, seed=SEED):
    torch.manual_seed(seed)
    # 只调用官方get_model，不初始化Trainer的目录、数据下载或训练循环。
    trainer = object.__new__(SemanticSegmentationTrainer)
    trainer.data = {"nc": 10, "channels": 3,
                    "names": {x["id"]: x["name"] for x in read(CONFIG)["taxonomy"]["classes"]}}
    trainer.args = SimpleNamespace(cls_remap=True)
    model = trainer.get_model(cfg=copy.deepcopy(source.yaml), weights=source, verbose=False)
    model.args = SimpleNamespace(data="pilot-v0.2")
    model.model[-1].export = False
    model.eval()
    return model


def prepare(image, hw):
    h, w = image.shape[:2]
    ih, iw = hw
    gain = min(ih / h, iw / w)
    nh, nw = round(h * gain), round(w * gain)
    top, left = (ih - nh) // 2, (iw - nw) // 2
    rgb = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.copyMakeBorder(rgb, top, ih - nh - top, left, iw - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    value = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    tx = {"original_hw": [h, w], "input_hw": list(hw), "valid_hw": [nh, nw], "pad_top_left": [top, left],
          "original_to_input": [[nw / w, 0, left], [0, nh / h, top], [0, 0, 1]], "crop": False}
    return value, tx


def restore(logits, tx):
    ih, iw = tx["input_hw"]
    h, w = tx["original_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    full = cv2.resize(logits[0].transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
    full = full[top:top + nh, left:left + nw]
    full = cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR)
    return full.argmax(2).astype(np.uint8)


def loss_contract():
    class Fake(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1, device=device))
            self.model = [SimpleNamespace(nc=10)]
            self.args = SimpleNamespace(data="pilot-v0.2")

    rows = []
    for device, amp in [("cpu", False)] + ([("cuda", True)] if torch.cuda.is_available() else []):
        criterion = SemanticSegmentationLoss(Fake(device))
        torch.manual_seed(SEED)
        mask = torch.arange(20, device=device).reshape(1, 4, 5).remainder(10).to(torch.int32)
        mask[0, 0, :2] = 255
        dtype = torch.float16 if amp else torch.float32
        main = torch.randn(1, 10, 4, 5, device=device, dtype=dtype, requires_grad=True)
        aux = torch.randn_like(main, requires_grad=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            total, parts = criterion((main, aux), {"semantic_mask": mask})
            valid = mask != 255
            p = main.float().permute(0, 2, 3, 1)[valid]
            y = mask[valid].long()
            ce = F.cross_entropy(p, y, reduction="mean")
            prob = p.softmax(-1)
            one_hot = F.one_hot(y, 10).float()
            dice = (1 - (2 * (prob * one_hot).sum(0) + 1) / (prob.sum(0) + one_hot.sum(0) + 1)).mean()
            aux_ce = F.cross_entropy(aux.float().permute(0, 2, 3, 1)[valid], y) * 0.4
        gradients = torch.autograd.grad(total, (main, aux))
        ignored = (~valid).unsqueeze(1).expand_as(main)
        modified = main.detach().clone()
        modified[ignored] = 100
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            other, _ = criterion((modified, aux.detach()), {"semantic_mask": mask})
            empty_main = main.detach().clone().requires_grad_()
            empty_aux = aux.detach().clone().requires_grad_()
            empty_loss, _ = criterion((empty_main, empty_aux), {"semantic_mask": torch.full_like(mask, 255)})
        empty_grads = torch.autograd.grad(empty_loss, (empty_main, empty_aux))
        tolerance = 0.002 if amp else 1e-6
        row = {"device": device, "autocast_fp16": amp, "loss": float(total.detach()),
               "components": {k: float(v) for k, v in parts.items()},
               "manual_reference_difference": abs(float((total - (ce + dice + aux_ce)).detach())),
               "ignore_change_difference": abs(float((total - other).detach())),
               "ignore_grad_max": max(float(g[ignored].abs().max()) for g in gradients),
               "valid_grad_sum_main_aux": [float(g[~ignored].abs().sum()) for g in gradients],
               "all_ignore_loss": float(empty_loss.detach()),
               "all_ignore_gradient_max": max(float(g.abs().max()) for g in empty_grads),
               "finite": all(bool(torch.isfinite(g).all()) for g in gradients + empty_grads)}
        row["pass"] = (row["finite"] and row["manual_reference_difference"] < tolerance
                       and row["ignore_change_difference"] == 0 and row["ignore_grad_max"] == 0
                       and all(v > 0 for v in row["valid_grad_sum_main_aux"])
                       and row["all_ignore_loss"] == 0 and row["all_ignore_gradient_max"] == 0)
        # 低分辨率主辅分支独立检查；插值邻域有梯度并不表示ignore泄漏。
        low_main = torch.randn(1, 10, 2, 3, device=device, requires_grad=True)
        low_aux = torch.randn(1, 10, 1, 2, device=device, requires_grad=True)
        low_loss, _ = criterion((low_main, low_aux), {"semantic_mask": mask})
        low_grads = torch.autograd.grad(low_loss, (low_main, low_aux))
        row["low_resolution_main_aux_finite_nonzero"] = all(bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0 for g in low_grads)
        row["low_resolution_dtype"] = "float32"
        row["low_resolution_autocast"] = False
        row["pass"] &= row["low_resolution_main_aux_finite_nonzero"]
        rows.append(row)
    from ultralytics.data.augment import LetterBox
    labels = {"semantic_mask": np.array([[0, 1, 9], [2, 255, 5]], dtype=np.uint8)}
    params = {"orig_shape": (2, 3), "new_unpad": (6, 4), "top": 1, "bottom": 1, "left": 1, "right": 1}
    transformed = LetterBox(new_shape=(6, 8)).apply_semantic(labels, params)["semantic_mask"]
    expected = np.pad(np.repeat(np.repeat(np.array([[0, 1, 9], [2, 255, 5]], np.uint8), 2, 0), 2, 1), 1, constant_values=255)
    return {"synthetic_logits_only": True, "model_parameter_backward": False, "optimizer_steps": 0,
            "cases": rows, "nearest_pad255_pass": bool(np.array_equal(transformed, expected)),
            "all_pass": all(r["pass"] for r in rows) and bool(np.array_equal(transformed, expected))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    source = source_model()
    source_hash = sha(ROOT / "models/yolo26n-sem.pt")
    model = build_model(source)
    second = build_model(source)
    src, dst = source.state_dict(), model.state_dict()
    loaded, reset, missing, extra = [], [], [], []
    for key, value in dst.items():
        record = {"key": key, "target_shape": list(value.shape), "target_sha256": tensor_sha(value),
                  "kind": "parameter" if key in dict(model.named_parameters()) else "buffer"}
        if key in src:
            record.update(source_shape=list(src[key].shape), source_sha256=tensor_sha(src[key]))
            if value.shape == src[key].shape:
                record["exact_equal"] = bool(torch.equal(value, src[key]))
                loaded.append(record)
            else:
                reset.append(record)
        else:
            missing.append(record)
    extra = [{"key": k, "source_shape": list(v.shape)} for k, v in src.items() if k not in dst]
    transfer = {"source_sha256": source_hash, "seed": SEED, "loaded": loaded, "reset": reset,
                "missing": missing, "extra": extra,
                "two_builds_identical": all(torch.equal(v, second.state_dict()[k]) for k, v in dst.items()),
                "all_same_shape_loaded_exactly": all(x["exact_equal"] for x in loaded),
                "target_names": model.names, "source_names": source.names,
                "semantic_id_correspondence_assumed": False, "model_parameter_updates": 0}
    transfer["pass"] = (transfer["two_builds_identical"] and transfer["all_same_shape_loaded_exactly"]
                        and len(reset) == 4 and not missing and not extra
                        and all(("classifier.1." in x["key"] or "aux_head.1." in x["key"]) for x in reset))
    save(OUT / "transfer_audit.json", transfer)
    del second
    loss = loss_contract()
    save(OUT / "loss_contract.json", loss)
    checkpoint = MODELS / "yolo26n_untrained_10class_interface_probe.pt"
    torch.save({"artifact_role": "untrained_10class_interface_probe", "trained": False, "seed": SEED,
                "state_dict": model.state_dict(), "yaml": model.yaml, "names": model.names,
                "source_sha256": source_hash, "schema": read(CONFIG)["taxonomy"]}, checkpoint)
    # 训练态前向仅在克隆上检查主辅输出；不会回写公共权重或探针模型。
    train_clone = copy.deepcopy(model).train()
    bn_before = {k: v.clone() for k, v in train_clone.state_dict().items() if "running_" in k or "num_batches_tracked" in k}
    with torch.no_grad():
        branches = train_clone(torch.zeros(1, 3, 480, 640))
    bn_changed = [k for k, v in bn_before.items() if not torch.equal(v, train_clone.state_dict()[k])]
    branch_report = {"shapes": [list(v.shape) for v in branches], "clone_only": True, "bn_changed_keys": bn_changed,
                     "finite": [bool(torch.isfinite(v).all()) for v in branches], "model_parameter_updates": 0}
    branch_report["pass"] = (branch_report["shapes"] == [[1, 10, 60, 80], [1, 10, 30, 40]]
                             and all(branch_report["finite"]))
    del train_clone
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    samples = [next(x for x in read(CONFIG)["items"] if x["id"] == sid) for sid in ("X01", "X14", "C01", "C04")]
    exports = []
    for hw in ((480, 640), (960, 544)):
        h, w = hw
        path = MODELS / f"yolo26n_untrained_10class_interface_probe_{w}x{h}_fp32_logits.onnx"
        dummy = torch.zeros(1, 3, h, w)
        with torch.inference_mode():
            reference_shape = list(model(dummy).shape)
            torch.onnx.export(model, dummy, path, opset_version=17, dynamo=False,
                              input_names=["images"], output_names=["logits"], do_constant_folding=True)
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        entry = onnx.StringStringEntryProto(key="artifact_role", value="untrained_10class_interface_probe_logits_only")
        graph.metadata_props.append(entry)
        onnx.save(graph, path)
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        rows = []
        for item in samples:
            with Image.open(ROOT / item["image"]) as im:
                image = np.asarray(im.convert("RGB"))
            array, tx = prepare(image, hw)
            with torch.inference_mode():
                pytorch = model(torch.from_numpy(array)).numpy()
            exported = session.run(["logits"], {"images": array})[0]
            a, b = restore(pytorch, tx), restore(exported, tx)
            diff = int((a != b).sum())
            rows.append({"id": item["id"], "image_sha256": sha(ROOT / item["image"]), "transform": tx,
                         "tensor_sha256": hashlib.sha256(array.tobytes()).hexdigest(), "output_shape": list(exported.shape),
                         "finite": bool(np.isfinite(exported).all()), "max_logit_error": float(np.abs(pytorch - exported).max()),
                         "shape_exact": exported.shape == pytorch.shape,
                         "allclose_rtol1e3_atol1e4": exported.shape == pytorch.shape and bool(np.allclose(pytorch, exported, rtol=1e-3, atol=1e-4)),
                         "restored_different_pixels": diff, "restored_total_pixels": int(a.size),
                         "class_agreement": float((a == b).mean()), "labels_read_for_scoring": False})
        exports.append({"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size,
                        "input_shape": [1, 3, h, w], "output_shape": reference_shape,
                        "checker_pass": True, "contains_argmax": any(n.op_type == "ArgMax" for n in graph.graph.node),
                        "samples": rows,
                        "pass": reference_shape == [1, 10, h // 8, w // 8] and all(r["finite"] and r["shape_exact"] and r["allclose_rtol1e3_atol1e4"] for r in rows)})
    result = {"artifact_role": "untrained_10class_interface_probe", "accuracy_computed": False,
              "training_started": False, "optimizer_steps": 0, "model_parameter_backward": False,
              "transfer_pass": transfer["pass"], "loss_contract_pass": loss["all_pass"],
              "train_forward": branch_report, "exports": exports,
              "source_file_unchanged": sha(ROOT / "models/yolo26n-sem.pt") == source_hash,
              "probe_checkpoint": {"path": str(checkpoint), "sha256": sha(checkpoint)}}
    result["structural_numerical_pass"] = (result["transfer_pass"] and result["loss_contract_pass"] and branch_report["pass"]
                          and result["source_file_unchanged"] and all(x["pass"] and not x["contains_argmax"] for x in exports))
    add_pass_scope(result)
    save(OUT / "probe.json", result)
    print(json.dumps({"all_pass": result["all_pass"], "transfer_loaded": len(loaded), "transfer_reset": len(reset),
                      "exports": [{"shape": e["output_shape"], "max_error": max(r["max_logit_error"] for r in e["samples"]),
                                   "different_pixels": sum(r["restored_different_pixels"] for r in e["samples"])} for e in exports]}, ensure_ascii=False))
    return 0 if result["all_pass"] else 1


def add_pass_scope(result):
    different = sum(r["restored_different_pixels"] for e in result["exports"] for r in e["samples"])
    result.update(total_restored_different_pixels=different, pixel_exact_pass=different == 0,
                  accuracy_evaluated=False, pixel_difference_cause="未定位；未保存差异坐标或margin，不能断言near tie",
                  pass_scope="仅结构、迁移、损失合同与连续logits数值容差；逐像素完全一致单独判定",
                  all_pass=result["structural_numerical_pass"])


def refresh_report_only():
    result = read(OUT / "probe.json")
    clone = build_model(source_model()).train()
    with torch.no_grad():
        outputs = clone(torch.zeros(1, 3, 480, 640))
    branch = result["train_forward"]
    branch.update(shapes=[list(v.shape) for v in outputs], finite=[bool(torch.isfinite(v).all()) for v in outputs],
                  supplemental_check="仅补克隆主辅分支finite，不重新导出或运行既有8次ORT对照")
    branch["pass"] = branch["shapes"] == [[1, 10, 60, 80], [1, 10, 30, 40]] and all(branch["finite"])
    for export in result["exports"]:
        for row in export["samples"]:
            row["shape_exact"] = row["output_shape"] == export["output_shape"]
        export["pass"] &= all(r["shape_exact"] for r in export["samples"])
    result["structural_numerical_pass"] = (result["transfer_pass"] and result["loss_contract_pass"] and branch["pass"]
                                          and result["source_file_unchanged"] and all(x["pass"] for x in result["exports"]))
    add_pass_scope(result)
    save(OUT / "probe.json", result)
    loss = read(OUT / "loss_contract.json")
    for row in loss["cases"]:
        row.update(low_resolution_dtype="float32", low_resolution_autocast=False)
    save(OUT / "loss_contract.json", loss)
    print(json.dumps({k: result[k] for k in ("structural_numerical_pass", "pixel_exact_pass", "total_restored_different_pixels")}, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh-report-only"]:
        refresh_report_only()
    else:
        raise SystemExit(main())

"""C真实末轮三档CPU工程导出；数值通路通过不代表感知质量通过。"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/roi_weighted_C_export_v1"
MODELS = ROOT / "models/roi_weighted_C_export_v1"
CFG = ROOT / "configs/roi_weighted_C_export_v1"
BUNDLE = OUT / "offline_bundle"
CHECKPOINT = ROOT / "models/roi_weighted_development_v1/stage_C/last_epoch20.pt"
CONTRACT = ROOT / "results/roi_weighted_development_v1/stage_C/contract_at_execution.json"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import onnx
import torch
from ultralytics.nn.tasks import SemanticSegmentationModel

from roi_weighted_cpu_v1 import (
    CHECKPOINT_SHA, PROFILES, NAMES, check_saved_mask, prepare, restore, schema_check,
)
from development_pilot_contract_v1 import body_hash
from semantic10_metrics_v1 import validate_human_truth


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def protected_files():
    # 历史报告/曲线/失败图/快照/默认模型与r2包只读，执行前后逐文件比对。
    paths = [ROOT / "app/development_pilot_v1.py", ROOT / "app/development_pilot_contract_v1.py",
             ROOT / "app/report_development_pilot_v1.py", ROOT / "app/semantic10_cpu_v1.py",
             ROOT / "app/semantic10_debug_export_v1.py"]
    for directory in ("results/development_pilot_v1", "models/development_pilot_v1",
                      "configs/development_pilot_v1", "results/semantic10_debug_export_v1",
                      "models/semantic10_debug_export_v1", "results/development_pilot_B_export_v1",
                      "models/development_pilot_B_export_v1", "configs/development_pilot_B_export_v1",
                      "results/roi_weighted_development_v1", "models/roi_weighted_development_v1",
                      "configs/roi_weighted_development_v1"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file())
    paths.extend(p for p in (ROOT / "models").glob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=False)
    MODELS.mkdir(parents=True, exist_ok=False)
    CFG.mkdir(parents=True, exist_ok=False)
    protected = protected_files()
    save(OUT / "protected_before.json", protected)
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError("不是已冻结的C末轮实际520步权重")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    contract = read(CONTRACT)
    result_b = read(ROOT / "results/roi_weighted_development_v1/stage_C/result.json")
    if (checkpoint["artifact_role"] != "development_pilot_only" or checkpoint["stage"] != "C"
            or checkpoint["epoch"] != 20 or checkpoint["trained_optimizer_steps"] != 520
            or checkpoint["contract_body_sha256"] != body_hash(contract)
            or result_b["last_checkpoint"]["sha256"] != CHECKPOINT_SHA
            or not result_b["completed"] or result_b["optimizer_steps"] != 520):
        raise ValueError("权重角色/末轮/步数/合同/执行结果绑定不符")
    if (body_hash(contract) != "8f4dfe9babfdd5f11609f4706499732655c0d49a9ebc152329256528dde2b8ea"
            or contract["spatial_loss"]["target_weight"] != 4
            or contract["only_training_change"] != "approved_training_risk_ROI_pixel_union_CE_weight4"):
        raise ValueError("C合同正文/ROI CE4训练变体不符")
    schema_check(checkpoint["schema"])
    model = SemanticSegmentationModel(checkpoint["yaml"], ch=3, nc=10, verbose=False).float().cpu()
    loaded = model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.names = checkpoint["names"]
    if [model.names.get(i, model.names.get(str(i))) for i in range(10)] != NAMES:
        raise ValueError("权重十类名称不匹配")
    model.eval()
    model.model[-1].export = False
    before = {k: v.clone() for k, v in model.state_dict().items()}
    if not all(torch.equal(v, checkpoint["state_dict"][k]) for k, v in before.items()):
        raise ValueError("strict加载后权重不一致")
    b_checkpoint = torch.load(ROOT / "models/development_pilot_v1/stage_B/last_epoch20.pt", map_location="cpu", weights_only=False)
    shape_equal = ({k: (tuple(v.shape), str(v.dtype)) for k, v in checkpoint["state_dict"].items()}
                   == {k: (tuple(v.shape), str(v.dtype)) for k, v in b_checkpoint["state_dict"].items()})
    if not shape_equal or checkpoint["yaml"] != b_checkpoint["yaml"] or len(before) != 364:
        raise ValueError("C与B模型结构/state规格不一致")
    save(OUT / "B_C_inference_structure.json", {"same_yaml": True, "same_state_shapes_dtypes": True,
        "strict_state_items": len(before), "parameter_count": sum(p.numel() for p in model.parameters()),
        "inference_inputs": ["images"], "GT_or_weight_map_inference_input": False,
        "training_only_change": "roi_union_ce_weight4", "B_new_model_forward_calls": 0})
    del b_checkpoint
    save(OUT / "strict_load_audit.json", {
        "checkpoint_sha256": CHECKPOINT_SHA, "missing": loaded.missing_keys,
        "extra": loaded.unexpected_keys, "reset": [], "tensors": [
            {"key": k, "shape": list(v.shape), "dtype": str(v.dtype), "sha256": array_sha(v.numpy())}
            for k, v in before.items()],
    })
    BUNDLE.mkdir()
    (BUNDLE / "images").mkdir()
    (BUNDLE / "pc_reference").mkdir()
    shutil.copyfile(ROOT / "app/roi_weighted_cpu_v1.py", BUNDLE / "roi_weighted_cpu_v1.py")
    shutil.copyfile(CONTRACT, BUNDLE / "C_training_contract.json")
    save(BUNDLE / "schema.json", checkpoint["schema"])
    config = {
        "artifact_role": "development_pilot_only", "trained_optimizer_steps": 520,
        "source_checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": CHECKPOINT_SHA},
        "training_contract": {"path": "C_training_contract.json", "sha256": sha(CONTRACT)},
        "training_contract_body_sha256": body_hash(contract),
        "training_stage": "C", "checkpoint_epoch": 20, "training_loss_variant": "roi_union_ce_weight4",
        "schema": {"path": "schema.json", "sha256": sha(BUNDLE / "schema.json")},
        "preprocess": "RGB/255; B long960 stride32; aspect-fit; pad114; no crop",
        "restore": "two cv2.INTER_LINEAR logits resizes; crop padding; numpy argmax",
        "unlisted_shapes": "unverified_reject", "profiles": [], "samples": [],
    }
    for profile, (input_shape, output_shape) in PROFILES.items():
        name = "C_last20_" + profile + "_fp32_logits.onnx"
        path = MODELS / name
        with torch.inference_mode():
            dummy = torch.zeros(input_shape)
            raw = model(dummy)
            if list(raw.shape) != output_shape or not bool(torch.isfinite(raw).all()):
                raise ValueError("实际模型输出profile不符")
            torch.onnx.export(model, dummy, path, opset_version=17, dynamo=False,
                              input_names=["images"], output_names=["logits"], do_constant_folding=True)
        graph = onnx.load(path)
        metadata = {
            "artifact_role": "development_pilot_only", "schema_version": "pilot-v0.2",
            "class_names_json": json.dumps(NAMES, ensure_ascii=False),
            "protocol": "semantic10_continuous_logits_fp32", "source_checkpoint_sha256": CHECKPOINT_SHA,
            "source_checkpoint_path": config["source_checkpoint"]["path"], "trained_optimizer_steps": "520",
            "training_contract_sha256": sha(CONTRACT), "training_contract_body_sha256": body_hash(contract),
            "schema_sha256": config["schema"]["sha256"], "profile": profile,
            "training_stage": "C", "checkpoint_epoch": "20",
            "training_loss_variant": "roi_union_ce_weight4", "inference_inputs": "images_only_RGB",
            "input_shape_json": json.dumps(input_shape), "output_shape_json": json.dumps(output_shape),
            "bundle_model_path": name,
        }
        for key, value in metadata.items():
            graph.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
        onnx.checker.check_model(graph)
        if ([v.name for v in graph.graph.input] != ["images"]
                or [v.name for v in graph.graph.output] != ["logits"]):
            raise ValueError("导出图必须只含单RGB images输入与logits输出")
        if any(node.op_type == "ArgMax" for node in graph.graph.node):
            raise ValueError("连续logits图中出现ArgMax")
        onnx.save(graph, path)
        shutil.copyfile(path, BUNDLE / name)
        config["profiles"].append({"id": profile, "input_shape": input_shape, "output_shape": output_shape,
                                   "model": {"path": name, "sha256": sha(path)}})
    frozen = read(ROOT / "results/roi_weighted_development_v1/frozen_inputs/manifest.json")
    bindings, references = [], {}
    for sid, profile in (("C03", "h960_w544"), ("C17", "h960_w544"),
                         ("X01", "h960_w640"), ("X14", "h736_w960")):
        item = next(v for v in frozen["items"] if v["id"] == sid)
        for info in item["files"].values():
            if sha(ROOT / info["path"]) != info["sha256"]:
                raise ValueError("C冻结输入变化:" + sid)
        ann = read(ROOT / item["files"]["annotation"]["path"])
        validate_human_truth(ann, item["files"]["mask"]["sha256"], read(ROOT / item["files"]["approval"]["path"]))
        path = ROOT / item["files"]["image"]["path"]
        image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        array, tx = prepare(image, PROFILES[profile][0][2:])
        kind = "train_development_diagnostic" if sid.startswith("C") else "seen_dev_holdout"
        b_metrics = read(ROOT / f"results/roi_weighted_development_v1/stage_C/diagnostics/epoch_20/{kind}/metrics.json")
        b_item = next(v for v in b_metrics["samples"] if v["id"] == sid)
        if tx != b_item["transform"] or array_sha(array) != b_item["input_tensor_sha256"]:
            raise ValueError("预处理不等于C真实执行输入:" + sid)
        with torch.inference_mode():
            raw = model(torch.from_numpy(array)).numpy()
        mask = restore(raw, tx)
        np.savez_compressed(OUT / (sid + "_torch_cpu.npz"), logits=raw)
        cv2.imencode(".png", mask)[1].tofile(str(OUT / (sid + "_torch_cpu.png")))
        check_saved_mask(OUT / (sid + "_torch_cpu.png"), mask, [image.shape[1], image.shape[0]])
        references[sid] = (raw, mask)
        shutil.copyfile(path, BUNDLE / "images" / (sid + ".png"))
        config["samples"].append({"id": sid, "profile": profile,
            "image": {"path": "images/" + sid + ".png", "sha256": sha(path)},
            "wh": [image.shape[1], image.shape[0]], "input_tensor_sha256": array_sha(array), "transform": tx})
        bindings.append(item)
    save(OUT / "input_bindings.json", bindings)
    save(BUNDLE / "config.json", config)
    save(CFG / "export_contract.json", config)
    sources = []
    for path in [Path(__file__), ROOT / "app/roi_weighted_cpu_v1.py",
                 ROOT / "app/semantic10_metrics_v1.py", ROOT / "app/development_pilot_contract_v1.py",
                 ROOT / ".venv/Lib/site-packages/ultralytics/nn/tasks.py",
                 ROOT / ".venv/Lib/site-packages/ultralytics/nn/modules/head.py"]:
        target = OUT / "sources" / (path.stem + "_" + sha(path)[:16] + path.suffix)
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
        sources.append({"path": str(path), "sha256": sha(path), "snapshot": str(target.relative_to(ROOT))})
    save(OUT / "execution_manifest.json", {"sources": sources, "command": sys.argv,
        "checkpoint": config["source_checkpoint"], "contract_sha256": sha(CONTRACT),
        "packages": {n: importlib.metadata.version(n) for n in
                     ("torch", "ultralytics", "onnx", "onnxruntime-gpu", "numpy", "opencv-python")},
        "python": sys.version, "new_optimizer_steps": 0, "board_executed": False})
    command = [sys.executable, str(BUNDLE / "roi_weighted_cpu_v1.py"), "--config",
               str(BUNDLE / "config.json"), "--output", str(OUT / "pc_cpu_run")]
    process = subprocess.run(command, cwd=BUNDLE, capture_output=True, text=True, encoding="utf-8",
                             timeout=180, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    (OUT / "cpu_stdout.log").write_text(process.stdout, encoding="utf-8")
    (OUT / "cpu_stderr.log").write_text(process.stderr, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(process.stderr[-2000:])
    standalone = read(OUT / "pc_cpu_run/result.json")
    comparisons = []
    for item in standalone["samples"]:
        sid = item["id"]
        raw = np.load(OUT / "pc_cpu_run" / (sid + ".npz"))["logits"]
        mask = cv2.imread(str(OUT / "pc_cpu_run" / (sid + ".png")), cv2.IMREAD_UNCHANGED)
        ref, refmask = references[sid]
        coords = np.argwhere(mask != refmask)
        # 全部差异坐标独立保存，摘要仅列前20个。
        np.savez_compressed(OUT / (sid + "_differences.npz"), yx=coords,
                            torch_class=refmask[mask != refmask], ort_class=mask[mask != refmask])
        comparisons.append({"id": sid, "profile": item["profile"], "max_abs_logits": float(np.abs(raw-ref).max()),
            "allclose_rtol1e3_atol1e4": bool(np.allclose(raw, ref, rtol=1e-3, atol=1e-4)),
            "different_pixels": len(coords), "first20_yx": coords[:20].tolist(), "pixel_exact": len(coords) == 0,
            "png_roundtrip_pass": item["roundtrip_pass"], "finite": item["finite"]})
        for suffix in (".png", ".npz"):
            shutil.copyfile(OUT / "pc_cpu_run" / (sid + suffix), BUNDLE / "pc_reference" / (sid + suffix))
    shutil.copyfile(OUT / "pc_cpu_run/result.json", BUNDLE / "pc_reference/result.json")
    save(BUNDLE / "bundle_manifest.json", [{"path": p.relative_to(BUNDLE).as_posix(), "sha256": sha(p),
        "bytes": p.stat().st_size} for p in sorted(BUNDLE.rglob("*")) if p.is_file()])
    archive = OUT / "C_last20_three_profiles_cpu_bundle.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(BUNDLE.rglob("*")):
            if path.is_file():
                stream.write(path, path.relative_to(BUNDLE))
    protected_after = protected_files()
    result = {"artifact_role": "development_pilot_only", "trained_optimizer_steps": 520,
        "source_checkpoint_sha256": CHECKPOINT_SHA, "training_stage": "C", "checkpoint_epoch": 20,
        "training_loss_variant": "roi_union_ce_weight4", "inference_inputs": ["images"],
        "profiles": config["profiles"], "comparisons": comparisons,
        "structural_numerical_pass": all(v["allclose_rtol1e3_atol1e4"] and v["finite"] for v in comparisons),
        "pixel_exact_pass": all(v["pixel_exact"] for v in comparisons), "standalone_cpu": standalone,
        "strict_loaded_tensors": len(before), "state_unchanged": all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()),
        "protected_files_unchanged": protected == protected_after, "protected_file_count": len(protected),
        "source_files_unchanged": all(sha(Path(v["path"])) == v["sha256"] for v in sources),
        "new_optimizer_steps": 0, "accuracy_pass": False, "board_executed": False,
        "bundle": {"path": str(archive.relative_to(ROOT)), "sha256": sha(archive), "bytes": archive.stat().st_size},
        "command": command, "unlisted_shapes": "unverified_reject"}
    save(OUT / "export_check.json", result)
    if not result["protected_files_unchanged"] or not result["state_unchanged"]:
        raise RuntimeError("历史文件或模型state发生变化")
    print(json.dumps({k: result[k] for k in ("structural_numerical_pass", "pixel_exact_pass", "comparisons", "protected_files_unchanged")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""实际8步调试checkpoint的十类CPU导出与离线包，不训练，不连接目标板。"""
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/semantic10_debug_export_v1"
MODELS = ROOT / "models/semantic10_debug_export_v1"
CFG = ROOT / "configs/semantic10_debug_export_v1"
BUNDLE = OUT / "offline_bundle"
CHECKPOINT = ROOT / "models/semantic10_smoke_v1/yolo26n_semantic10_8steps_debug_only.pt"
CHECKPOINT_SHA256 = "d12451c1b3bc1acf393ea8d12ee112b768abfb823bb4a0bde32d793fe8444b52"
MODEL = MODELS / "yolo26n_semantic10_8steps_debug_only_640x480_fp32_logits.onnx"

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import onnx
import torch
from ultralytics.nn.tasks import SemanticSegmentationModel

from training_gate_v1 import content_hash, taxonomy
from semantic10_cpu_v1 import prepare, restore, schema_check, NAMES
from semantic10_metrics_v1 import validate_human_truth


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def capture_sources():
    sources = []
    paths = [Path(__file__).resolve(), ROOT / "app/semantic10_cpu_v1.py", ROOT / "app/training_gate_v1.py",
             ROOT / "app/semantic10_metrics_v1.py", ROOT / ".venv/Lib/site-packages/ultralytics/nn/tasks.py",
             ROOT / ".venv/Lib/site-packages/ultralytics/nn/modules/head.py"]
    for path in paths:
        snapshot = OUT / "sources" / (path.stem + "_" + sha(path)[:16] + path.suffix)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
        sources.append({"path": str(path), "sha256": sha(path), "snapshot": str(snapshot)})
    save(OUT / "execution_manifest.json", {"sources": sources, "command": sys.argv, "seed": 20261101,
        "checkpoint": {"path": str(CHECKPOINT), "sha256": sha(CHECKPOINT)},
        "existing_run": {"path": "results/semantic10_smoke_v1/run.json", "sha256": sha(ROOT / "results/semantic10_smoke_v1/run.json")},
        "training_contract": {"path": "configs/training_pilot_v1/smoke_debug.json", "sha256": sha(ROOT / "configs/training_pilot_v1/smoke_debug.json")},
        "environment": {"python": sys.version, "platform": platform.platform(), "packages": {name: importlib.metadata.version(name)
            for name in ("torch", "ultralytics", "onnx", "onnxruntime-gpu", "numpy", "opencv-python")}},
        "new_optimizer_steps": 0, "real_training_executed": False, "scope": "当前导出执行版本；不回填8步历史训练时源码"})


def write_report(result):
    rows = "\n".join(f'| {r["id"]} | {r["max_abs_logits"]:.9g} | {r["allclose_rtol1e3_atol1e4"]} | {r["torch_cpu_vs_ort_cpu_different_pixels"]} | {r["old_smoke_gpu_vs_cpu_ort_different_pixels"]} |'
                     for r in result["comparisons"])
    text = f"""# 实际8步调试权重十类CPU导出通路

本批使用真实8步debug checkpoint，SHA={CHECKPOINT_SHA256}，没有用随机probe替代，也没有新增训练。权重和ONNX均为engineering_debug_only，不代表感知质量合格或正式部署。

## 严格加载与转换

全部{result['strict_loaded_tensors']}个state_dict项strict加载且逐值一致，包含实际训练过的主classifier/aux_head；missing/extra均空、无重置。CPU FP32 eval，前后state未改变={result['state_unchanged_after_export']}。源checkpoint和合同/schema/输入绑定及当前导出源码快照见execution_manifest.json、strict_load_audit.json。

手动torch.onnx.export，固定images=[1,3,480,640]→logits=[1,10,60,80] float32，head.export=false；checker通过={result['checker_pass']}，图无ArgMax={not result['contains_argmax']}，实际pilot-v0.2中文ID/name和debug角色写入ONNX metadata。没有覆盖19类或默认模型。

## 同CPU后处理主判定

只用已批准公开X01/X14工作PNG，源图/mask/annotation/schema和原批准内容＋批准时mask摘要重新核对。RGB/255、完整画面等比fit+114补边，两backend输入tensor SHA完全相同；两次cv2.INTER_LINEAR恢复连续logits、去padding后NumPy argmax，没有掺入reduceArgMax候选。

| 图 | Torch CPU vs ORT CPU maxabs logits | rtol1e-3/atol1e-4 | 同CPU恢复类别差像素 | 旧smoke GPU mask vs本次CPU ORT差像素 |
| --- | --- | --- | --- | --- |
{rows}

structural_numerical_pass={result['structural_numerical_pass']}；pixel_exact_pass={result['pixel_exact_pass']}。逐图inputhash/变换、raw logits、差异坐标及截断标志见export_check.json；CPU对照均finite。旧smoke使用GPU模型和Torch GPU插值，后端与后处理都不同，因此与旧GPU mask的差异不直接归为导出错误；主判定是共享同CPU后处理的Torch/ORT对照。本批没有准确率评分。

## 无Torch纯CPU入口与离线包

独立semantic10_cpu_v1.py只导入stdlib/ORT/NumPy/OpenCV，实际session仅CPUExecutionProvider；shape/dtype/input-output name/class-name/schema/debug角色不符拒绝。PC全新子进程一次两图，torch_imported={result['standalone_pc']['torch_imported']}，forbidden_python_modules={result['standalone_pc']['forbidden_python_modules']}，providers={result['standalone_pc']['providers']}。sys.modules只证明无Torch/CUDA Python模块，CPU EP名单单列，不把可用provider列表误当GPU执行。

offline_bundle包含ONNX、schema、config、入口、2张工作PNG、PC参考低分辨率logits/类别mask和bundle_manifest.json逐文件SHA。入口不下载、不安装依赖；复制包后使用已有ORT/NumPy/OpenCV环境。PC过程RSS见pc_cpu_run/result.json，单次耗时不是FPS/P95/10Hz基准。

## 四种状态与CM5边界

| 状态 | 本批证据 |
| --- | --- |
| 资料支持 | 已装semantic实现与十类协议对应；CPU ORT接口实际核验，保留当前源码/依赖/配置摘要 |
| 转换成功 | 实际8步checkpoint→十类连续logits ONNX，checker/metadata/同CPU数值对照如上 |
| 目标运行 | PC纯CPU两图通过；CM5本次SSH连接超时，未运行十类，不能写目标板通过 |
| 整机并行 | 未测，未隔离/变更背景服务，未取得本次板端内存与服务状态，无并行或10Hz结论 |

CM5只尝试一次既有SSH连接（8秒超时设置），失败后停在离线包，没有远端命令/上传/安装/服务操作，见cm5_connection_check.json。历史板端环境记录不是本次验证。CM5仍是测试平台；未转换RKNN、无RK3588板实测，未验证最终眼镜＋随身盒集成、距离/通行/避障。

## 复现

纯CPU运行（输出目录必须是新目录）：

```powershell
.venv/Scripts/python.exe results/semantic10_debug_export_v1/offline_bundle/semantic10_cpu_v1.py --config results/semantic10_debug_export_v1/offline_bundle/config.json --output results/manual_semantic10_cpu_01
```

导出入口为app/semantic10_debug_export_v1.py，本次已经完成，无具体回归不重复导出。当前导出源码执行后未变={result['source_files_unchanged_after_execution']}；这些是本次导出快照，不冒充此前8步训练时未捕获的自有源码版本。完成后停止新实验，不继续训练或测试矩阵。
"""
    (OUT / "十类调试权重CPU导出报告.md").write_text(text, encoding="utf-8")


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    CFG.mkdir(parents=True, exist_ok=True)
    if sha(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("真实8步checkpoint摘要不匹配")
    capture_sources()
    run = read(ROOT / "results/semantic10_smoke_v1/run.json")
    admission = read(ROOT / "results/semantic10_smoke_v1/admission_at_start.json")
    contract = ROOT / "configs/training_pilot_v1/smoke_debug.json"
    if (run.get("optimizer_steps") != 8 or run.get("completed") is not True
            or run["weights"]["sha256"] != CHECKPOINT_SHA256 or sha(contract) != run["training_contract_sha256"]):
        raise ValueError("8步run/合同绑定不匹配")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if (ckpt.get("artifact_role") != "engineering_debug_only" or ckpt.get("trained_optimizer_steps") != 8
            or ckpt.get("formal_training_completed") is not False):
        raise ValueError("不能使用未训练probe或其他角色checkpoint")
    schema = ckpt["schema"]
    schema_check(schema)
    model = SemanticSegmentationModel(ckpt["yaml"], ch=3, nc=10, verbose=False).float().cpu()
    loaded = model.load_state_dict(ckpt["state_dict"], strict=True)
    model.names = dict(ckpt["names"])
    if [model.names.get(i, model.names.get(str(i))) for i in range(10)] != NAMES:
        raise ValueError("checkpoint ID/name不匹配")
    model.eval()
    model.model[-1].export = False
    state = {k: v.clone() for k, v in model.state_dict().items()}
    audit = []
    for key, value in state.items():
        if not torch.equal(value, ckpt["state_dict"][key]):
            raise ValueError("strict加载后值不同:" + key)
        audit.append({"key": key, "shape": list(value.shape), "dtype": str(value.dtype), "sha256": array_sha(value.numpy())})
    save(OUT / "strict_load_audit.json", {"loaded": audit, "missing": loaded.missing_keys, "extra": loaded.unexpected_keys,
         "reset": [], "checkpoint_sha256": CHECKPOINT_SHA256, "new_optimizer_steps": 0})
    with torch.inference_mode():
        dummy = torch.zeros(1, 3, 480, 640)
        actual = model(dummy)
        if actual.shape != (1, 10, 60, 80) or not bool(torch.isfinite(actual).all()):
            raise ValueError("实际十类FP32 eval输出不符")
        torch.onnx.export(model, dummy, MODEL, opset_version=17, dynamo=False,
                          input_names=["images"], output_names=["logits"], do_constant_folding=True)
    graph = onnx.load(MODEL)
    for key, value in {"artifact_role": "engineering_debug_only", "schema_version": "pilot-v0.2",
                       "class_names_json": json.dumps(NAMES, ensure_ascii=False), "protocol": "semantic10_continuous_logits_fp32",
                       "trained_checkpoint_sha256": CHECKPOINT_SHA256, "trained_optimizer_steps": "8"}.items():
        graph.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
    onnx.checker.check_model(graph)
    onnx.save(graph, MODEL)
    if any(x.op_type == "ArgMax" for x in graph.graph.node):
        raise ValueError("连续logits图不得包含ArgMax")
    BUNDLE.mkdir(parents=True, exist_ok=False)
    (BUNDLE / "images").mkdir()
    (BUNDLE / "pc_reference").mkdir()
    shutil.copyfile(MODEL, BUNDLE / "semantic10_debug_only.onnx")
    shutil.copyfile(ROOT / "app/semantic10_cpu_v1.py", BUNDLE / "semantic10_cpu_v1.py")
    save(BUNDLE / "schema.json", schema)
    config = {"artifact_role": "engineering_debug_only", "input_shape": [1, 3, 480, 640], "output_shape": [1, 10, 60, 80],
              "input_name": "images", "output_name": "logits", "dtype": "float32",
              "preprocess": "RGB/255; aspect-fit; pad114; no crop",
              "restore": "two cv2.INTER_LINEAR logits resizes; crop padding; numpy argmax",
              "model": {"path": "semantic10_debug_only.onnx", "sha256": sha(BUNDLE / "semantic10_debug_only.onnx")},
              "schema": {"path": "schema.json", "sha256": sha(BUNDLE / "schema.json")}, "samples": []}
    references, bindings = {}, []
    for sid in ("X01", "X14"):
        binding = next(x for x in admission["items"] if x["id"] == sid)
        for role in ("image", "mask", "annotation", "schema", "source", "provenance"):
            info = binding["files"][role]
            if sha(info["path"]) != info["sha256"]:
                raise ValueError("原输入绑定过期:" + sid + "/" + role)
        annotation = read(binding["files"]["annotation"]["path"])
        approval_info = binding["approval"]
        if sha(ROOT / approval_info["path"]) != approval_info["sha256"]:
            raise ValueError("批准记录摘要过期")
        validate_human_truth(annotation, binding["files"]["mask"]["sha256"], read(ROOT / approval_info["path"]))
        if taxonomy(read(binding["files"]["schema"]["path"])) != schema:
            raise ValueError("当前标签与训练schema不同")
        source = Path(binding["files"]["image"]["path"])
        dest = BUNDLE / "images" / (sid + ".png")
        shutil.copyfile(source, dest)
        image = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
        array, tx = prepare(image)
        with torch.inference_mode():
            raw = model(torch.from_numpy(array)).numpy()
        mask = restore(raw, tx)
        references[sid] = {"logits": raw.copy(), "mask": mask, "transform": tx, "input_sha256": array_sha(array)}
        np.savez_compressed(OUT / (sid + "_torch_cpu_logits.npz"), logits=raw)
        cv2.imencode(".png", mask)[1].tofile(str(OUT / (sid + "_torch_cpu_mask.png")))
        config["samples"].append({"id": sid, "image": {"path": "images/" + sid + ".png", "sha256": sha(dest)},
                                  "wh": [image.shape[1], image.shape[0]], "input_tensor_sha256": array_sha(array)})
        bindings.append({"id": sid, "files": binding["files"], "approval": approval_info,
                         "approved_content_sha256": content_hash(annotation), "input_tensor_sha256": array_sha(array), "transform": tx})
    save(OUT / "input_binding.json", bindings)
    save(BUNDLE / "config.json", config)
    save(CFG / "cpu_bundle_config.json", config)
    save(CFG / "export_contract.json", {"checkpoint_sha256": CHECKPOINT_SHA256, "onnx_sha256": sha(MODEL),
         "schema": schema, "training_contract_sha256": sha(contract), "bundle_config_sha256": sha(BUNDLE / "config.json"),
         "portable_config_base": "results/semantic10_debug_export_v1/offline_bundle", "new_training_steps": 0})
    command = [sys.executable, str(BUNDLE / "semantic10_cpu_v1.py"), "--config", str(BUNDLE / "config.json"),
               "--output", str(OUT / "pc_cpu_run")]
    p = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120,
                       creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    (OUT / "pc_cpu_stdout.log").write_text(p.stdout, encoding="utf-8")
    (OUT / "pc_cpu_stderr.log").write_text(p.stderr, encoding="utf-8")
    if p.returncode:
        raise RuntimeError("纯CPU入口失败:" + p.stderr[-1000:])
    standalone = read(OUT / "pc_cpu_run/result.json")
    comparisons = []
    for item in standalone["samples"]:
        sid = item["id"]
        with np.load(OUT / "pc_cpu_run" / (sid + ".npz"), allow_pickle=False) as archive:
            raw = archive["logits"]
        mask = cv2.imread(str(OUT / "pc_cpu_run" / (sid + ".png")), cv2.IMREAD_UNCHANGED)
        old_mask_path = Path(next(x for x in run["validation"]["samples"] if x["id"] == sid)["png"])
        old_mask = cv2.imread(str(old_mask_path), cv2.IMREAD_UNCHANGED)
        ref = references[sid]
        if item["input_tensor_sha256"] != ref["input_sha256"] or item["transform"] != ref["transform"]:
            raise ValueError("独立CPU入口预处理不一致")
        coordinates = np.argwhere(mask != ref["mask"])
        comparisons.append({"id": sid, "input_tensor_sha256": ref["input_sha256"], "transform": ref["transform"],
                            "raw_shape": list(raw.shape), "finite": bool(np.isfinite(raw).all()),
                            "max_abs_logits": float(np.abs(raw - ref["logits"]).max()),
                            "allclose_rtol1e3_atol1e4": raw.shape == ref["logits"].shape and bool(np.allclose(raw, ref["logits"], rtol=1e-3, atol=1e-4)),
                            "torch_cpu_vs_ort_cpu_different_pixels": len(coordinates),
                            "difference_coordinates_yx_first20": coordinates[:20].tolist(), "coordinates_truncated": len(coordinates) > 20,
                            "old_smoke_gpu_vs_cpu_ort_different_pixels": int((mask != old_mask).sum()),
                            "old_smoke_gpu_mask_sha256": sha(old_mask_path), "primary_comparison": "same CPU restoration for both backends"})
        shutil.copyfile(OUT / "pc_cpu_run" / (sid + ".npz"), BUNDLE / "pc_reference" / (sid + ".npz"))
        shutil.copyfile(OUT / "pc_cpu_run" / (sid + ".png"), BUNDLE / "pc_reference" / (sid + ".png"))
    shutil.copyfile(OUT / "pc_cpu_run/result.json", BUNDLE / "pc_reference/result.json")
    save(BUNDLE / "bundle_manifest.json", [{"path": str(p.relative_to(BUNDLE)).replace("\\", "/"), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in BUNDLE.rglob("*") if p.is_file() and p.name != "bundle_manifest.json"])
    execution = read(OUT / "execution_manifest.json")
    result = {"artifact_role": "engineering_debug_only", "checkpoint_sha256": CHECKPOINT_SHA256,
              "onnx": {"path": str(MODEL), "sha256": sha(MODEL), "bytes": MODEL.stat().st_size},
              "strict_loaded_tensors": len(audit), "checker_pass": True, "contains_argmax": False,
              "comparisons": comparisons, "standalone_pc": standalone,
              "structural_numerical_pass": all(x["finite"] and x["allclose_rtol1e3_atol1e4"] for x in comparisons),
              "pixel_exact_pass": all(x["torch_cpu_vs_ort_cpu_different_pixels"] == 0 for x in comparisons),
              "state_unchanged_after_export": all(torch.equal(v, model.state_dict()[k]) for k, v in state.items()),
              "checkpoint_unchanged": sha(CHECKPOINT) == CHECKPOINT_SHA256,
              "source_files_unchanged_after_execution": all(sha(x["path"]) == x["sha256"] for x in execution["sources"]),
              "cm5_executed": False, "cm5_reason": "一次SSH连接超时；停止离线包，不重试、不上传",
              "rknn_converted": False, "integrated_parallel_system_validated": False,
              "new_optimizer_steps": 0, "accuracy_evaluated": False, "standalone_command": command}
    save(OUT / "export_check.json", result)
    write_report(result)
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in OUT.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps({"structural_numerical_pass": result["structural_numerical_pass"], "pixel_exact_pass": result["pixel_exact_pass"],
                      "comparisons": comparisons, "pure_cpu_torch_imported": standalone["torch_imported"], "cm5_executed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()

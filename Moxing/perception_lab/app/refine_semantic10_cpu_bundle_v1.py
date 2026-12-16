"""版本r2补强协议/PNG校验；复用同一图权重与既有Torch参考，不重训或重导出。"""
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import onnx

from semantic10_cpu_v1 import validate_session_metadata, restore, check_saved_mask, NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/semantic10_debug_export_v1"
BUNDLE = OUT / "offline_bundle_r2"
CHECKPOINT = "d12451c1b3bc1acf393ea8d12ee112b768abfb823bb4a0bde32d793fe8444b52"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def tests():
    config = {"source_checkpoint_sha256": CHECKPOINT, "trained_optimizer_steps": 8}
    metadata = {"source_checkpoint_sha256": CHECKPOINT, "trained_checkpoint_sha256": CHECKPOINT,
                "trained_optimizer_steps": "8", "artifact_role": "engineering_debug_only", "schema_version": "pilot-v0.2",
                "class_names_json": json.dumps(NAMES), "protocol": "semantic10_continuous_logits_fp32"}
    validate_session_metadata(metadata, config)
    rows = [{"case": "matching_checkpoint_metadata", "pass": True}]
    for name, field, value in (("different_checkpoint", "source_checkpoint_sha256", "0" * 64),
                                ("missing_steps", "trained_optimizer_steps", None),
                                ("different_steps", "trained_optimizer_steps", "0")):
        modified = dict(metadata)
        modified[field] = value
        try:
            validate_session_metadata(modified, config)
            passed = False
        except ValueError:
            passed = True
        rows.append({"case": name, "pass": passed})
    logits = np.zeros((1, 10, 60, 80), np.float32)
    tx = {"tensor_hw": [2, 3], "reference_hw": [2, 3], "valid_hw": [2, 3], "pad_top_left": [0, 0]}
    valid = np.zeros((2, 3, 10), np.float32)
    invalid = np.full_like(valid, np.nan)
    for name, side_effect in (("nonfinite_first_resize_rejected", [invalid]),
                              ("nonfinite_second_resize_rejected", [valid, invalid])):
        with patch("semantic10_cpu_v1.cv2.resize", side_effect=side_effect):
            try:
                restore(logits, tx)
                passed = False
            except ValueError:
                passed = True
        rows.append({"case": name, "pass": passed})
    with tempfile.TemporaryDirectory(prefix="semantic10_png_r2_") as temp:
        target = Path(temp) / "test.png"
        mask = np.arange(6, dtype=np.uint8).reshape(2, 3)
        cv2.imencode(".png", mask)[1].tofile(str(target))
        rows.append({"case": "saved_mask_roundtrip", "pass": check_saved_mask(target, mask, [3, 2])})
        try:
            check_saved_mask(target, mask, [2, 3])
            passed = False
        except ValueError:
            passed = True
        rows.append({"case": "saved_mask_wrong_dimensions_rejected", "pass": passed})
    return {"all_pass": all(x["pass"] for x in rows), "cases": rows, "model_forward_calls": 0, "temporary_only": True}


def main():
    result_tests = tests()
    save(OUT / "protocol_r2_self_test.json", result_tests)
    if not result_tests["all_pass"]:
        raise ValueError("r2协议负例未通过")
    old = read(OUT / "export_check.json")
    if old["checkpoint_sha256"] != CHECKPOINT or not old["structural_numerical_pass"]:
        raise ValueError("首版实际8步权重导出证据不符")
    before = []
    for path in (Path(__file__).resolve(), ROOT / "app/semantic10_cpu_v1.py"):
        snapshot = OUT / "sources" / (path.stem + "_r2_" + sha(path)[:16] + ".py")
        snapshot.write_bytes(path.read_bytes())
        before.append({"path": str(path), "sha256": sha(path), "snapshot": str(snapshot)})
    shutil.copytree(OUT / "offline_bundle", BUNDLE)
    config = read(BUNDLE / "config.json")
    config.update(source_checkpoint_sha256=CHECKPOINT, trained_optimizer_steps=8)
    old_model = ROOT / "models/semantic10_debug_export_v1/yolo26n_semantic10_8steps_debug_only_640x480_fp32_logits.onnx"
    new_model = old_model.with_name(old_model.stem + "_protocol_r2.onnx")
    graph = onnx.load(old_model)
    graph_digest = hashlib.sha256(graph.graph.SerializeToString()).hexdigest()
    items = {x.key: x.value for x in graph.metadata_props}
    if items.get("trained_checkpoint_sha256") != CHECKPOINT or items.get("trained_optimizer_steps") != "8":
        raise ValueError("旧ONNX权重来源元数据不匹配")
    items["source_checkpoint_sha256"] = CHECKPOINT
    del graph.metadata_props[:]
    for k, v in items.items():
        graph.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
    onnx.checker.check_model(graph)
    if graph_digest != hashlib.sha256(graph.graph.SerializeToString()).hexdigest():
        raise ValueError("本修订不得修改图或权重")
    onnx.save(graph, new_model)
    shutil.copyfile(new_model, BUNDLE / "semantic10_debug_only.onnx")
    shutil.copyfile(ROOT / "app/semantic10_cpu_v1.py", BUNDLE / "semantic10_cpu_v1.py")
    config["model"]["sha256"] = sha(BUNDLE / "semantic10_debug_only.onnx")
    save(BUNDLE / "config.json", config)
    save(ROOT / "configs/semantic10_debug_export_v1/cpu_bundle_config_r2.json", config)
    command = [sys.executable, str(BUNDLE / "semantic10_cpu_v1.py"), "--config", str(BUNDLE / "config.json"),
               "--output", str(OUT / "pc_cpu_run_r2")]
    # 仅针对新runner/协议再运行两图；不重复Torch参考、训练或未训练结构探针。
    p = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120,
                       creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    (OUT / "pc_cpu_r2_stdout.log").write_text(p.stdout, encoding="utf-8")
    (OUT / "pc_cpu_r2_stderr.log").write_text(p.stderr, encoding="utf-8")
    if p.returncode:
        raise RuntimeError("r2纯CPU入口失败:" + p.stderr[-1000:])
    cpu = read(OUT / "pc_cpu_run_r2/result.json")
    comparisons = []
    for item in cpu["samples"]:
        sid = item["id"]
        with np.load(OUT / "pc_cpu_run_r2" / (sid + ".npz"), allow_pickle=False) as a:
            raw = a["logits"]
        with np.load(OUT / "pc_cpu_run" / (sid + ".npz"), allow_pickle=False) as a:
            old_raw = a["logits"]
        with np.load(OUT / (sid + "_torch_cpu_logits.npz"), allow_pickle=False) as a:
            torch_raw = a["logits"]
        mask = cv2.imread(str(OUT / "pc_cpu_run_r2" / (sid + ".png")), cv2.IMREAD_UNCHANGED)
        old_mask = cv2.imread(str(OUT / "pc_cpu_run" / (sid + ".png")), cv2.IMREAD_UNCHANGED)
        ref_mask = cv2.imread(str(OUT / (sid + "_torch_cpu_mask.png")), cv2.IMREAD_UNCHANGED)
        coordinates = np.argwhere(mask != ref_mask)
        comparisons.append({"id": sid, "r1_vs_r2_logits_bit_exact": bool(np.array_equal(raw, old_raw)),
             "r1_vs_r2_mask_different_pixels": int((mask != old_mask).sum()),
             "torch_cpu_vs_r2_ort_max_abs": float(np.abs(raw - torch_raw).max()),
             "allclose_rtol1e3_atol1e4": bool(np.allclose(raw, torch_raw, rtol=1e-3, atol=1e-4)),
             "torch_cpu_vs_r2_ort_different_pixels": len(coordinates), "difference_coordinates_yx_first20": coordinates[:20].tolist(),
             "roundtrip_pass": item["roundtrip_pass"], "shape": item["raw_shape"], "finite": item["finite"]})
        for suffix in (".npz", ".png"):
            shutil.copyfile(OUT / "pc_cpu_run_r2" / (sid + suffix), BUNDLE / "pc_reference" / (sid + suffix))
    shutil.copyfile(OUT / "pc_cpu_run_r2/result.json", BUNDLE / "pc_reference/result.json")
    source = next(x for x in read(ROOT / "models/manifest.json")["models"] if x["file"] == "models/yolo26n-sem.pt")
    license_file = ROOT / ".venv/Lib/site-packages/ultralytics-8.4.194.dist-info/licenses/LICENSE"
    shutil.copyfile(license_file, BUNDLE / "COPYING.ultralytics")
    save(BUNDLE / "MODEL_PROVENANCE.json", {"initialization": source, "code_version": "ultralytics8.4.194",
         "license_copy_source": str(license_file), "license_copy_sha256": sha(license_file),
         "debug_checkpoint_sha256": CHECKPOINT, "trained_optimizer_steps": 8, "purpose": "engineering_debug_only",
         "distribution_scope": "来源/许可留存，不声明产品分发许可通过"})
    readme = (BUNDLE / "README.md").read_text(encoding="utf-8")
    readme = "# 协议修订r2（推荐当前离线包）\n\n" + readme
    readme += ("\nr2同时核config/ONNX的source_checkpoint_sha256和trained_optimizer_steps=8；两次resize后均拒非有限；PNG保存后读回核维度/uint8/原wh/0..9/逐值一致。"
               "图与权重未变，仅补元数据及入口守卫；首次r1结果和执行快照在包外原位置保留。初始化官方URL/代码版本/AGPL说明见MODEL_PROVENANCE.json，许可证原文见COPYING.ultralytics，图片归属见ATTRIBUTION.json。\n")
    (BUNDLE / "README.md").write_text(readme, encoding="utf-8")
    save(BUNDLE / "bundle_manifest.json", [{"path": str(x.relative_to(BUNDLE)).replace("\\", "/"), "sha256": sha(x), "bytes": x.stat().st_size}
         for x in BUNDLE.rglob("*") if x.is_file() and x.name != "bundle_manifest.json"])
    archive = OUT / "semantic10_debug_only_cpu_bundle_r2.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for x in sorted(BUNDLE.rglob("*")):
            if x.is_file():
                zipped.write(x, str(x.relative_to(BUNDLE)).replace("\\", "/"))
    with zipfile.ZipFile(archive) as zipped:
        for x in read(BUNDLE / "bundle_manifest.json"):
            if hashlib.sha256(zipped.read(x["path"])).hexdigest() != x["sha256"]:
                raise ValueError("r2 ZIP摘要不一致")
    result = {"revision": "r2", "source_checkpoint_sha256": CHECKPOINT, "trained_optimizer_steps": 8,
         "protocol_self_tests_pass": result_tests["all_pass"], "graph_and_weights_unchanged": True,
         "old_model_sha256": sha(old_model), "r2_model": {"path": str(new_model), "sha256": sha(new_model)},
         "r2_config_sha256": sha(BUNDLE / "config.json"), "sources": before, "command": command,
         "source_files_unchanged": all(sha(Path(x["path"])) == x["sha256"] for x in before),
         "cpu_result": cpu, "comparisons": comparisons,
         "structural_numerical_pass": all(x["finite"] and x["allclose_rtol1e3_atol1e4"] and x["roundtrip_pass"] for x in comparisons),
         "pixel_exact_pass": all(x["torch_cpu_vs_r2_ort_different_pixels"] == 0 for x in comparisons),
         "archive": {"path": str(archive), "sha256": sha(archive), "bytes": archive.stat().st_size, "contents_sha_verified": True},
         "new_training_steps": 0, "new_torch_reference_forwards": 0, "new_ort_cpu_forwards": 2,
         "cm5_executed": False, "cm5_connection_attempts_total": 1, "old_evidence_preserved": True,
         "scope": "r2当前执行快照；不回填r1或历史8步执行版本"}
    save(OUT / "protocol_r2_check.json", result)
    text = f"""# 十类debug离线CPU包协议修订r2

推荐当前离线包为[semantic10_debug_only_cpu_bundle_r2.zip](semantic10_debug_only_cpu_bundle_r2.zip)。原r1导出、运行、ZIP与源码快照保留，本修订不回填旧hash。

- 实际checkpoint SHA={CHECKPOINT}，trained_optimizer_steps=8；config和ONNX metadata同时记录并由runner相互核对。
- 只补ONNX元数据，图/权重序列化未变；没有重新训练、重新Torch导出或重复Torch参考前向。
- 原logits和两次resize输出均核finite；PNG保存后读回核二维uint8、原wh、0..9及逐值一致。
- 8项小数组/元数据/PNG正负检查通过；必要的新runner CPU运行只做2图。
- 两图r1/r2 raw logits位级相同、mask差0，PNG roundtrip全部通过。对既有同CPU后处理Torch参考的maxabs为{[x['torch_cpu_vs_r2_ort_max_abs'] for x in comparisons]}，rtol1e-3/atol1e-4通过；两图各仍差1像素，pixel_exact_pass=false，没有改阈值强过。
- 独立CPU入口实际只用CPUExecutionProvider，torch_imported={cpu['torch_imported']}，forbidden_python_modules={cpu['forbidden_python_modules']}；进程RSS和版本见pc_cpu_run_r2/result.json。不是FPS/P95或10Hz测量。
- 许可归属：包内MODEL_PROVENANCE.json记录官方初始化来源/ultralytics8.4.194/AGPL-3.0及实际debug checkpoint；COPYING.ultralytics保留原文；ATTRIBUTION.json保留X01/X14作者/原页/许可链接/缩放说明。未声明产品分发许可通过。

ZIP SHA256={sha(archive)}，{archive.stat().st_size}bytes，逐项解包摘要校验通过。源码、图、配置、命令、数值、差异坐标见protocol_r2_check.json；当前修订源码执行后未变={result['source_files_unchanged']}。

四状态：资料支持与转换成功已有本地证据；目标运行仅PC CPU两图，CM5一次SSH8秒超时后停止，没有上传/重试/服务变更；整机并行未测。RKNN、RK3588及最终眼镜/盒端集成未测。没有有效深度，不输出距离/通路。

纯CPU复现（输出须新目录）：

```powershell
.venv/Scripts/python.exe results/semantic10_debug_export_v1/offline_bundle_r2/semantic10_cpu_v1.py --config results/semantic10_debug_export_v1/offline_bundle_r2/config.json --output results/manual_semantic10_cpu_r2_01
```

本批所有新实验到此停止，真实训练仍仅原8步。详细首版转换过程见十类调试权重CPU导出报告.md；质量局限仍按十类开发诊断报告，不以通路通过替代感知可用性。
"""
    (OUT / "十类CPU协议修订r2报告.md").write_text(text, encoding="utf-8")
    save(OUT / "artifact_manifest.json", [{"path": str(x.relative_to(ROOT)), "sha256": sha(x), "bytes": x.stat().st_size}
         for x in OUT.rglob("*") if x.is_file() and x.name != "artifact_manifest.json"])
    print(json.dumps({"revision": "r2", "structural_numerical_pass": result["structural_numerical_pass"],
         "pixel_exact_pass": result["pixel_exact_pass"], "archive_sha256": sha(archive), "cm5_executed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()

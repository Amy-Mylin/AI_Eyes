"""将已完成的十类CPU证据封成离线包；只派生文件，不运行模型或连接设备。"""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/semantic10_debug_export_v1"
BUNDLE = OUT / "offline_bundle"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    metadata = read(OUT / "export_check.json")
    if not metadata["structural_numerical_pass"] or metadata["standalone_pc"]["torch_imported"]:
        raise ValueError("CPU通路尚未验证，不能打包为已运行证据")
    registry = read(ROOT / "results/xiamen_ns_v1/inputs.json")
    items = [x for x in registry["items"] if x["id"] in {"X01", "X14"}]
    save(BUNDLE / "ATTRIBUTION.json", [{"id": x["id"], "author": x["author"], "source_page": x["file_page"],
         "license": x["license"], "license_url": x["license_url"], "original_sha256": x["original_sha256"],
         "changes": "来自项目既有完整画面工作PNG；相对摄影源等比缩小，未裁视场；模型预测仅为工程调试输出"} for x in items])
    readme = """# 十类8步调试模型离线CPU包

只用于工程通路验证。不是正式训练完成，不是质量/避障/距离/可通行或10Hz验收。

模型来自实际8步checkpoint；连续FP32 logits输入[1,3,480,640]、输出[1,10,60,80]。
使用已有Python环境中的onnxruntime、numpy、opencv-python（Linux可headless）。入口不下载、不安装依赖。
PC验过ORT1.23.2/NumPy2.2.6/OpenCV4.12；目标环境实际兼容性须重新记录，不能拿PC通过代替板端通过。

在此包目录运行，输出须新目录：

```text
已有环境的python semantic10_cpu_v1.py --config config.json --output cpu_check_01
```

只运行一次X01/X14两张工作图，CPUExecutionProvider；入口拒不符的schema/模型shape/dtype/name/摘要。
无Torch/CUDA Python模块导入，无模型训练，无摄像头/网络接口。低分辨率logits及类别mask与实际RSS写到新输出。
pc_reference为本次PC CPU参考，不是真值。主Torch CPU vs ORT CPU数值容差通过，各图有1像素类别差，pixel_exact未通过；详见包外export_check.json。
schema.json说明pilot-v0.2精确ID/name。图片作者/原页/许可证/变更见ATTRIBUTION.json；代码及ONNX承接Ultralytics AGPL-3.0来源，未核产品分发许可，不把本地研究包当作商业许可结论。

本次CM5连接一次超时，未上传或运行，未核实实时服务/内存；不得称CM5十类部署通过。
bundle_manifest.json列除它自身以外的全部文件SHA256。解压与跨机复制后先核摘要；不要把旧19类或随机probe替换到本包。
"""
    (BUNDLE / "README.md").write_text(readme, encoding="utf-8")
    save(BUNDLE / "bundle_manifest.json", [{"path": str(p.relative_to(BUNDLE)).replace("\\", "/"), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in BUNDLE.rglob("*") if p.is_file() and p.name != "bundle_manifest.json"])
    archive = OUT / "semantic10_debug_only_cpu_bundle.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for path in sorted(BUNDLE.rglob("*")):
            if path.is_file():
                output.write(path, str(path.relative_to(BUNDLE)).replace("\\", "/"))
    # 验证封包内容字节摘要，不把“写完ZIP”当作封包通过。
    with zipfile.ZipFile(archive) as packaged:
        for entry in read(BUNDLE / "bundle_manifest.json"):
            if hashlib.sha256(packaged.read(entry["path"])).hexdigest() != entry["sha256"]:
                raise ValueError("ZIP内容摘要不符:" + entry["path"])
    snapshot = OUT / "sources" / (Path(__file__).stem + "_" + sha(Path(__file__))[:16] + ".py")
    snapshot.write_bytes(Path(__file__).read_bytes())
    value = {"archive": str(archive), "archive_sha256": sha(archive), "bytes": archive.stat().st_size,
             "bundle_manifest_sha256": sha(BUNDLE / "bundle_manifest.json"), "zip_contents_verified": True,
             "packager_source_sha256": sha(Path(__file__)), "packager_source_snapshot": str(snapshot),
             "scope": "导出之后的纯封包步骤，不改原执行脚本/结果；无模型调用或板端操作"}
    save(OUT / "package.json", value)
    report = OUT / "十类调试权重CPU导出报告.md"
    text = report.read_text(encoding="utf-8")
    text += f"\n离线ZIP：[semantic10_debug_only_cpu_bundle.zip](semantic10_debug_only_cpu_bundle.zip)，SHA256={value['archive_sha256']}，{value['bytes']}bytes。ZIP逐项摘要核对通过；封包步骤源码快照独立记录在package.json，不回填导出执行时版本。\n"
    report.write_text(text, encoding="utf-8")
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in OUT.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    main()

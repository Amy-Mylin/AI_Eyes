"""从本次B导出的真实JSON生成报告；不改B历史训练结果。"""
from pathlib import Path
from training_gate_v1 import ROOT, read, sha, save


def main():
    folder = ROOT / "results/development_pilot_B_export_v1"
    result = read(folder / "export_check.json")
    profiles = "\n".join(f"| {p['id']} | {p['input_shape']} | {p['output_shape']} | {p['model']['sha256']} |"
                         for p in result["profiles"])
    rows = "\n".join(f"| {r['id']} | {r['profile']} | {r['max_abs_logits']:.9g} | {r['allclose_rtol1e3_atol1e4']} | {r['different_pixels']} | {r['png_roundtrip_pass']} |"
                     for r in result["comparisons"])
    text = f"""# B末轮真实520步权重：三档CPU工程导出

工程数值通路通过，感知质量不通过。使用B实际last_epoch20.pt，SHA={result['source_checkpoint_sha256']}，artifact_role=development_pilot_only；不是8步权重、随机probe或质量已通过的正式部署模型。本批新增optimizer步数0、板端执行false。

## 固定profile

| profile（H×W） | 输入NCHW | 输出NCHW | ONNX SHA256 |
| --- | --- | --- | --- |
{profiles}

960×544用于C03/C17，960×640用于X01，736×960用于X14。其他输入张量shape未验证且入口拒绝。三个ONNX均连续float32十通道低分辨率logits，checker通过、图无ArgMax。364个state_dict项strict加载并逐值核对，missing/extra/reset均空，导出后state未变。

## 同CPU后处理对照

RGB/255、完整画面长边960+stride32居中114补边，实际输入tensor SHA及变换与B末轮诊断原记录相同。Torch CPU与ORT CPU共享预处理，均两次连续cv2.INTER_LINEAR logits恢复（第一次到输入大小、去pad、第二次到原工作图），最后NumPy argmax。没有先ArgMax再放大类别图。

| 输入 | profile | max abs logits | allclose rtol1e-3/atol1e-4 | 类别差像素 | PNG回读逐值一致 |
| --- | --- | ---: | --- | ---: | --- |
{rows}

structural_numerical_pass={result['structural_numerical_pass']}；pixel_exact_pass={result['pixel_exact_pass']}。这两个判定独立保留。本批四图类别差像素均0；完整差异坐标文件仍保存为每图_differences.npz。实际连续logits与PNG、逐图input SHA/变换在Torch参考和pc_cpu_run内，不用数值成功覆盖B感知失败。

## 纯ORT离线入口与绑定

新入口app/development_pilot_cpu_v1.py及包内同名副本只导入stdlib、ORT、NumPy、OpenCV。实际独立子进程以隔离bundle为cwd执行三session四图，providers=[CPUExecutionProvider]，torch_imported=false，forbidden_python_modules=[]。没有安装、下载、连接板端或触碰默认模型。一次耗时/进程内存只用于这次运行记录，不作为FPS/P95/10Hz或整机并行性能结论。

运行器核checkpoint来源SHA/路径、520步角色、合同原文件与正文摘要、schema/十类ID名称、profile、固定shape/dtype/input-output name、模型包内路径和SHA、输入图片/输入tensor SHA；PNG保存后回读检查二维uint8、原尺寸、合法ID及逐值roundtrip。实际来源/人审输入重新验证，当前执行源码与上游tasks/head及环境版本另有快照，不回填B历史训练快照。

离线包：{result['bundle']['path']}，{result['bundle']['bytes']:,} bytes，SHA={result['bundle']['sha256']}。bundle_manifest.json逐文件列SHA，包内包含三模型、schema、B合同、配置、独立入口、四张工作图、PC参考logits/PNG及纯CPU运行结果。

入口复现（输出必须新目录；已有相同环境）：

```powershell
.venv/Scripts/python.exe results/development_pilot_B_export_v1/offline_bundle/development_pilot_cpu_v1.py --config results/development_pilot_B_export_v1/offline_bundle/config.json --output results/manual_B_cpu_new_directory
```

本批已经执行，不因报告生成重复推理。导出源入口app/export_development_pilot_B_v1.py有独占新目录保护，不覆盖已完成执行。

## 保留B质量失败与产品边界

B已知seen2：道路→ground80.72%，台阶→ground45.67%，台阶召回11.23%；类4及人6未预测。train固定ROI：C03扶手as-ground83.51%、C05椅腿64.05%、C17椅腿48.05%、C14可见脚部89.76%；public train自然地面2 TP=0/378298。mIoU增加不能遮掩这些失败。B原报告/曲线/失败图/源码/快照/权重保持冻结，本批只新增工程导出证据，不重写感知结论。

执行前后{result['protected_file_count']}份B和旧默认/r2保护文件SHA一致；导出代码自身与实际导出state亦未变化。随后C准备快审又检查相同保护清单通过。没有连接CM5/RK3588或其他板，没有板端性能、最终眼镜＋随身计算盒独立运行、整机并行、距离/通过空间或行走安全验证。当前三个导出模型仅供开发测试。
"""
    target = folder / "B三档CPU工程导出报告.md"
    if target.exists():
        raise RuntimeError("报告已存在，不覆盖")
    target.write_text(text, encoding="utf-8")
    save(folder / "report_generation.json", {"source_result_sha256": sha(folder / "export_check.json"),
        "report_sha256": sha(target), "reporter_sha256": sha(Path(__file__)), "new_optimizer_steps": 0,
        "model_forward_calls": 0, "scope": "导出完成后从真实结果只读生成报告"})


if __name__ == "__main__":
    main()

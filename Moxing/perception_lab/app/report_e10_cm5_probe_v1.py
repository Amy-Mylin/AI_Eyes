"""只读取主控取回的唯一CM5局部探针结果；不连接板端、不再运行模型。"""
from pathlib import Path
import json
import numpy as np
from training_gate_v1 import ROOT, read, save, sha

OUT = ROOT / "results/e10_cm5_probe_v1"


def main():
    pc = read(OUT/"export_check.json")
    board = read(OUT/"board_run_01/board_result.json")
    start = read(OUT/"board_run_01/start_resources.json")
    assert pc["structural_numerical_pass"] and len(pc["profiles"]) == 1
    assert board["status"] == "completed_local_probe" and not board["stop_reasons"]
    worker = board["worker_result"]
    assert worker["forwards"] == 6 and worker["torch_imported"] is False
    assert all(r["raw_allclose_rtol1e3_atol1e4"] and r["PNG_roundtrip"] for r in worker["samples"])
    records = worker["samples"]
    samples = [json.loads(line) for line in (OUT/"board_run_01/resource_samples.jsonl").read_text().splitlines()]
    peak_temp = max([board["initial"]["temperature_c"],board["final"]["temperature_c"]]+[r["temperature_c"] for r in samples])
    summary = {"PC_single_profile_export": pc, "board_local_probe": board,
        "actual_worker_PID": worker["actual_inference_pid"], "finite_passes": 6,
        "pipeline_range_ms": [min(r["pipeline_ms_not_saving"] for r in records),max(r["pipeline_ms_not_saving"] for r in records)],
        "peak_temperature_c": peak_temp, "background_process_snapshot": start["background_top_process_name_RSS"],
        "local_inference_numerical_path_pass": True, "current_CPU_pipeline_meets_10Hz_200ms": False,
        "quality_accepted": False, "joint_camera_depth_window_started": False,
        "report_new_model_forwards": 0, "other_processes_modified": False}
    save(OUT/"summary.json", summary)
    lines = "\n".join(f"|{r['id']}|{r['repeat']} ({'首轮' if r['first_pass_for_sample'] else '后续'})|{r['preprocess_ms']:.2f}|{r['forward_ms']:.2f}|{r['restore_ms']:.2f}|{r['pipeline_ms_not_saving']:.2f}|{r['max_abs_logits']:.9g}|{r['pixel_differences']}|" for r in records)
    md = f"""# E单profile CPU包与CM5一次局部探针

结论：**E的CPU文件回放加载/数值通路已通过，但当前FP32 960×544 CPU流程约327～343ms，不满足10Hz/200ms目标。** 这不是隔离单模型、相机、深度、并行、热稳态或质量验收；两工作日整机评估窗口没有开始。

唯一模型为E last20/520步，源SHA=202c739f050442052dee588ee700e433df4203f09e77cc7439c55672686d4cdc；pilot-v0.2十类。strict364项，ONNX单RGB [1,3,960,544]→[1,10,120,68]连续FP32 logits，无ArgMax、GT或权图输入。PC只核C05/C17，TorchCPU/ORTCPU均allclose且mask差0像素，PNG回读通过；许可/配置/两图/参考/纯CPU入口/board_probe都在小包，没有Windows环境或Torch依赖。

主控上传并在EYES/aarch64复用既有venv执行唯一局部短测；本执行仅读取取回文件，没有SSH或新前向。实际推理PID={worker['actual_inference_pid']}，ORT{worker['ORT']}、NumPy{worker['NumPy']}、OpenCV{worker['OpenCV']}，CPU EP，intra2/inter1/spin0/CV2线程2。含导入/加载墙钟{board['wall_seconds_including_import']:.3f}s，导入{worker['import_ms']:.2f}ms、session加载{worker['session_load_ms']:.2f}ms，守卫未触发。总量只有两图各3次，不作稳定P95或长期FPS承诺。

|图|轮次|读图/预处理ms|前向ms|恢复ms|单次流程ms（不含保存）|对PC raw maxabs|类别差像素|
|---|---|---:|---:|---:|---:|---:|---:|
{lines}

6次raw allclose(rtol1e-3,atol1e-4)，不是raw逐值全等；全部mask与PC ORT参考逐像素一致，PNG回读通过。源包15份manifest与ZIP SHA已由主控核，板端input tensor摘要也符合冻结配置。没有给旧8步/B/C包改名。

资源：监视到实际推理PID峰RSS={board['max_observed_own_peak_RSS_bytes']/2**20:.2f}MiB；worker内部末次读到VmHWM={worker['process_memory']['peak_RSS_bytes']/2**20:.2f}MiB，父守卫随后读到的峰值略高，取较大观测值报告。MemAvailable起/止/最低={board['initial']['MemAvailable_bytes']/2**30:.3f}/{board['final']['MemAvailable_bytes']/2**30:.3f}/{board['min_MemAvailable_bytes']/2**30:.3f}GiB。温度{board['initial']['temperature_c']:.2f}→{board['final']['temperature_c']:.2f}℃，观测峰{peak_temp:.2f}℃；throttled均0x0，swap free/pswpin/pswpout无变化。不能把速度不足写成4GB内存不够。

非隔离背景：开始快照含llama-server RSS 2188544KiB（约2.09GiB）和其他Python进程，都未终止/更改；模型驻留不等于同时生成交互的联合负载测试。前向、原图恢复和预处理分别占约185/86/57ms，PC的CUDA恢复不是ARM后端，不能把PC20Hz复制成CM5成绩。

最终包：{pc['bundle']['path']}，{pc['bundle']['bytes']} bytes，SHA={pc['bundle']['sha256']}。可展开目录offline_bundle。包名已改single_profile，仅改文件名，内容/SHA不变，初始执行JSON/源码快照保留。board_probe开跑MemAvailable≥1.25GiB；低于768MiB、自身RSS>768MiB、75℃/新降频/swap压力即只结束本次子进程，58秒内部停止预留60秒总限；实际未触发。没有重新测第二线程/输入/模型方案。

下一步结论停在局部：E CPU通路可用、当前配置实时指标不足；仍缺E实际采集、有效深度与同步标定、几何/运动/离线交互代表负载、持续温升与完整系统余量。没有新训练、相机/麦克风、默认替换、服务修改或后续模型/工具链安装。
"""
    (OUT/"CPU局部验证结果.md").write_text(md,encoding="utf-8")
    html_rows="".join(f"<tr><td>{r['id']}</td><td>{r['repeat']} {'首轮' if r['first_pass_for_sample'] else '后续'}</td><td>{r['preprocess_ms']:.2f}</td><td>{r['forward_ms']:.2f}</td><td>{r['restore_ms']:.2f}</td><td>{r['pipeline_ms_not_saving']:.2f}</td><td>{r['max_abs_logits']:.9g}</td><td>{r['pixel_differences']}</td></tr>" for r in records)
    page=f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>E CPU局部探针</title><style>body{{font:16px/1.7 system-ui;max-width:1300px;margin:28px auto;padding:0 20px;color:#172033;background:#f8fafc}}.note{{padding:18px;background:#fff1f2;border-left:6px solid #d97706}}table{{width:100%;border-collapse:collapse;background:white}}td,th{{padding:8px;border:1px solid #cbd5e1}}.scroll{{overflow:auto}}a{{color:#0369a1}}</style><h1>E单profile CPU包：CM5一次局部验证</h1><p class='note'><b>CPU加载与数值通路通过；当前配置每次约327～343ms，不满足10Hz/200ms目标。</b>进程峰RSS约286.5MiB，最低MemAvailable约1.58GiB，未见内存/温度/降频/swap退出；不能据此断言4GB不够。只有两图6次，非稳定时延、相机/深度或整机结论。</p><p><a href='CPU局部验证结果.md'>短结果</a> · <a href='summary.json'>汇总JSON</a> · <a href='board_run_01/board_result.json'>主控取回原始结果</a> · <a href='export_check.json'>PC导出数值</a> · <a href='E_last20_single_profile_cpu_bundle.zip'>唯一单profile包</a> · <a href='../perception_latency_v1/index.html'>PC CUDA/诊断优化结果</a></p><p>EYES/aarch64，实际推理PID1969；CPU EP/intra2/inter1/spin0/CV2线程2，未导入Torch。含导入/加载墙钟3.123s；两图各首轮＋后续两轮，共6次，守卫无触发。全部raw logits在PC容差内，全部类别图差0像素；不把raw SHA不同说成全等。</p><div class='scroll'><table><tr><th>图</th><th>轮次</th><th>预处理ms</th><th>前向ms</th><th>恢复ms</th><th>流程ms（不含保存）</th><th>raw maxabs</th><th>像素差</th></tr>{html_rows}</table></div><h2>资源与背景</h2><p>温度47.4→49.05℃、峰{peak_temp:.2f}℃；throttled=0x0，swap无变化。MemAvailable起/止/最低={board['initial']['MemAvailable_bytes']/2**30:.3f}/{board['final']['MemAvailable_bytes']/2**30:.3f}/{board['min_MemAvailable_bytes']/2**30:.3f}GiB。背景llama-server约2.09GiB RSS及其他Python进程保留，未隔离、未杀用户进程。完整起止/采样/背景及原始PNG/NPZ均在board_run_01。</p><h2>边界</h2><p>单输入H960×W544、十类连续FP32 logits，2图PC最小核对后由主控运行，未做三profile、更多图、第二线程或分辨率筛选。PC CUDA优化不等于ARM加速，当前CPU瓶颈主要在前向、恢复和预处理。仍缺实际RGB/有效深度/同步标定与联合代表负载，两工作日窗口未开始。模型质量和五类命名未通过，默认不变。</p></html>"""
    (OUT/"index.html").write_text(page,encoding="utf-8")
    latency=ROOT/"results/perception_latency_v1/index.html"
    text=latency.read_text(encoding="utf-8").replace("<h2>保留边界</h2>","<p><a href='../e10_cm5_probe_v1/index.html'><b>随后独立完成的E CPU包与CM5两图局部结果</b></a>：CPU通路可用，约327～343ms/次，不是PC CUDA速度迁移。</p><h2>保留边界</h2>",1)
    latency.write_text(text,encoding="utf-8")
    print(json.dumps({"CPU_board_summary_completed":True,"new_forwards":0,"pipeline_range_ms":summary['pipeline_range_ms'],
        "actual_PID_peak_RSS_MiB":board['max_observed_own_peak_RSS_bytes']/2**20,"not_10Hz":True},ensure_ascii=False))


if __name__ == "__main__":
    main()

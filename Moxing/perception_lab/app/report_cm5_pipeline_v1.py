"""汇总真实CM5日志，区分受干扰记录、有效短测与持续运行。"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cm5_pipeline_v1"
CASES = [
    ("原恢复，2线程", "isolated_quick_v2/baseline_t2"),
    ("低内存恢复，2线程", "isolated_quick_v2/per_class_t2"),
    ("原恢复，4线程", "isolated_quick_v2/baseline_t4"),
    ("低内存恢复，4线程", "isolated_quick_v2/per_class_t4"),
    ("原恢复＋新叠加，4线程", "isolated_lut_sustain_v1/baseline_t4"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def summarize(name, rel):
    path = OUT / rel
    summary = read(path / "summary.json")
    meta = read(path / "metadata.json")
    cold = read(path / "cold_start.json")
    frames = lines(path / "frames.jsonl")
    telemetry = lines(path / "telemetry.jsonl")
    control = read(path.parent / "service_control.json")
    run = next(r for r in control["runs"] if r["name"] == path.name)
    assert control["test_completed"] and "isolation_lost" not in control
    assert run["isolation_checks"] > 0 and all(s["ActiveState"] == "inactive" and s["MainPID"] == "0" for s in run["final_service_states"].values())
    assert meta["providers"] == ["CPUExecutionProvider"] and not meta["torch_imported"]
    temps = [v for row in telemetry for v in row["temperature_c"].values()]
    rss = [row["process"]["proc_status_kib"].get("VmRSS", 0) / 1024 for row in telemetry]
    means = {k: float(np.mean([f[k] for f in frames])) for k in summary["latency"]}
    first = [f["frame_ms"] for f in frames if f["elapsed_s"] <= 60]
    last = [f["frame_ms"] for f in frames if f["elapsed_s"] >= frames[-1]["elapsed_s"] - 60]
    elapsed = telemetry[-1]["elapsed_s"]
    early_rss = [row["process"]["proc_status_kib"].get("VmRSS", 0) / 1024 for row in telemetry if 15 <= row["elapsed_s"] <= 75]
    late_rss = [row["process"]["proc_status_kib"].get("VmRSS", 0) / 1024 for row in telemetry if row["elapsed_s"] >= elapsed - 60]
    return {
        "name": name, "path": rel, "frames": summary["frames"], "duration_s": summary["measured_seconds"],
        "file_replay_fps": summary["throughput_file_replay_fps"], "latency": summary["latency"], "mean_ms": means,
        "peak_process_mib": summary["peak_process_memory"]["ru_maxrss"] / 1024,
        "rss_first_mib": rss[0], "rss_last_mib": rss[-1],
        "rss_early_mean_mib": float(np.mean(early_rss)), "rss_last_minute_mean_mib": float(np.mean(late_rss)),
        "max_sampled_process_swap_kib": max(r["process"]["proc_status_kib"].get("VmSwap", 0) for r in telemetry),
        "min_system_available_mib": min(r["meminfo_kib"]["MemAvailable"] / 1024 for r in telemetry),
        "temperature_min_c": min(temps), "temperature_max_c": max(temps),
        "temperature_end_c": list(telemetry[-1]["temperature_c"].values()),
        "throttled_start": meta["background_start"]["throttled"], "throttled_end": summary["background_end"]["throttled"],
        "cold_start": cold, "pc_mask_comparison": summary["pc_mask_comparison"],
        "first_minute_p95_ms": float(np.percentile(first, 95)), "last_minute_p95_ms": float(np.percentile(last, 95)),
        "known_ai_services_kept_inactive": True, "known_ai_services_checks": run["isolation_checks"],
        "service_states_restored": control["original_active_states_restored"], "runtime_guards_removed": control["runtime_guards_removed"],
    }


def main():
    rows = [summarize(name, rel) for name, rel in CASES]
    validation = read(OUT / "overlay_board_validation/comparison.json")
    assert validation["all_identical"]
    result = {"date": "2026-11-01", "scope": "CM5 CPU, 640x480 n-sem public19, full-file replay to1280 overlay, no live camera/depth/SLAM/audio",
              "runs": rows, "overlay_equal_on_four_board_images": True,
              "excluded_runs": {"isolated_quick_v1": "已知AI服务被其他入口重新启动；作废隔离性能结论，保留失败证据",
                                "background_smoke_baseline_t2": "原有服务运行下12帧短测，仅作功能检查",
                                "background_smoke_per_class_t2": "原有服务运行下12帧短测，仅作功能检查"}}
    (OUT / "measured_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    candidate, original = rows[-1], rows[2]
    improvement = (candidate["file_replay_fps"] / original["file_replay_fps"] - 1) * 100
    table = "\n".join(f"| {r['name']} | {r['frames']} / {r['duration_s']:.1f}s | {r['file_replay_fps']:.2f} | {r['latency']['frame_ms']['p50']:.1f} / {r['latency']['frame_ms']['p95']:.1f} | {r['peak_process_mib']:.1f} |" for r in rows)
    stage = "\n".join(f"| {label} | {candidate['latency'][key]['p50']:.2f} | {candidate['latency'][key]['p95']:.2f} |" for key,label in [("read_ms","读取文件"),("decode_ms","PNG解码"),("preprocess_ms","RGB/缩放/补边/归一化"),("forward_ms","模型前向"),("restore_ms","结果恢复与类别选择"),("overlay_ms","彩色叠加"),("frame_ms","完整图像流程")])
    text = f"""# CM5单模型与完整图像处理实测

日期：2026年11月1日。实际板：Raspberry Pi Compute Module 5 Rev 1.0，4GB，aarch64、Debian13、Python3.13.5；ORT1.23.2 CPU、NumPy2.2.6、OpenCV4.12.0.88。独立环境，没有使用Torch/CUDA。

## 结论

现有n语义模型已在CM5真实运行；完整图像流程的内存不是当前首要限制，速度仍低于项目至少10Hz目标。保留n作为专用训练基线，当前结果不支持升级s来解决速度问题，也不支持把CM5纯CPU路线直接定为最终整机方案。

已实际做一处等输出优化：把每帧RGB查表及反向通道复制改为预构建BGR表和OpenCV查表。板端4张既有输入及类别图的颜色/叠加结果逐字节一致。相对4线程原流程，循环吞吐提高约{improvement:.1f}%；不改变模型、分割类别、输入尺寸或恢复插值。该结论只覆盖本次4图和当前版本。

## 条件和有效结果

网络输入640×480，公开19类n模型，参考PNG完整画面约1280×960，最终类别与叠加图恢复到参考图坐标。四张真实照片X04/X05/X06/X14循环回放，batch1、模型常驻、ORT CPU only、inter-op1、spin0，OpenCV线程与ORT线程同设。每个配置为新进程，首帧和8帧预热不计暖机百分位。

| 配置 | 有效帧数/时长 | 文件回放吞吐fps | 完整流程P50/P95 ms | 进程生命周期峰值MiB |
| --- | ---: | ---: | ---: | ---: |
{table}

frame_ms含读取、解码、图像变换、前向、输出恢复和叠加。日志、遥测、首次保存与PC-mask核查在frame_ms外，但计入循环吞吐。重复文件可能命中系统缓存，不能叫作真实相机帧率或曝光至提示时延。进程峰值包含启动、热身与图像缓冲；不是模型文件大小，也不是整机总内存。

## 新叠加配置的分段结果

| 步骤 | P50 ms | P95 ms |
| --- | ---: | ---: |
{stage}

分段百分位不能直接相加作为完整流程百分位；准确总时延以frame_ms为准。

## 持续运行、启动与资源

- 新叠加配置实测{candidate['duration_s']:.1f}秒/{candidate['frames']}帧。首分钟P95={candidate['first_minute_p95_ms']:.1f}ms，末分钟P95={candidate['last_minute_p95_ms']:.1f}ms。
- 采样温度范围{candidate['temperature_min_c']:.1f}～{candidate['temperature_max_c']:.1f}℃；结束温度{candidate['temperature_end_c']}℃。降频/欠压原始状态见measured_summary.json的起止记录。
- 早段RSS均值{candidate['rss_early_mean_mib']:.1f}MiB，末分钟均值{candidate['rss_last_minute_mean_mib']:.1f}MiB；进程采样VmSwap最大{candidate['max_sampled_process_swap_kib']}KiB。整机可用内存最小{candidate['min_system_available_mib']:.1f}MiB，不能把整机差值归因于本模型。
- 当前进程首次结果用时{candidate['cold_start']['process_to_first_frame_ms']:.1f}ms，其中导入{candidate['cold_start']['imports_ms']:.1f}ms、ORT会话加载{candidate['cold_start']['session_load_ms']:.1f}ms；没有清空OS缓存，不是断电冷启动测试。之前电脑CUDA的76秒异常未由本次定位根因。
- 本轮只是约5分钟单模型持续检查，未完成30分钟正式稳定性、功耗、外壳表面温度或真实多任务余量验收。

## 服务干扰及清理

最初isolated_quick_v1虽已暂停两项服务，但随后又观察到它们运行，主控停止了该轮测速。发现现有服务之间有启动依赖，但具体发起方未查清；没有改动其他旧程序来追查。该轮数据保留并排除，不据其3.4fps等数字判断隔离表现。

经用户再次允许关闭两项服务，测试期间使用运行时ConditionPathExists限制重新启动，并每5秒检查两项服务为inactive/MainPID0。有效结果取isolated_quick_v2与isolated_lut_sustain_v1。原服务文件和开机启用状态未修改；两轮结束后都移除了运行时保护并按此前约定恢复原活动状态。证据见各目录service_control.json、system_isolated.json和system_after_restore.json。其他操作系统后台仍存在，未宣称整机完全无其他负载。

## 下一步取舍

1. 测试入口保留BGR LUT叠加候选与原实现对照；低内存恢复虽省内存但本轮更慢，暂不作为速度优先默认。
2. 当前仍可按n模型推进专用数据和训练，不因这个部署问题换成更大的s。640档尚未满足完整流程至少10Hz；计划960档、自训10类、量化与加速运行器都需另测，不能外推。
3. 把部署加速/流水线检查提前：先核查目标加速器或RK3588的真实语义分割转换支持，再讨论最终平台。此次没有采购、安装RKNN或修改主方案。
4. 尚无有效深度、人体空间检查、SLAM或语音并行，本轮没有真实距离、通行判断、行走指令或模型准确率结果。

## 文件与复现

- [机器可读汇总](measured_summary.json)、[实验设置](实验设置.md)。
- [4组有效短测](isolated_quick_v2/)、[新叠加持续运行](isolated_lut_sustain_v1/)、[板端叠加字节一致性](overlay_board_validation/comparison.json)。
- 运行入口与Linux参数见[配置说明](../../configs/cm5_pipeline_v1/README.md)。run_cm5_isolated_v1.py只在已获授权的维护窗口使用，会临时停两项服务并在finally恢复。
- 在电脑工程根目录运行`.\\.venv\\Scripts\\python.exe app\\report_cm5_pipeline_v1.py`可从已下载原始日志重建本报告。

systemd运行时条件含义依据[官方unit说明](https://www.freedesktop.org/software/systemd/man/latest/systemd.unit.html#ConditionPathExists=)，服务实际状态以保存的板端证据为准。
"""
    (OUT / "CM5实测报告.md").write_text(text, encoding="utf-8")
    plot(rows)
    print(json.dumps({"rows": len(rows), "optimized_fps": candidate["file_replay_fps"], "optimized_peak_mib": candidate["peak_process_mib"], "service_states_restored": all(r["service_states_restored"] for r in rows)}, ensure_ascii=False))


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.3), gridspec_kw={"width_ratios": [2.2, 1]})
    groups = [
        ("读图与解码", ["read_ms", "decode_ms"], "#8babc8"),
        ("图像预处理", ["reference_resize_ms", "preprocess_ms"], "#b4bdc9"),
        ("模型推理", ["forward_ms"], "#315d94"),
        ("结果恢复", ["restore_ms"], "#e4a14a"),
        ("彩色叠加", ["overlay_ms"], "#58a28e"),
    ]
    y = np.arange(len(rows))
    accumulated = np.zeros(len(rows))
    for label, keys, color in groups:
        values = np.array([sum(r["mean_ms"][k] for k in keys) for r in rows])
        left.barh(y, values, left=accumulated, color=color, height=0.6, label=label)
        accumulated += values
    left.set_yticks(y, [r["name"] for r in rows])
    left.invert_yaxis()
    left.set_xlabel("每帧平均耗时（ms）；各步骤平均值可相加")
    left.set_title("完整图像处理的时间花在哪里")
    left.set_xlim(0, max(accumulated) * 1.15)
    for index, value in enumerate(accumulated):
        left.text(value + 2, index, f"{value:.0f}", va="center", fontsize=10)
    right.barh(y, [r["peak_process_mib"] for r in rows], color=["#315d94", "#83b0d1", "#315d94", "#83b0d1", "#58a28e"], height=0.6)
    right.set_yticks(y, [""] * len(rows))
    right.invert_yaxis()
    right.set_xlim(0, max(r["peak_process_mib"] for r in rows) * 1.22)
    right.set_xlabel("进程生命周期峰值（MiB）")
    right.set_title("完整进程内存")
    for index, r in enumerate(rows):
        right.text(r["peak_process_mib"] + 3, index, f"{r['peak_process_mib']:.0f}", va="center", fontsize=10)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.15)
        axis.set_axisbelow(True)
    fig.suptitle("CM5实测｜640×480公开n模型＋1280参考图恢复与叠加", fontsize=15, y=0.98)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.055), frameon=False)
    fig.text(0.5, 0.015, "4张真实图片循环回放；前4组各60秒，最后一组约5分钟；不含实际相机/深度/SLAM/语音", ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    fig.savefig(OUT / "CM5性能对比.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

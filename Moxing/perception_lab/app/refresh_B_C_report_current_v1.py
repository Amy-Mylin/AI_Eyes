"""同步当前报告入口；旧报告/英文图先归档，训练与导出执行证据保持原样。"""
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
from training_gate_v1 import read, save, sha
from roi_weighted_contract_v1 import FIXED_ROIS


def main():
    current = ROOT / "results/roi_weighted_development_v1/review"
    final = ROOT / "results/B_C_final_review_v1"
    export_dir = ROOT / "results/roi_weighted_C_export_v1"
    history = current / "history_before_export_current_note_20261102"
    history.mkdir(exist_ok=False)
    baseline = {}
    for name in ("C实际结果与B末轮对照.md", "summary.json", "review.html", "artifact_manifest.json", "B_C_summary.png"):
        source = current / name
        shutil.copyfile(source, history / name)
        baseline[str(source.relative_to(ROOT))] = sha(source)
    save(history / "history_manifest.json", {"reason": "C导出完成前的训练收尾报告及英文图原字节；不回填训练证据", "original_sha256": baseline})
    payload = read(ROOT / "results/roi_weighted_development_v1/B_vs_C_last20.json")
    runs = {"B": read(ROOT / "results/development_pilot_v1/stage_B/result.json"),
            "C": read(ROOT / "results/roi_weighted_development_v1/stage_C/result.json")}
    export = read(export_dir / "export_check.json")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    ids = list(FIXED_ROIS)
    labels = ["C03 栏杆", "C05 椅脚", "C06 椅脚", "C17 小椅脚", "C14 局部足部"]
    model_names = {"B": "标准训练B", "C": "重点加权C"}
    for shift, role, color in ((-.18, "B", "#64748b"), (.18, "C", "#0f766e")):
        for axis, metric in zip(axes[0], ("exact_class_recall", "as_ground")):
            bars = axis.bar(np.arange(5)+shift, [payload[role]["fixed_ROIs"][sid][metric]*100 for sid in ids],
                            width=.36, color=color, label=model_names[role])
            axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        rows = runs[role]["epochs"]
        axes[1, 0].plot([r["epoch"] for r in rows], [r["seen_dev_miou"]*100 for r in rows], color=color, label=model_names[role])
        groups = ["campus_train", "public_train", "seen_dev_holdout"]
        axes[1, 1].bar(np.arange(3)+shift, [payload[role]["groups"][g]["fixed_GT_supported_miou_auxiliary"]*100 for g in groups],
                       width=.36, color=color, label=model_names[role])
    axes[0, 0].set_title("已见训练ROI：正确分为目标类别比例（越高越好）")
    axes[0, 1].set_title("已见训练ROI：误分地面比例（越低越好）")
    for axis in axes[0]:
        axis.set_xticks(np.arange(5), labels)
        axis.set_ylabel("目标GT像素百分比（%）")
        axis.set_ylim(0, 105)
    axes[1, 0].set_title("仅2张已看开发图：非独立测试，不据此挑C轮次", fontsize=11)
    axes[1, 0].set_xlabel("轮数")
    axes[1, 0].set_ylabel("原mIoU（%）；union>0类集合可能变化")
    axes[1, 1].set_title("同GT支持类辅助分数；不是泛化准确率")
    axes[1, 1].set_xticks(np.arange(3), ["校园训练18", "公开训练8", "已看开发2"])
    axes[1, 1].set_ylabel("相同GT支持类mIoU（%）")
    for axis in axes.flat:
        axis.legend()
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("训练关注有效，但对外图变差；B/C均未通过质量验收", fontsize=15)
    figure = current / "B_C_summary_中文.png"
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    note = ("当前工程状态：C last20已完成唯一最小三档四图CPU导出（960×544：C03/C17；960×640：X01；736×960：X14）。"
            "数值allclose通过，整体pixel_exact=false：前三图差0像素，X14差2像素。"
            "只有单RGB推理输入，没有GT/权图输入。质量验收、默认部署替换和板端验证均未通过/未执行。")
    report = current / "C实际结果与B末轮对照.md"
    text = report.read_text(encoding="utf-8")
    text = text.replace("本次结束后停止训练，不追加轮数/权重/seed试验，不导出C、不改默认、不连接板端。", "本次训练已结束，不追加轮数/权重/seed试验；随后已完成获授权的唯一最小C工程导出，默认和板端未改变。")
    text = text.replace("C是否进行工程导出由主控根据本次实际结果另行决定。", "C工程导出当前状态见文首；后续不再新增实验。")
    text = text.replace("概览图：B_C_summary.png", "当前中文概览图：B_C_summary_中文.png；旧英文B_C_summary.png作为历史保留")
    text = text.replace("## 预注册与实际执行一致性", note + "\n\n[当前最终总览](../../B_C_final_review_v1/index.html) · [C离线包](../../roi_weighted_C_export_v1/C_last20_three_profiles_cpu_bundle.zip) · [C工程检查](../../roi_weighted_C_export_v1/export_check.json)\n\n## 预注册与实际执行一致性", 1)
    report.write_text(text, encoding="utf-8")
    summary = read(current / "summary.json")
    summary.update(C_export_executed=True, C_export_scope="三固定profile四图，唯一最小CPU工程验证",
        C_export_numerical_pass=True, C_export_pixel_exact_pass=False, C_export_X14_difference_pixels=2,
        C_export_bundle=export["bundle"], C_export_check="results/roi_weighted_C_export_v1/export_check.json",
        current_final_review="results/B_C_final_review_v1/index.html", current_Chinese_summary_figure="results/roi_weighted_development_v1/review/B_C_summary_中文.png",
        quality_accepted_for_walking=False, deployment_accepted=False, default_changed=False, board_executed=False,
        C_training_process_peak_RSS_bytes=None)
    save(current / "summary.json", summary)
    page = current / "review.html"
    text = page.read_text(encoding="utf-8").replace("src='B_C_summary.png'", "src='B_C_summary_中文.png'")
    text = text.replace("<h1>C固定20轮520步：与B固定末轮完整对照</h1>", "<h1>C固定20轮520步：与B固定末轮完整对照</h1><p class='note'>" + note + "</p><p><a href='../../B_C_final_review_v1/index.html'>当前最终中文总览</a> · <a href='../../roi_weighted_C_export_v1/C_last20_three_profiles_cpu_bundle.zip'>C三档CPU离线包</a> · <a href='../../roi_weighted_C_export_v1/export_check.json'>工程检查</a></p>")
    page.write_text(text, encoding="utf-8")
    page = final / "index.html"
    text = page.read_text(encoding="utf-8").replace("<h2>训练与开发参考</h2>", "<h2>中文总览</h2><img src='../roi_weighted_development_v1/review/B_C_summary_中文.png'><h2>训练与开发参考</h2>")
    page.write_text(text, encoding="utf-8")
    snap = current / ("current_reporter_" + sha(Path(__file__))[:16] + ".py")
    shutil.copyfile(Path(__file__), snap)
    allowed = ["C实际结果与B末轮对照.md", "summary.json", "review.html", "artifact_manifest.json"]
    save(current / "current_report_revision.json", {"authorization": "主控2026-11-02要求同步当前导出状态与中文图，训练/导出执行证据不回填",
        "historical_original_sha256": baseline, "authorized_current_document_changes": [str((current/n).relative_to(ROOT)) for n in allowed],
        "current_sha256": {str((current/n).relative_to(ROOT)): sha(current/n) for n in allowed if n != "artifact_manifest.json"},
        "history_directory": str(history.relative_to(ROOT)), "new_quality_forward_calls": 0, "new_optimizer_steps": 0,
        "reporter_source_sha256": sha(Path(__file__))})
    save(current / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
        for p in current.rglob("*") if p.is_file() and p != current / "artifact_manifest.json"])
    print(json.dumps({"current_export_flag": True, "C_numeric_pass": True, "C_pixel_exact": False,
        "Chinese_summary": str(figure.relative_to(ROOT)), "history_preserved": True, "new_forward_calls": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()

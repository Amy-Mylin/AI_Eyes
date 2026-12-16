"""R1/R2交付核验与结果判读；只处理已有结果，不新增训练、推理或格式导出。"""
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
from html.parser import HTMLParser
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
from training_gate_v1 import read, save, sha
from head_warmup_contract_v1 import OUT, CFG, HEAD_KEYS, INITIAL_D_SHA, validate_contract
from head_warmup_development_v1 import verify_frozen


def main():
    review = OUT / "review"
    summary = read(review / "summary.json")
    r1 = ROOT / "results/pretrain_source_R1_v1"
    assert read(r1 / "R1_result.json")["completed"]
    assert not validate_contract(read(CFG / "contract.json"), read(CFG / "admission.json"), execution=True)
    verify_frozen(read(OUT / "frozen_inputs/manifest.json"))
    baseline = [json.loads(line) for line in (ROOT / "results/development_pilot_v1/stage_B/steps.jsonl").read_text().splitlines()]
    checks = {}
    for role in ("D", "E"):
        stage = OUT / ("stage_" + role)
        run = read(stage / "result.json")
        rows = [json.loads(line) for line in (stage / "steps.jsonl").read_text().splitlines()]
        assert [(r["epoch"], r["id"], r["input_tensor_sha256"], r["training_mask_sha256"]) for r in rows] == [
            (r["epoch"], r["id"], r["input_tensor_sha256"], r["training_mask_sha256"]) for r in baseline]
        assert len(rows) == 520 and [r["step"] for r in rows] == list(range(1, 521))
        assert all(r["warmup_non_output_state_exact"] is True for r in rows[:52])
        assert run["initialization"] == "fresh_from_original_" + ("19" if role == "D" else "150") + "class_pretrained"
        assert all(sha(Path(x["path"])) == x["sha256"] for x in run["sources"])
        for epoch in range(1, 21):
            selected = [r for r in rows if r["epoch"] == epoch]
            assert len(selected) == 26 and sum(r["valid_training_pixels"] for r in selected) == 12529695
        checks[role] = {"optimizer_steps": 520, "phase_counts": {"output_only": 52, "full_network": 468},
            "all_B_order_RGB_GT_exact": True, "all_52_frozen_state_checks": True, "epoch_valid_GT": 12529695,
            "strict_reload_pass": run["last_checkpoint"]["strict_state_exact"], "BN_changed_buffers": run["changed_buffer_tensors"],
            "CPU_peak_from_actual_training_PID": run["actual_training_python_pid"], "CPU_process_memory": run["CPU_process_memory"]}
    protected = read(OUT / "protected_before.json")
    assert all(sha(ROOT / p) == digest for p, digest in protected.items())
    # 新报告的初稿留存，训练result和旧B/C报告完全不改。
    history = review / "history_initial_report"
    history.mkdir(exist_ok=False)
    for name in ("R1_R2实际结果.md", "index.html", "summary.json", "artifact_manifest.json"):
        shutil.copyfile(review / name, history / name)
    metric = summary["metrics"]
    b, d, e = [metric[role]["groups"]["seen_dev_holdout"] for role in ("B", "D", "E")]
    readout = ("**当前读数：ADE来源的E改善了这两张开发图的道路/地面区分，但并未解决细障碍、路沿和人。** "
        f"同GT支持九类辅助mIoU：B={b['fixed_GT_supported_miou']:.2%}，D={d['fixed_GT_supported_miou']:.2%}，E={e['fixed_GT_supported_miou']:.2%}。"
        f"道路误作ground0：B={b['classes'][1]['as_ground_pixels']}/450664（{b['classes'][1]['as_ground_rate']:.2%}），"
        f"D={d['classes'][1]['as_ground_pixels']}/450664（{d['classes'][1]['as_ground_rate']:.2%}），"
        f"E={e['classes'][1]['as_ground_pixels']}/450664（{e['classes'][1]['as_ground_rate']:.2%}）。"
        f"E ground P/R={e['ground0']['precision']:.2%}/{e['ground0']['recall']:.2%}。"
        "但E路沿TP=0/16864、人TP=0/28067；台阶TP=16686/103692、召回仅16.09%，同时有74799个台阶FP。"
        "E在五个训练ROI上也没有稳定提升：C03栏杆、C05/C06/C17椅脚误地面分别为93.26%、75.26%、97.85%、74.35%；C14足部exact仍为0。"
        "因此E仅是后续新数据验证的开发候选，不能只突出47.14%mIoU，更不能替换默认部署。"
        "D的这组52步热身配置在固定末轮未改善B，不能据此泛化成所有热身方法无效；C仍单列历史ROI4参考。")
    report = review / "R1_R2实际结果.md"
    text = report.read_text(encoding="utf-8").replace("## 本轮实际改变", readout+"\n\n## 本轮实际改变", 1)
    text += "\n\n## 来源与许可记录\n\n[官方语义模型说明](https://docs.ultralytics.com/tasks/semantic) · [Ultralytics许可](https://www.ultralytics.com/license) · [ADE20K原始条款](https://ade20k.csail.mit.edu/terms/)。本轮仅下载已核SHA的官方ADE权重，没有下载ADE原始图片；研发评测用途与最终商业用途分别记录，详见R1的asset_verification.json及license_scope.json。\n\n本次交付核验没有新增模型前向、优化器更新或格式导出。"
    report.write_text(text, encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    bars = axes[0].bar(["B原训练", "D热身", "E ADE热身"], [g["classes"][1]["as_ground_rate"]*100 for g in (b, d, e)], color=["#64748b", "#2563eb", "#059669"])
    axes[0].bar_label(bars, fmt="%.2f%%", padding=3)
    axes[0].set_title("道路误作地面下降；只在这两张开发图观察")
    axes[0].set_ylabel("道路GT450664像素中的百分比")
    axes[0].set_ylim(0, 110)
    bars = axes[1].bar(["台阶\n16686/103692", "路沿\n0/16864", "人\n0/28067"],
                        [e["classes"][i]["recall"]*100 for i in (3, 4, 6)], color=["#d97706", "#dc2626", "#dc2626"])
    axes[1].bar_label(bars, fmt="%.2f%%", padding=4)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("E目标类别召回率（%）")
    axes[1].set_title("E关键失败仍在：路沿和人TP为0")
    fig.suptitle("seen2仅已看开发参考，独立test=0；改善与失败同时保留", fontsize=13)
    fig.savefig(review / "道路改善与关键失败.png", dpi=150)
    plt.close(fig)
    page = review / "index.html"
    text = page.read_text(encoding="utf-8")
    first = "<img src='B_D_E主对照与C历史曲线.png'>"
    text = text.replace(first, "<div class='note'>"+html.escape(readout.replace("**", ""))+"</div><img src='道路改善与关键失败.png'>"+first, 1)
    page.write_text(text, encoding="utf-8")
    summary.update(readout=readout, primary_seen_comparison="fixed_GT_supported_9classes",
                   E_still_failed_classes={"curb4": {"TP": 0, "GT": 16864}, "person6": {"TP": 0, "GT": 28067},
                       "stairs3": {"TP": 16686, "GT": 103692, "recall": e["classes"][3]["recall"], "FP": 74799}},
                   E_not_stable_on_fixed_training_ROIs=True, final_delivery_checks=checks)
    save(review / "summary.json", summary)
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attrs):
            self.links.extend(v for k, v in attrs if k in ("href", "src"))
    link_counts = {}
    for path in (review / "index.html", r1 / "index.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        for value in parser.links:
            if not value.startswith(("https:", "http:", "#")):
                assert (path.parent / unquote(value)).resolve().exists(), value
        link_counts[str(path.relative_to(ROOT))] = len(parser.links)
    for rel in ("data/xiamen_capture_v1/annotation_progress.json", "data/xiamen_capture_v1/annotation_usage_current_v1.json"):
        path = ROOT / rel
        old = OUT / "current_status_before_R1_R2_finalize" / path.name
        old.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, old)
        value = read(path)
        value.update(training_started=True, R1_native_source_observation_completed=True,
            R2_head_warmup_completed=True, R2_training_updates={"D": 520, "E": 520},
            latest_development_review="results/head_warmup_development_v1/review/index.html",
            R2_development_candidate="E_for_new_data_validation_only", quality_accepted_for_walking=False,
            deployment_accepted=False, formal_training_completed=False, formal_generalization_ready=False)
        value["development_training_updates"].update(D=520, E=520)
        value["training_scope"] = "校园18＋公开8参加有限开发A52/B520/C520/D520/E520；D/E独立初始化，不是续训；质量与独立泛化未验收"
        save(path, value)
    assert all(sha(ROOT / p) == digest for p, digest in protected.items())
    for folder in (OUT / "stage_D", OUT / "stage_E", r1):
        save(folder / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
            for p in folder.rglob("*") if p.is_file() and p != folder / "artifact_manifest.json"])
    for source in (Path(__file__), ROOT / "app/run_head_warmup_R2_v1.py"):
        dest = OUT / "delivery_sources" / (source.stem+"_"+sha(source)[:16]+".py")
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
    save(OUT / "delivery_checks.json", {"passed": True, "R1_native_classes": [19, 150], "R1_real_forwards": 16,
        "R2": checks, "protected_file_count": len(protected), "protected_files_unchanged": True,
        "HTML_links_checked": link_counts, "new_postprocessing_forward_calls": 0,
        "default_changed": False, "board_accessed": False, "new_model_export": False,
        "experiment_budget_finished_no_additional_runs": True})
    save(review / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
        for p in review.rglob("*") if p.is_file() and p != review / "artifact_manifest.json"])
    print(json.dumps({"R1_R2_delivery_complete": True, "protected_file_count": len(protected), "HTML_links": link_counts,
        "D_steps": 520, "E_steps": 520, "no_more_experiments": True, "quality_deployment_accepted": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()

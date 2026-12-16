"""R1/R2中文总览：B/D/E末轮主对照，C历史参考；只读保存结果，不新增模型前向。"""
import csv
import html
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/head_warmup_development_v1"
REVIEW = OUT / "review"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from annotation_pilot_v1 import font
from semantic10_metrics_v1 import rasterize_owner, region_mask
from training_gate_v1 import read, save, sha
from head_warmup_contract_v1 import HEAD_KEYS, INITIAL_D_SHA
from roi_weighted_contract_v1 import FIXED_ROIS

STAGES = {"B": ROOT / "results/development_pilot_v1/stage_B",
          "D": OUT / "stage_D", "E": OUT / "stage_E",
          "C": ROOT / "results/roi_weighted_development_v1/stage_C"}
GROUPS = ("campus_train", "public_train", "seen_dev_holdout")
LABELS = {"B": "B 原Cityscapes直接全网", "D": "D Cityscapes先输出层热身", "E": "E ADE先输出层热身", "C": "C 历史ROI加权参考"}


def pct(value):
    return "null" if value is None else f"{value:.2%}"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def write_csv(name, rows):
    with (REVIEW / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(stage):
    train = read(stage / "diagnostics/epoch_20/train_development_diagnostic/metrics.json")
    seen = read(stage / "diagnostics/epoch_20/seen_dev_holdout/metrics.json")
    groups = {"campus_train": train["groups"]["campus_train"], "public_train": train["groups"]["public_train"],
              "seen_dev_holdout": seen["aggregate"]}
    for group in groups.values():
        ids = [x["id"] for x in group["classes"] if x["gt_support"] > 0]
        group["fixed_GT_supported_ids"] = ids
        group["fixed_GT_supported_miou"] = sum(group["classes"][i]["iou"] for i in ids)/len(ids)
    rois = {}
    for sid, rid in FIXED_ROIS.items():
        record = next(x for x in train["samples"] if x["id"] == sid)
        rois[sid] = next(x for x in record["roi"]["records"] if x["id"] == rid)
    return {"groups": groups, "fixed_ROIs": rois,
            "five_ROI_mean": {key: sum(x[key] for x in rois.values())/5 for key in ("exact_class_recall", "as_ground")}}


def charts(metrics, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    colors = {"B": "#64748b", "D": "#2563eb", "E": "#059669", "C": "#b45309"}
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for role in ("B", "D", "E"):
        rows = runs[role]["epochs"]
        axes[0, 0].plot([r["epoch"] for r in rows], [r["train_loss_mean_per_image"] for r in rows], color=colors[role], label=LABELS[role])
        axes[0, 1].plot([r["epoch"] for r in rows], [r["seen_dev_miou"]*100 for r in rows], color=colors[role], label=role+" 原mIoU")
        fixed = []
        for epoch in range(1, 21):
            group = read(STAGES[role] / f"diagnostics/epoch_{epoch:02d}/seen_dev_holdout/metrics.json")["aggregate"]
            ids = metrics[role]["groups"]["seen_dev_holdout"]["fixed_GT_supported_ids"]
            fixed.append(sum(group["classes"][i]["iou"] for i in ids)/len(ids)*100)
        axes[0, 1].plot(range(1, 21), fixed, "--", color=colors[role], label=role+" 固定GT九类")
    axes[0, 0].axvspan(1, 2, color="#e2e8f0", alpha=.8)
    axes[0, 0].set_title("B/D/E相同未加权损失；灰区为D/E仅输出层热身")
    axes[0, 0].set_ylabel("逐图平均总训练loss")
    axes[0, 1].set_title("仅2张已看开发图，非独立测试；不据此选轮次")
    axes[0, 1].set_ylabel("mIoU（%）；实线原类集合，虚线同GT集合")
    ids = list(FIXED_ROIS)
    for offset, role in ((-.25, "B"), (0, "D"), (.25, "E")):
        bars = axes[1, 0].bar(np.arange(5)+offset, [metrics[role]["fixed_ROIs"][sid]["as_ground"]*100 for sid in ids],
                              width=.25, color=colors[role], label=role)
        axes[1, 0].bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
    axes[1, 0].set_xticks(np.arange(5), ["C03栏杆", "C05椅脚", "C06椅脚", "C17小椅脚", "C14局部足部"])
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].set_title("五处固定训练ROI误作ground0；不是实例漏检率")
    axes[1, 0].set_ylabel("原GT目标像素比例（%）")
    rows = runs["C"]["epochs"]
    axes[1, 1].plot([r["epoch"] for r in rows], [r["train_loss_mean_per_image"] for r in rows], color=colors["C"], label="C加权总loss")
    axes[1, 1].set_title("C只作历史单因素参考：加权loss单独画")
    axes[1, 1].set_ylabel("C自身训练loss；不与B/D/E计算幅度收益")
    for axis in axes.flat:
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 1]):
        axis.set_xlabel("轮数")
    fig.suptitle("R2固定last20：迁移顺序与预训练来源的开发对照，独立test=0", fontsize=14)
    fig.savefig(REVIEW / "B_D_E主对照与C历史曲线.png", dpi=150)
    plt.close(fig)


def gallery(frozen):
    records = []
    folder = REVIEW / "原图GT预测"
    folder.mkdir()
    schema = read(ROOT / "configs/head_warmup_development_v1/admission.json")["taxonomy"]
    palette = np.full((256, 3), 150, np.uint8)
    for row in schema["classes"]:
        palette[row["id"]] = row["rgb"]
    for sid in list(FIXED_ROIS) + ["X01", "X14", "X22"]:
        item = next(x for x in frozen["items"] if x["id"] == sid)
        raw = np.asarray(Image.open(ROOT / item["files"]["image"]["path"]).convert("RGB")).copy()
        truth = np.asarray(Image.open(ROOT / item["files"]["mask"]["path"])).copy()
        if sid in FIXED_ROIS:
            ann = read(ROOT / item["files"]["annotation"]["path"])
            _, owner, ids = rasterize_owner(ann, (truth.shape[1], truth.shape[0]))
            roi = next(x for x in ann["risk_regions"] if x["id"] == FIXED_ROIS[sid])
            target = region_mask(roi, (truth.shape[1], truth.shape[0])) & np.isin(owner, [ids.index(k) for k in roi["region_ids"]])
            target &= np.isin(truth, roi["expected_class_ids"]) & ~np.isin(truth, [0, 255])
        else:
            target = truth == {"X01": 1, "X14": 3, "X22": 2}[sid]
        y, x = np.where(target)
        margin = max(24, round(max(x.max()-x.min(), y.max()-y.min())*.08))
        box = (max(0, int(x.min())-margin), max(0, int(y.min())-margin), min(raw.shape[1], int(x.max())+margin+1), min(raw.shape[0], int(y.max())+margin+1))
        parts = [("原工作图", Image.fromarray(raw))]
        arrays = [("批准人工GT", truth)]
        predictions = []
        for role in ("B", "D", "E", "C"):
            kind = "seen_dev_holdout" if sid in ("X01", "X14") else "train_development_diagnostic"
            directory = STAGES[role] / "diagnostics/epoch_20" / kind
            metric = next(v for v in read(directory / "metrics.json")["samples"] if v["id"] == sid)
            path = directory / (sid + ".png")
            assert sha(path) == metric["mask_png_sha256"]
            prediction = np.asarray(Image.open(path)).copy()
            assert prediction.shape == truth.shape
            arrays.append((role+"末轮"+("（历史ROI4）" if role == "C" else ""), prediction))
            predictions.append({"model": role, "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
        for title, mask in arrays:
            colored = palette[mask].copy()
            colored[truth == 255] = [150, 150, 150]
            parts.append((title, Image.fromarray((raw.astype(np.float32)*.28+colored.astype(np.float32)*.72).astype(np.uint8))))
        sheet = Image.new("RGB", (1920, 1030), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 8), sid+"：B/D/E主对照，C历史参考；全部为已保存预测，无新模型前向", font=font(21), fill="black")
        draw.text((10, 39), "上排完整画面，下排固定GT区域放大；灰色为人工ignore；只展示像素语义，不推断距离/通行。", font=font(17), fill="black")
        for col, (title, image) in enumerate(parts):
            left = col*320
            draw.text((left+8, 73), title, font=font(16), fill="black")
            for top, value, bounds in ((102, image, (310, 440)), (570, image.crop(box), (310, 300))):
                view = ImageOps.contain(value, bounds)
                sheet.paste(view, (left+(320-view.width)//2, top+(bounds[1]-view.height)//2))
        draw.text((10, 546), "固定GT放大（仅显示裁框，不改变任何指标分母）", font=font(17), fill="black")
        for i, row in enumerate(schema["classes"]):
            left, top = (i % 4)*480+10, 900+(i//4)*36
            draw.rectangle((left, top+5, left+22, top+24), fill=tuple(row["rgb"]))
            draw.text((left+30, top), str(row["id"])+" "+row["name"], font=font(15), fill="black")
        path = folder / (sid + ".png")
        sheet.save(path)
        records.append({"id": sid, "path": str(path.relative_to(REVIEW)), "sha256": sha(path), "GT_target": int(target.sum()),
                        "crop_display_only": list(box), "predictions": predictions, "new_forward_calls": 0})
    return records


def main():
    REVIEW.mkdir(exist_ok=False)
    runs, metrics = {}, {}
    for role, stage in STAGES.items():
        run = read(stage / "result.json")
        assert run["completed"] and run["engineering_pass"] and run["optimizer_steps"] == 520
        assert sha(ROOT / run["last_checkpoint"]["path"]) == run["last_checkpoint"]["sha256"]
        runs[role] = run
        metrics[role] = collect(stage)
    assert runs["D"]["initial_state_sha256"] == INITIAL_D_SHA
    initialization = read(OUT / "initialization_checks.json")
    engineering = {}
    for role in ("D", "E"):
        run, stage = runs[role], STAGES[role]
        assert run["best_seen_dev"] is None and run["changed_buffer_tensors"] == 0
        assert run["initial_state_sha256"] == initialization["stages"][role]["initial_state_sha256"]
        assert run["last_checkpoint"]["strict_state_exact"] and all(v["bit_exact"] for v in run["last_checkpoint"]["reload_outputs"].values())
        rows = [json.loads(line) for line in (stage / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 520 and all(row["B_input_GT_order_exact"] for row in rows)
        assert all(row["warmup_non_output_state_exact"] is True for row in rows[:52])
        assert all(row["training_phase"] == "output_head_only" for row in rows[:52])
        assert all(row["training_phase"] == "full_network" for row in rows[52:])
        boundary = read(stage / "warmup_boundary.json")
        transition = read(stage / "phase_transition_epoch3.json")
        assert boundary["non_output_state_exact"] and boundary["BN_buffers_exact"] and all(boundary["output_changed"].values())
        assert transition["head_AdamW_state_unchanged_on_unfreeze"] and transition["optimizer_object_preserved"]
        assert all(sha(Path(x["path"])) == x["sha256"] for x in run["sources"])
        engineering[role] = {"steps": 520, "head_only_steps": 52, "full_network_steps": 468,
            "warmup": boundary, "transition": transition, "CPU_process_memory": run["CPU_process_memory"],
            "actual_training_python_pid": run["actual_training_python_pid"], "elapsed_seconds": run["elapsed_seconds"],
            "GPU_peak_allocated_bytes": run["peak_gpu_allocated_bytes"], "GPU_peak_reserved_bytes": run["peak_gpu_reserved_bytes"],
            "checkpoint": run["last_checkpoint"], "changed_parameter_tensors": run["changed_parameter_tensors"], "changed_buffers": 0,
            "gradient_l2_minmax": [min(r["gradient_l2"] for r in rows), max(r["gradient_l2"] for r in rows)]}
    protected = read(OUT / "protected_before.json")
    changed = [path for path, digest in protected.items() if sha(ROOT / path) != digest]
    assert not changed, changed
    class_rows, group_rows, roi_rows = [], [], []
    for role in ("B", "D", "E", "C"):
        for name, group in metrics[role]["groups"].items():
            baseline = metrics["B"]["groups"][name]
            assert [x["gt_support"] for x in group["classes"]] == [x["gt_support"] for x in baseline["classes"]]
            group_rows.append({"model": role, "group": name, "GT_pixels": group["valid_pixels"], "raw_miou": group["miou"],
                "raw_included_ids": json.dumps(group["miou_included_ids"]), "fixed_GT_ids": json.dumps(group["fixed_GT_supported_ids"]),
                "fixed_GT_miou": group["fixed_GT_supported_miou"], "ground_P": group["ground0"]["precision"], "ground_R": group["ground0"]["recall"],
                "road_as_ground": group["classes"][1]["as_ground_rate"], "stairs_as_ground": group["classes"][3]["as_ground_rate"], "static5_FP": group["classes"][5]["fp"]})
            class_rows.extend({"model": role, "group": name, **row} for row in group["classes"])
            write_csv(f"CM_{role}_{name}.csv", [{"GT\\Pred": i, **{str(j): v for j, v in enumerate(row)}}
                for i, row in enumerate(group["confusion_matrix_gt_rows_pred_columns"])])
        for sid, roi in metrics[role]["fixed_ROIs"].items():
            assert roi["target_pixels"] == metrics["B"]["fixed_ROIs"][sid]["target_pixels"]
            roi_rows.append({"model": role, "id": sid, "roi": roi["id"], "GT_target": roi["target_pixels"],
                "exact_correct": roi["exact_class_correct_pixels"], "recall": roi["exact_class_recall"], "as_ground_pixels": roi["as_ground_pixels"], "as_ground": roi["as_ground"]})
    write_csv("全部十类_B_D_E_C.csv", class_rows)
    write_csv("分组_B_D_E_C.csv", group_rows)
    write_csv("固定五ROI_B_D_E_C.csv", roi_rows)
    charts(metrics, runs)
    visual_records = gallery(read(OUT / "frozen_inputs/manifest.json"))
    artifacts = []
    for role in ("B", "D", "E", "C"):
        path = ROOT / runs[role]["last_checkpoint"]["path"]
        artifacts.append({"role": role, "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)})
    write_csv("权重实际大小与SHA.csv", artifacts)
    summary = {"completed_R1": True, "completed_R2": {"D": 520, "E": 520}, "primary_models": ["B", "D", "E"], "historical_reference": "C",
        "metrics": metrics, "engineering": engineering, "weights": artifacts, "protected_file_count": len(protected), "protected_files_unchanged": True,
        "new_training_runs_finished_no_more": True, "new_model_export": False, "default_changed": False, "board_accessed": False,
        "independent_test_images": 0, "quality_deployment_accepted": False, "report_forward_calls": 0, "visuals": visual_records}
    save(REVIEW / "summary.json", summary)
    group_table = table(["组/模型", "有效GT", "原mIoU/参与ID", "同GT辅助均值/ID", "ground P/R", "道路→0", "台阶→0", "static5 FP"], [
        [r["group"]+"/"+r["model"], r["GT_pixels"], pct(r["raw_miou"])+" / "+r["raw_included_ids"],
         pct(r["fixed_GT_miou"])+" / "+r["fixed_GT_ids"], pct(r["ground_P"])+" / "+pct(r["ground_R"]), pct(r["road_as_ground"]), pct(r["stairs_as_ground"]), r["static5_FP"]]
        for r in group_rows])
    roi_table = table(["ROI/模型", "共同GT", "exact分子", "召回", "ground分子", "as-ground"], [[r["id"]+"/"+r["model"], r["GT_target"], r["exact_correct"], pct(r["recall"]), r["as_ground_pixels"], pct(r["as_ground"])] for r in roi_rows])
    detail_tables = []
    for name in GROUPS:
        detail_tables.append("### "+name+"：全部十类（C单列为历史ROI4参考）\n\n"+table(
            ["类/模型", "GT", "TP/FP/FN", "precision/recall", "IoU", "→ground像素/比例"],
            [[str(r["id"])+" "+r["name"]+"/"+r["model"], r["gt_support"], f"{r['tp']}/{r['fp']}/{r['fn']}",
              pct(r["precision"])+"/"+pct(r["recall"]), pct(r["iou"]), str(r["as_ground_pixels"])+"/"+pct(r["as_ground_rate"])]
             for r in class_rows if r["group"] == name]))
    resources = "\n".join(f"- {role}：阶段{engineering[role]['elapsed_seconds']:.3f}s，GPU allocated/reserved={engineering[role]['GPU_peak_allocated_bytes']}/{engineering[role]['GPU_peak_reserved_bytes']} bytes；真实训练Python PID={engineering[role]['actual_training_python_pid']}，进程内CPU peak RSS={engineering[role]['CPU_process_memory'].get('peak_rss_bytes', 'null')} bytes。" for role in ("D", "E"))
    report = """# R1/R2：预训练来源与输出层热身实际结果

R1原19/150类八图观察、R2的D/E各20轮520步均已完成。B旧结果直接复用，C只作历史ROI加权参考。所有结果为开发用途，训练26/已看开发2/独立test0，不称模型已可部署或首代五类命名已经验收。

## 本轮实际改变

D：Cityscapes19初始化，前2轮52步只训练主/aux最后1×1分类weight+bias四项，后18轮468步全网。E：只将预训练来源换为ADE150，其余同D。两者都无增强、无ROI权重、无类权，FP32/batch1/AdamW lr1e-4 wd.01常数、BN统计冻结；输入、GT、顺序与B每步摘要核对。D初态与B相同；E的360项非输出state逐值来自实际ADE；D/E四项新十类输出初值相同，不按来源前10通道截取，不作模糊名称匹配。

优化器从开始包含全部184个参数tensor。前52步每步核非四项state及BN逐值不变，非输出梯度为None；第3轮解冻时同一优化器/分类层AdamW状态保留，四项step均52。没有丢弃热身状态重建优化器。20轮硬上限，主产物固定last20，未按seen2挑轮次、改seed或追加训练。

## 分组主对照与C历史参考

""" + group_table + "\n\n## 五个固定训练ROI\n\n" + roi_table + "\n\n" + "\n\n".join(detail_tables)
    report += "\n\n## 工程、资源和未测\n\n"+resources
    report += f"\n\nD/E主权重均strict重载全部state及两图logits逐值一致，BN buffer变化0，前52步冻结检查通过。{len(protected)}份旧A/B/C/r2、批准/来源和默认模型保护文件摘要未变。环境/实际执行源/合同/数据/批准快照、steps/epochs、warmup_boundary、phase_transition、输入标签绑定和完整失败日志均保留。源码快照清单在执行前发现残留旧依赖并于0更新时修正，旧准备版本保留，不回填成新执行版本。"
    report += "\n\n参数量、权重文件bytes、GPU分配/保留峰及真实Python进程CPU峰分别报告；CPU峰从进程内部GetCurrentProcess取得，D/E各独立进程，未误采venv启动器。资源时间含构建、训练、诊断、保存重载，不是FPS/P95或盒端成绩。"
    report += "\n\n## R1原类观察与命名边界\n\n[R1八图原类预览](../../pretrain_source_R1_v1/index.html)。保留Cityscapes19/ADE150原names、原始低分辨率连续logits、类别图、叠加和中文色块图例；旧10类GT仅旁观参照，没有计算跨19/150/10类总mIoU。两次完整多通道cv2.INTER_LINEAR恢复保持相同，memmap只替换输出存储并有连续数值bit-exact合成检查；不使用此前不等价的逐类别恢复。box不证明纸箱材质，floor/path/grass不证明空间可通行。"
    report += "\n\nR1成功和失败同时保留：C05原ADE输出floor/chair/railing更贴近可见室内内容，原Cityscapes把大块区域预测为car/truck；X14原ADE又把大片可见铺装预测为water，并出现fountain。其原类直方图分别有water633787、fountain177360像素，但这些是模型输出数量，不是经过同类GT评分的错误分子。这里仅作定性观察，不据此宣布ADE全面胜出或椅子/纸箱命名已验收。"
    report += "\n\n当前static5仍合并椅子、纸箱、栏杆等，植被8也不等于单独树木。R1原类命中不等于R2十类已提供五类名称。仍需按版本化新类别草案复核需要拆分的区域、补多场地/道路路沿/完整人/纸箱等数据，并保留真正独立测试。个人项目研发评测用途、Ultralytics实现/权重许可路线、ADE图片非商业研究教育条款、标注软件BSD条件分别记录；最终商业用途未定，不把本次实验写成许可或整机交付已解决。"
    report += "\n\n本轮结束后停止新实验，不增加s、ROI系数、seed、轮数、格式导出或大规模训练；默认部署未变，没有目标板、摄像头/麦克风、用户服务或语音大模型操作。"
    (REVIEW / "R1_R2实际结果.md").write_text(report, encoding="utf-8")
    group_html = "".join("<tr>"+"".join("<td>"+html.escape(str(v))+"</td>" for v in
        (r["group"]+"/"+r["model"], r["GT_pixels"], pct(r["raw_miou"]), pct(r["fixed_GT_miou"]), pct(r["ground_P"]), pct(r["ground_R"]), pct(r["road_as_ground"]), pct(r["stairs_as_ground"]), r["static5_FP"]))+"</tr>" for r in group_rows)
    gallery_html = "".join(f"<h3>{v['id']}</h3><img loading='lazy' src='{v['path']}'>" for v in visual_records)
    page = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>R1/R2开发对照</title><style>body{{font:16px/1.7 system-ui;color:#172033;background:#f8fafc;max-width:1600px;margin:28px auto;padding:0 20px}}img{{max-width:100%;border:1px solid #cbd5e1}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:7px;border:1px solid #cbd5e1}}.scroll{{overflow:auto}}.note{{padding:18px;background:#fff1f2;border-left:6px solid #dc2626}}a{{color:#0369a1}}</style>
<h1>R1/R2实际结果：先适应新输出，再比较预训练来源</h1><p class='note'>D/E各一次20轮520步完成；B直接复用，C历史参考。开发26/seen2/独立test0，不能据此称陌生场景可靠或默认部署通过。坏结果与全部分母保留。</p>
<p><a href='R1_R2实际结果.md'>完整中文报告</a> · <a href='summary.json'>完整指标/工程摘要</a> · <a href='全部十类_B_D_E_C.csv'>全部十类CSV</a> · <a href='固定五ROI_B_D_E_C.csv'>固定ROI CSV</a> · <a href='权重实际大小与SHA.csv'>权重字节与SHA</a> · <a href='../../pretrain_source_R1_v1/index.html'>R1原19/150类八图中文预览</a></p>
<img src='B_D_E主对照与C历史曲线.png'><h2>完整分组对照</h2><div class='scroll'><table><tr><th>组/模型</th><th>有效GT</th><th>原mIoU</th><th>同GT辅助均值</th><th>ground P</th><th>ground R</th><th>道路→0</th><th>台阶→0</th><th>static5 FP</th></tr>{group_html}</table></div>
<h2>原图、批准GT与固定末轮预测</h2><p>左起原图/GT/B/D/E/C；C只作历史ROI4参考。上排全画面，下排GT固定裁框仅用于放大；像素错误不是实例漏检或碰撞判定。</p>{gallery_html}<p>本轮已停止；无新默认部署、板端或格式导出。全部分母、GT缺失类FP、原mIoU参与类和同GT类集合见完整报告。</p></html>"""
    (REVIEW / "index.html").write_text(page, encoding="utf-8")
    shutil.copyfile(Path(__file__), REVIEW / ("reporter_"+sha(Path(__file__))[:16]+".py"))
    save(REVIEW / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size} for p in REVIEW.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps({"R1_R2_completed": True, "D_steps": 520, "E_steps": 520,
        "seen": {role: {"miou": metrics[role]["groups"]["seen_dev_holdout"]["miou"],
            "fixed_GT_miou": metrics[role]["groups"]["seen_dev_holdout"]["fixed_GT_supported_miou"],
            "road_as_ground": metrics[role]["groups"]["seen_dev_holdout"]["classes"][1]["as_ground_rate"]} for role in ("B", "D", "E", "C")},
        "protected_files_unchanged": True, "new_report_model_forward_calls": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()

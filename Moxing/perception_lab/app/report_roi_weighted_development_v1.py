"""只读C已保存结果，完整报告B/C固定末轮及预注册区域，不再训练或推理。"""
import csv
import html
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from annotation_pilot_v1 import font
from semantic10_metrics_v1 import rasterize_owner, region_mask
from training_gate_v1 import read, save, sha
from roi_weighted_contract_v1 import OUT, FIXED_ROIS, INITIAL_SHA

REVIEW = OUT / "review"
GROUPS = ("campus_train", "public_train", "seen_dev_holdout")


def pct(value):
    return "null" if value is None else f"{value:.2%}"


def table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def csv_file(name, rows):
    with (REVIEW / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(payload, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    positions = np.arange(5)
    labels = list(FIXED_ROIS)
    for offset, role, color in ((-.18, "B", "#64748b"), (.18, "C", "#0f766e")):
        axes[0, 0].bar(positions + offset, [payload[role]["fixed_ROIs"][sid]["exact_class_recall"]*100 for sid in labels],
                       width=.36, label=role + " last20", color=color)
        axes[0, 1].bar(positions + offset, [payload[role]["fixed_ROIs"][sid]["as_ground"]*100 for sid in labels],
                       width=.36, label=role + " last20", color=color)
    for axis in axes[0]:
        axis.set_xticks(positions, labels)
        axis.set_ylim(0, 100)
        axis.set_ylabel("Percent of fixed target pixels")
        axis.legend()
        axis.grid(axis="y", alpha=.2)
    axes[0, 0].set_title("Fixed ROI exact recall (higher is better)")
    axes[0, 1].set_title("Fixed ROI predicted as ground0 (lower is better)")
    prior = read(ROOT / "results/development_pilot_v1/stage_B/result.json")
    for role, run, color in (("B", prior, "#64748b"), ("C", result, "#0f766e")):
        axes[1, 0].plot([e["epoch"] for e in run["epochs"]], [e["seen_dev_miou"]*100 for e in run["epochs"]],
                        label=role, color=color)
    axes[1, 0].set_title("Seen2 union-positive mIoU (observation, no C selection)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Percent; class sets may differ")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=.2)
    positions = np.arange(3)
    for offset, role, color in ((-.18, "B", "#64748b"), (.18, "C", "#0f766e")):
        axes[1, 1].bar(positions + offset, [payload[role]["groups"][g]["fixed_GT_supported_miou_auxiliary"]*100 for g in GROUPS],
                       width=.36, color=color, label=role)
    axes[1, 1].set_xticks(positions, ["campus train", "public train", "seen2"])
    axes[1, 1].set_ylabel("mIoU percent")
    axes[1, 1].set_title("Auxiliary mean over same GT-supported classes")
    axes[1, 1].legend()
    axes[1, 1].grid(axis="y", alpha=.2)
    figure.suptitle("B vs C: saved last20 predictions; development only, no deployment acceptance", fontsize=13)
    figure.savefig(REVIEW / "B_C_summary.png", dpi=150)
    plt.close(figure)


def saved_prediction(sid, role, truth):
    directory = ROOT / "results/development_pilot_v1/stage_B" if role == "B" else OUT / "stage_C"
    kind = "seen_dev_holdout" if sid in ("X01", "X14") else "train_development_diagnostic"
    folder = directory / "diagnostics/epoch_20" / kind
    metrics = read(folder / "metrics.json")
    record = next(x for x in metrics["samples"] if x["id"] == sid)
    path = folder / (sid + ".png")
    if sha(path) != record["mask_png_sha256"]:
        raise RuntimeError("已保存预测SHA不符:" + role + sid)
    with Image.open(path) as image:
        prediction = np.asarray(image).copy()
    if prediction.shape != truth.shape or prediction.dtype != np.uint8:
        raise RuntimeError("已保存预测shape/dtype不符")
    return prediction, record, path


def visuals(payload, frozen):
    directory = REVIEW / "fixed_visuals"
    directory.mkdir()
    records = []
    for sid in list(FIXED_ROIS) + ["X01", "X14", "X22"]:
        item = next(x for x in frozen["items"] if x["id"] == sid)
        with Image.open(ROOT / item["files"]["image"]["path"]) as source:
            image = source.convert("RGB")
        with Image.open(ROOT / item["files"]["mask"]["path"]) as source:
            truth = np.asarray(source).copy()
        ann = read(ROOT / item["files"]["annotation"]["path"])
        if sid in FIXED_ROIS:
            roi = next(x for x in ann["risk_regions"] if x["id"] == FIXED_ROIS[sid])
            raster, owner, ids = rasterize_owner(ann, image.size)
            assert np.array_equal(raster, truth)
            target = region_mask(roi, image.size) & np.isin(owner, [ids.index(k) for k in roi["region_ids"]])
            target &= np.isin(truth, roi["expected_class_ids"]) & (truth != 0) & (truth != 255)
            assert int(target.sum()) == payload["C"]["fixed_ROIs"][sid]["target_pixels"]
            y, x = np.where(target)
            margin = max(24, round(max(x.max()-x.min(), y.max()-y.min())*.08))
            box = (max(0, int(x.min())-margin), max(0, int(y.min())-margin),
                   min(image.width, int(x.max())+margin+1), min(image.height, int(y.max())+margin+1))
            scope = FIXED_ROIS[sid]
        else:
            class_id = {"X01": 1, "X14": 3, "X22": 2}[sid]
            target = truth == class_id
            box = (0, 0, image.width, image.height)
            scope = f"全图GT class{class_id}；含全部有效目标"
        raw = np.asarray(image).astype(np.float32)
        marked_gt = raw.copy()
        marked_gt[target] = raw[target]*.25 + np.array([255, 210, 20])*.75
        panels = [("原工作图／上下文", image), (f"GT目标：{int(target.sum()):,}像素", Image.fromarray(marked_gt.astype(np.uint8)).crop(box))]
        row = {"id": sid, "scope": scope, "target_pixels": int(target.sum()), "visual_crop_xyxy": list(box),
               "crop_for_display_only": True, "models": {}}
        for role in ("B", "C"):
            pred, metric, path = saved_prediction(sid, role, truth)
            exact = target & (pred == truth)
            ground = target & (pred == 0)
            other = target & ~exact & ~ground
            if sid in FIXED_ROIS:
                stored = payload[role]["fixed_ROIs"][sid]
                assert int(exact.sum()) == stored["exact_class_correct_pixels"]
                assert int(ground.sum()) == stored["as_ground_pixels"]
            overlay = raw.copy()
            for pixels, color in ((exact, [20, 220, 110]), (ground, [255, 40, 30]), (other, [205, 40, 225])):
                overlay[pixels] = raw[pixels]*.3 + np.array(color)*.7
            label = f"{role} exact {int(exact.sum())}/{int(target.sum())}；→0 {int(ground.sum())}/{int(target.sum())}"
            panels.append((label, Image.fromarray(overlay.astype(np.uint8)).crop(box)))
            row["models"][role] = {"exact_pixels": int(exact.sum()), "as_ground_pixels": int(ground.sum()),
                                    "prediction_path": str(path.relative_to(ROOT)), "prediction_sha256": sha(path)}
        sheet = Image.new("RGB", (1440, 920), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((14, 8), f"{sid} / {scope}：固定末轮B与C，未挑成功图", font=font(20), fill="black")
        draw.text((14, 40), "黄=GT目标；绿=exact；红=误作ground0；紫=其他错类。仅显示裁框，所有统计使用原目标像素。", font=font(17), fill="black")
        for index, (label, part) in enumerate(panels):
            left, top = (index % 2)*720, 78+(index//2)*420
            draw.text((left+10, top), label, font=font(16), fill="black")
            view = ImageOps.contain(part, (700, 380))
            sheet.paste(view, (left+(720-view.width)//2, top+30+(380-view.height)//2))
        path = directory / (sid + "_B_C_last20.png")
        sheet.save(path)
        row.update(path=str(path.relative_to(ROOT)), sha256=sha(path), model_forward_calls=0)
        records.append(row)
    return records


def main():
    result = read(OUT / "stage_C/result.json")
    payload = read(OUT / "B_vs_C_last20.json")
    frozen = read(OUT / "frozen_inputs/manifest.json")
    assert result["completed"] and result["engineering_pass"] and result["optimizer_steps"] == 520
    assert result["initial_state_sha256"] == INITIAL_SHA and result["best_seen_dev"] is None
    assert sha(ROOT / result["last_checkpoint"]["path"]) == result["last_checkpoint"]["sha256"]
    assert result["changed_buffer_tensors"] == 0 and result["last_checkpoint"]["strict_state_exact"]
    assert all(x["bit_exact"] for x in result["last_checkpoint"]["reload_outputs"].values())
    REVIEW.mkdir(exist_ok=False)
    protected = read(OUT / "execution_protected_before.json")
    changed = [path for path, digest in protected.items() if sha(ROOT / path) != digest]
    assert not changed, changed
    source_changes = [x["path"] for x in result["sources"] if sha(Path(x["path"])) != x["sha256"]]
    assert not source_changes
    steps = [json.loads(line) for line in (OUT / "stage_C/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps) == 520 and [x["step"] for x in steps] == list(range(1, 521))
    assert all(np.isfinite(x["loss"]) and x["loss"] > 0 and np.isfinite(x["gradient_l2"]) and x["gradient_l2"] > 0 for x in steps)
    original_b_steps = [json.loads(line) for line in (ROOT / "results/development_pilot_v1/stage_B/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(x["epoch"], x["id"], x["input_tensor_sha256"], x["training_mask_sha256"]) for x in steps] == [
        (x["epoch"], x["id"], x["input_tensor_sha256"], x["training_mask_sha256"]) for x in original_b_steps]
    roi_rows, group_rows, class_rows = [], [], []
    for role in ("B", "C"):
        for sid, row in payload[role]["fixed_ROIs"].items():
            roi_rows.append({"model": role, "sample": sid, "ROI": row["id"], "GT_target": row["target_pixels"],
                "exact_correct": row["exact_class_correct_pixels"], "exact_recall": row["exact_class_recall"],
                "as_ground_pixels": row["as_ground_pixels"], "as_ground_rate": row["as_ground"]})
        for name, group in payload[role]["groups"].items():
            group_rows.append({"model": role, "group": name, "valid_pixels": group["valid_pixels"], "raw_union_positive_miou": group["miou"],
                "union_positive_ids": json.dumps(group["miou_included_ids"]), "fixed_GT_supported_ids": json.dumps(group["fixed_GT_supported_ids"]),
                "fixed_GT_supported_miou": group["fixed_GT_supported_miou_auxiliary"], "ground_precision": group["ground0"]["precision"],
                "ground_recall": group["ground0"]["recall"], "class5_FP": group["classes"][5]["fp"]})
            for row in group["classes"]:
                class_rows.append({"model": role, "group": name, **row})
            cm = group["confusion_matrix_gt_rows_pred_columns"]
            csv_file(f"CM_{role}_{name}.csv", [{"GT\\Pred": i, **{str(j): int(value) for j, value in enumerate(row)}} for i, row in enumerate(cm)])
    csv_file("fixed_ROIs.csv", roi_rows)
    csv_file("groups.csv", group_rows)
    csv_file("all_classes.csv", class_rows)
    csv_file("C_epochs.csv", [{k: row[k] for k in ("epoch", "optimizer_steps", "train_loss_mean_per_image", "weighted_ce_image_mean", "seen_dev_miou")}
                              for row in result["epochs"]])
    plot_summary(payload, result)
    visual_records = visuals(payload, frozen)
    resource = read(OUT / "C_process_resource_monitor.json")
    memory_scope = read(OUT / "C_process_memory_scope_audit.json")
    summary = {"engineering_pass": True, "quality_accepted_for_walking": False, "deployment_accepted": False,
        "independent_generalization_validated": False, "C_steps": 520, "C_epochs": 20, "primary_weight": result["last_checkpoint"],
        "C_initial_state_equal_B": True, "exact_same_B_order_RGB_GT_all_520_steps": True,
        "B_C_comparison": payload, "C_elapsed_seconds": result["elapsed_seconds"],
        "C_peak_gpu_allocated_bytes": result["peak_gpu_allocated_bytes"], "C_peak_gpu_reserved_bytes": result["peak_gpu_reserved_bytes"],
        "C_launcher_memory_raw": resource, "C_memory_scope_audit": memory_scope,
        "C_training_process_peak_RSS_bytes": None,
        "gradient_l2_minmax": [min(x["gradient_l2"] for x in steps), max(x["gradient_l2"] for x in steps)],
        "protected_files_unchanged": True, "protected_file_count": len(protected), "execution_sources_unchanged": True,
        "changed_parameter_tensors": result["changed_parameter_tensors"], "changed_buffer_tensors": 0,
        "fixed_visuals": visual_records, "report_model_forward_calls": 0, "report_optimizer_steps": 0,
        "C_export_executed": False, "default_changed": False, "board_executed": False}
    save(REVIEW / "summary.json", summary)
    roi_table = table(["ROI", "GT目标", "B exact/GT", "C exact/GT", "B recall→C", "B ground/GT", "C ground/GT", "B as-ground→C"], [
        [sid+"/"+FIXED_ROIS[sid], b["target_pixels"], f"{b['exact_class_correct_pixels']}/{b['target_pixels']}",
         f"{c['exact_class_correct_pixels']}/{c['target_pixels']}", pct(b["exact_class_recall"])+" → "+pct(c["exact_class_recall"]),
         f"{b['as_ground_pixels']}/{b['target_pixels']}", f"{c['as_ground_pixels']}/{c['target_pixels']}", pct(b["as_ground"])+" → "+pct(c["as_ground"])]
        for sid in FIXED_ROIS for b, c in [(payload["B"]["fixed_ROIs"][sid], payload["C"]["fixed_ROIs"][sid])]])
    group_table = table(["组", "B→C raw mIoU", "B→C同GT支持类辅助均值", "B→C ground P", "B→C ground R", "B→C static5 FP"], [
        [name, pct(b["miou"])+" → "+pct(c["miou"]), pct(b["fixed_GT_supported_miou_auxiliary"])+" → "+pct(c["fixed_GT_supported_miou_auxiliary"]),
         pct(b["ground0"]["precision"])+" → "+pct(c["ground0"]["precision"]), pct(b["ground0"]["recall"])+" → "+pct(c["ground0"]["recall"]),
         str(b["classes"][5]["fp"])+" → "+str(c["classes"][5]["fp"])]
        for name in GROUPS for b, c in [(payload["B"]["groups"][name], payload["C"]["groups"][name])]])
    classes_text = []
    for name in GROUPS:
        b, c = payload["B"]["groups"][name], payload["C"]["groups"][name]
        classes_text.append(f"### {name}\n\n历史B union>0类={b['miou_included_ids']}；C union>0类={c['miou_included_ids']}；固定GT支持类={b['fixed_GT_supported_ids']}。辅助均值不替代历史mIoU，GT缺失类仍在下表保留FP。\n\n")
        classes_text.append(table(["类ID/名称", "GT", "B TP/FP/FN", "C TP/FP/FN", "B→C recall", "B→C IoU", "B→C as-ground像素/率"], [
            [str(x["id"])+"/"+x["name"], x["gt_support"], f"{x['tp']}/{x['fp']}/{x['fn']}", f"{y['tp']}/{y['fp']}/{y['fn']}",
             pct(x["recall"])+" → "+pct(y["recall"]), pct(x["iou"])+" → "+pct(y["iou"]),
             f"{x['as_ground_pixels']}/{pct(x['as_ground_rate'])} → {y['as_ground_pixels']}/{pct(y['as_ground_rate'])}"]
            for x, y in zip(b["classes"], c["classes"])]))
    mean = payload["C"]["five_ROI_equal_mean"]
    prior_mean = payload["B"]["five_ROI_equal_mean"]
    classes_report = "\n\n".join(classes_text)
    report = f"""# C一次ROI加权开发试验实际结果

固定20轮/520更新已完成，工程训练/保存通路通过；不代表感知可部署、独立泛化或行走质量通过。本次结束后停止训练，不追加轮数/权重/seed试验，不导出C、不改默认、不连接板端。

## 预注册与实际执行一致性

主控基于B明确失败及Astra真实快审作助手技术放行，授权事件见authorization_C_20261102.json；ROI权重4是预注册技术选择，非用户指定危险等级。合同正文与快审摘要绑定，C独立从原官方19类重建十类，实际初态SHA={INITIAL_SHA}。没有续A/B/8步。

与B同26/2/0、seed20261101、长边960/stride32、FP32 batch1、AdamW1e-4/wd.01常数、BN统计和批次数冻结而仿射可训练、无AMP/EMA/增强/类别权重/重采样；全部520步的epoch/样本顺序/RGB输入SHA/GT输入SHA与B逐步一致。唯一训练变化为批准train ROI最终owner且GT非0/255目标并集的主/aux CE权重4，其他有效1、ignore0；aux0.4和Dice未改。原图/映射目标4999994/1167330，映射有效12529695，每轮固定26张一次。

C没有best_seen选模，best_seen_dev=null，以last_epoch20为主。评估全部未加权，GT和ROI分母与B相同。加权C loss不与B loss计算百分比改善。

## 五个预注册ROI逐项结果

{roi_table}

五ROI等权平均exact recall：{pct(prior_mean['exact_class_recall'])} → {pct(mean['exact_class_recall'])}；as-ground：{pct(prior_mean['as_ground'])} → {pct(mean['as_ground'])}。这只是这五处已见训练ROI的平均，不能替代逐项结果或泛化评估。

## 分组全图结果与退化

{group_table}

raw mIoU按各自产生union>0的类平均；同GT支持类辅助均值使用两组相同GT类集合。两者分开报告，不能用集合变化隐藏类2等FP。道路1、台阶3、路沿4、自然地面2、人6及static5 FP的全部分子/分母见以下所有十类表和独立CM CSV。

{classes_report}

## 资源、保存与保护

训练阶段实际耗时{result['elapsed_seconds']:.3f}s（含构建、训练、诊断、保存与重载），不是FPS/P95；GPU Torch allocated峰{result['peak_gpu_allocated_bytes']/2**20:.2f}MiB、reserved峰{result['peak_gpu_reserved_bytes']/2**20:.2f}MiB。外层Windows监测{resource['memory_samples']}次，约{resource['windows_reported_peak_process_rss_bytes']/2**20:.2f}MiB的RSS属于虚拟环境启动器，不是Torch训练进程；纯stdlib PID检查已证实Popen PID与实际Python PID不同，原监测和C_process_memory_scope_audit.json均保留。C训练进程CPU峰RSS本次未有效采到，记null，不为补数重训，也不与B比较CPU内存收益。GPU峰值来自训练进程内Torch，仍有效；不是整机总内存/盒端资源。

520步loss和梯度均有限正，梯度L2 {summary['gradient_l2_minmax'][0]:.9g}～{summary['gradient_l2_minmax'][1]:.9g}；参数变化{result['changed_parameter_tensors']}个tensor，buffer变化0。last20 strict重载state逐值一致、两seen输入实际logits bit-exact。权重：{result['last_checkpoint']['path']}，SHA={result['last_checkpoint']['sha256']}，角色development_pilot_only。

执行前后的{len(protected)}份B/A/8步/标签/来源/默认部署保护文件SHA一致，实际执行源码亦未变。数据/批准/权图/原权重、合同/授权/环境、源码与上游loss/tasks/head/trainer快照齐全，旧锁与此前缺路径失败均保留。实际日志见stage_C/steps.jsonl、epochs.jsonl、result.json、parameter_changes.json及C_execution_stdout/stderr、C_process_resource_monitor.json。

## 固定可视化与复现材料

概览图：B_C_summary.png；fixed_visuals内包含全部五ROI，以及X01道路、X14台阶、X22自然地面三张固定对照，均由已保存PNG与批准GT生成，没有新模型前向、没有挑成功图。黄=GT目标，绿=exact，红=ground0错类，紫=其他错类；裁框仅用于显示，指标始终按原始目标像素统计。它们不是碰撞实例、距离或可通行结论。

完整对照：../B_vs_C_last20.json；机器可读摘要summary.json；fixed_ROIs.csv、groups.csv、all_classes.csv、六份CM CSV、C_epochs.csv；浏览review.html。报告生成仅读取结果，新增模型前向/优化器步数均0。

实际训练命令：`.venv/Scripts/python.exe -u app/roi_weighted_development_v1.py execute`，外层run_roi_weighted_C_monitored_v1.py只采进程内存并保存stdout/stderr。已有独占锁，不要重复执行。报告复现脚本app/report_roi_weighted_development_v1.py也拒绝覆盖已完成review。

当前数据仍为校园同日18＋公开8训练、已反复查看的2张开发holdout、0独立test。static5合并不证明椅子/纸箱命名；没有完整人/动态人、真实空间净宽/深度、S弯/路外连通、盒端并行、续航或最终眼镜集成验证。C是否进行工程导出由主控根据本次实际结果另行决定。
"""
    (REVIEW / "C实际结果与B末轮对照.md").write_text(report, encoding="utf-8")
    html_rows = "".join(f"<tr><td>{html.escape(row['sample'])}/{html.escape(row['ROI'])}</td><td>{row['model']}</td><td>{row['exact_correct']}/{row['GT_target']}</td><td>{pct(row['exact_recall'])}</td><td>{row['as_ground_pixels']}/{row['GT_target']}</td><td>{pct(row['as_ground_rate'])}</td></tr>" for row in roi_rows)
    gallery = "".join(f"<figure><img src='fixed_visuals/{Path(r['path']).name}'><figcaption>{html.escape(r['id']+' / '+r['scope'])}</figcaption></figure>" for r in visual_records)
    document = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>C实际结果与B末轮对照</title>
<style>body{{font:16px/1.6 system-ui;margin:28px auto;max-width:1500px;padding:0 20px;background:#f8fafc;color:#0f172a}}img{{max-width:100%;border:1px solid #cbd5e1}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #cbd5e1;padding:7px}}figure{{margin:32px 0}}.note{{padding:16px;background:#fff1f2}}a{{color:#0369a1}}</style>
<h1>C固定20轮520步：与B固定末轮完整对照</h1><p class='note'>工程通路通过，不代表可部署。相同26/2/0，C未按seen2选模；GT分母相同。所有收益与退化见完整报告，raw mIoU与同GT支持类辅助均值分开。</p>
<p><a href='C实际结果与B末轮对照.md'>完整报告</a> · <a href='summary.json'>摘要JSON</a> · <a href='../B_vs_C_last20.json'>全部CM与B/C对照</a> · <a href='all_classes.csv'>全部十类CSV</a> · <a href='fixed_ROIs.csv'>ROI CSV</a></p>
<img src='B_C_summary.png'><h2>全部五个固定ROI</h2><table><tr><th>ROI</th><th>模型</th><th>exact/GT</th><th>recall</th><th>ground/GT</th><th>as-ground</th></tr>{html_rows}</table>
<h2>全部固定可视化</h2><p>黄GT目标；绿exact；红误作ground0；紫其他错类。显示裁框不会改变原目标统计。</p>{gallery}</html>"""
    (REVIEW / "review.html").write_text(document, encoding="utf-8")
    source_snapshot = REVIEW / ("reporter_" + sha(Path(__file__))[:16] + ".py")
    shutil.copyfile(Path(__file__), source_snapshot)
    save(REVIEW / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
        for p in REVIEW.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps({"completed": True, "C_steps": 520, "primary_weight": result["last_checkpoint"],
        "fixed_ROIs": payload["C"]["fixed_ROIs"], "groups": {g: {"miou": payload["C"]["groups"][g]["miou"],
        "ground0": payload["C"]["groups"][g]["ground0"]} for g in GROUPS},
        "protected_files_unchanged": True, "quality_accepted": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()

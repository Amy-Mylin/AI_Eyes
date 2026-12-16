"""B/C最终中文总览：只读已保存预测/指标，零质量前向、零训练更新。"""
import csv
import html
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/B_C_final_review_v1"
CROOT = ROOT / "results/roi_weighted_development_v1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from annotation_pilot_v1 import font
from semantic10_metrics_v1 import rasterize_owner, region_mask
from training_gate_v1 import read, save, sha
from roi_weighted_contract_v1 import FIXED_ROIS


def pct(value):
    return "无GT分母" if value is None else f"{value:.2%}"


def figures(payload, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for axis, role in zip(axes[0], ("B", "C")):
        rows = runs[role]["epochs"]
        ce_key = "train_ce_per_valid_pixel" if role == "B" else "weighted_ce_image_mean"
        axis.plot([x["epoch"] for x in rows], [x["train_loss_mean_per_image"] for x in rows], label="总训练loss")
        axis.plot([x["epoch"] for x in rows], [x[ce_key] for x in rows], label="未加权CE" if role == "B" else "ROI加权CE")
        axis.set_title(role + ("：原CE训练口径" if role == "B" else "：ROI权重4的训练口径"))
        axis.set_xlabel("轮数")
        axis.set_ylabel("逐图平均loss；两模型不作幅度收益比较")
        axis.legend()
        axis.grid(alpha=.2)
    ids = payload["B"]["groups"]["seen_dev_holdout"]["fixed_GT_supported_ids"]
    for role, color in (("B", "#64748b"), ("C", "#0f766e")):
        stage = ROOT / "results/development_pilot_v1/stage_B" if role == "B" else CROOT / "stage_C"
        raw, fixed = [], []
        for epoch in range(1, 21):
            group = read(stage / f"diagnostics/epoch_{epoch:02d}/seen_dev_holdout/metrics.json")["aggregate"]
            raw.append(group["miou"]*100)
            fixed.append(sum(group["classes"][i]["iou"] for i in ids)/len(ids)*100)
        axes[1, 0].plot(range(1, 21), raw, label=role+" 原union>0口径", color=color)
        axes[1, 0].plot(range(1, 21), fixed, "--", label=role+" 固定GT九类", color=color)
        for kind, style in (("campus_train", "-"), ("public_train", "--")):
            values = []
            for epoch in (1, 10, 20):
                group = read(stage / f"diagnostics/epoch_{epoch:02d}/train_development_diagnostic/metrics.json")["groups"][kind]
                values.append(group["miou"]*100)
            axes[1, 1].plot([1, 10, 20], values, style, marker="o", color=color,
                            label=role+(" 校园训练18" if kind == "campus_train" else " 公开训练8"))
    axes[1, 0].set_title("seen2开发参考：仅观察，C未据此选模")
    axes[1, 1].set_title("训练拟合诊断：只在预定第1/10/20轮统计")
    for axis in axes[1]:
        axis.set_xlabel("轮数")
        axis.set_ylabel("mIoU（%）")
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    fig.suptitle("B/C有限开发试验：训练fit、已见开发参考与独立测试0分清；两种loss分开", fontsize=13)
    fig.savefig(OUT / "训练与开发曲线.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(12, 5), constrained_layout=True)
    labels = ["C03 栏杆", "C05 椅腿", "C06 椅腿", "C17 椅腿", "C14 足部"]
    for shift, role, color in ((-.18, "B", "#64748b"), (.18, "C", "#0f766e")):
        bars = axis.bar(np.arange(5)+shift, [payload[role]["fixed_ROIs"][sid]["as_ground"]*100 for sid in FIXED_ROIS],
                        width=.36, label=role+" 固定末轮", color=color)
        axis.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    axis.set_xticks(np.arange(5), labels)
    axis.set_ylim(0, 105)
    axis.set_ylabel("误作ground0的目标像素比例（%）")
    axis.set_title("五处训练ROI：训练关注有效，仍有错分；不是实例漏检率")
    axis.legend()
    axis.grid(axis="y", alpha=.2)
    fig.savefig(OUT / "五ROI误作地面比例.png", dpi=160)
    plt.close(fig)


def prediction(sid, role):
    stage = ROOT / "results/development_pilot_v1/stage_B" if role == "B" else CROOT / "stage_C"
    kind = "seen_dev_holdout" if sid in ("X01", "X14") else "train_development_diagnostic"
    folder = stage / "diagnostics/epoch_20" / kind
    record = next(x for x in read(folder / "metrics.json")["samples"] if x["id"] == sid)
    path = folder / (sid + ".png")
    assert sha(path) == record["mask_png_sha256"]
    with Image.open(path) as image:
        array = np.asarray(image).copy()
    return array, path


def comparisons(payload):
    frozen = read(CROOT / "frozen_inputs/manifest.json")
    taxonomy = read(ROOT / "configs/roi_weighted_development_v1/admission.json")["taxonomy"]
    palette = np.full((256, 3), 150, dtype=np.uint8)
    for row in taxonomy["classes"]:
        palette[row["id"]] = row["rgb"]
    records = []
    (OUT / "原图标签预测对照").mkdir()
    for sid in list(FIXED_ROIS) + ["X01", "X14", "X22"]:
        item = next(x for x in frozen["items"] if x["id"] == sid)
        for entry in item["files"].values():
            assert sha(ROOT / entry["path"]) == entry["sha256"]
        with Image.open(ROOT / item["files"]["image"]["path"]) as source:
            raw = np.asarray(source.convert("RGB")).copy()
        with Image.open(ROOT / item["files"]["mask"]["path"]) as source:
            truth = np.asarray(source).copy()
        annotation = read(ROOT / item["files"]["annotation"]["path"])
        if sid in FIXED_ROIS:
            _, owner, ids = rasterize_owner(annotation, (truth.shape[1], truth.shape[0]))
            roi = next(x for x in annotation["risk_regions"] if x["id"] == FIXED_ROIS[sid])
            target = region_mask(roi, (truth.shape[1], truth.shape[0])) & np.isin(owner, [ids.index(k) for k in roi["region_ids"]])
            target &= np.isin(truth, roi["expected_class_ids"]) & ~np.isin(truth, [0, 255])
        else:
            target = truth == {"X01": 1, "X14": 3, "X22": 2}[sid]
        y, x = np.where(target)
        margin = max(30, round(max(x.max()-x.min(), y.max()-y.min())*.08))
        box = (max(0, int(x.min())-margin), max(0, int(y.min())-margin),
               min(raw.shape[1], int(x.max())+margin+1), min(raw.shape[0], int(y.max())+margin+1))
        images = [Image.fromarray(raw)]
        sources = [item["files"]["image"], item["files"]["mask"]]
        masks = [truth]
        for role in ("B", "C"):
            mask, path = prediction(sid, role)
            assert mask.shape == truth.shape
            masks.append(mask)
            sources.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path)})
        for mask in masks:
            color = palette[mask].copy()
            color[truth == 255] = [150, 150, 150]
            blended = (raw.astype(np.float32)*.28 + color.astype(np.float32)*.72).astype(np.uint8)
            images.append(Image.fromarray(blended))
        sheet = Image.new("RGB", (1600, 1040), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 6), sid+"：原图／批准人工标签／B预测／C预测；同一完整工作图与固定显示裁框", font=font(21), fill="black")
        draw.text((12, 38), "第一行完整画面，第二行按GT固定目标放大；灰=人工ignore，不在该处判定预测好坏；颜色见下方十类表。", font=font(17), fill="black")
        for col, (title, image) in enumerate(zip(("原工作图", "人工GT叠加", "B last20预测叠加", "C last20预测叠加"), images)):
            left = col*400
            draw.text((left+8, 72), title, font=font(17), fill="black")
            for top, part, size in ((102, image, (388, 440)), (575, image.crop(box), (388, 300))):
                view = ImageOps.contain(part, size)
                sheet.paste(view, (left+(400-view.width)//2, top+(size[1]-view.height)//2))
        draw.text((12, 550), "固定GT目标放大（只用于显示，所有指标仍按原始像素分母）", font=font(17), fill="black")
        for i, row in enumerate(taxonomy["classes"]):
            left, top = (i % 4)*400+10, 900+(i//4)*38
            draw.rectangle((left, top+5, left+22, top+25), fill=tuple(row["rgb"]))
            draw.text((left+30, top), str(row["id"])+" "+row["name"], font=font(15), fill="black")
        path = OUT / "原图标签预测对照" / (sid + ".png")
        sheet.save(path)
        records.append({"id": sid, "path": str(path.relative_to(OUT)), "sha256": sha(path),
                        "GT_target_pixels": int(target.sum()), "crop_xyxy_for_display": list(box),
                        "sources": sources, "new_model_forward_calls": 0})
    return records


def main():
    OUT.mkdir(exist_ok=False)
    payload = read(CROOT / "B_vs_C_last20.json")
    runs = {"B": read(ROOT / "results/development_pilot_v1/stage_B/result.json"), "C": read(CROOT / "stage_C/result.json")}
    exports = {"B": read(ROOT / "results/development_pilot_B_export_v1/export_check.json"),
               "C": read(ROOT / "results/roi_weighted_C_export_v1/export_check.json")}
    assert all(r["completed"] and r["optimizer_steps"] == 520 for r in runs.values())
    figures(payload, runs)
    visuals = comparisons(payload)
    artifact_rows = []
    for role, run in runs.items():
        path = ROOT / run["last_checkpoint"]["path"]
        assert sha(path) == run["last_checkpoint"]["sha256"]
        artifact_rows.append({"role": role+"主权重", "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)})
    for role, export in exports.items():
        path = ROOT / export["bundle"]["path"]
        assert sha(path) == export["bundle"]["sha256"]
        artifact_rows.append({"role": role+"三档CPU离线包", "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)})
        for profile in export["profiles"]:
            path = ROOT / ("models/development_pilot_B_export_v1" if role == "B" else "models/roi_weighted_C_export_v1") / profile["model"]["path"]
            artifact_rows.append({"role": role+" "+profile["id"], "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)})
    with (OUT / "主要产物.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(artifact_rows[0]))
        writer.writeheader()
        writer.writerows(artifact_rows)
    c_export = exports["C"]
    summary_text = "小目标训练关注有效，但对外图变差。B/C都没有通过质量验收，不推荐替换默认部署。"
    detail = ("五处训练ROI召回提高，但seen2道路误作地面从80.72%升到98.62%，道路召回为0。"
              "ground精确率/召回从53.08%/93.04%降至46.89%/83.93%；"
              "台阶召回升到60.70%，同时FP增加至248,588。类4仍无预测，seen2人只命中29像素、车辆无预测。"
              "seen2 raw mIoU从31.20%降到22.46%；C新增类2的2,461个FP，使平均类数从9变10，"
              "固定GT九类辅助均值仍降至24.96%，退化不只是平均分母变化。")
    export_text = (f"C最小CPU工程导出数值通过，pixel_exact={c_export['pixel_exact_pass']}。"
                   "C03/C17/X01差0像素，X14差2像素；差异坐标、类别与logits已保留。"
                   "364项state strict加载，B/C模型结构、参数规格及单RGB推理协议相同；"
                   "ONNX没有GT/权图输入、训练loss分支或ArgMax，输出十通道float32连续logits。"
                   "只验证960×544、960×640、736×960三档和四图；其他形状拒绝，没有28图重评、盒端FPS、板端或整机性能结论。")
    (OUT / "metrics").mkdir()
    for path in list((CROOT / "review").glob("*.csv")) + [CROOT / "review/summary.json"]:
        shutil.copyfile(path, OUT / "metrics" / path.name)
    report = (CROOT / "review/C实际结果与B末轮对照.md").read_text(encoding="utf-8")
    report = report.replace("# C一次ROI加权开发试验实际结果", "# B/C最终比较报告")
    report = report.replace("不导出C、不改默认、不连接板端。", "不再追加实验。随后已获主控授权完成唯一最小C三档CPU工程导出，默认和板端不变。")
    report = report.replace("C是否进行工程导出由主控根据本次实际结果另行决定。", "C已完成唯一最小三档CPU工程导出，数值通过与质量不通过必须分开。")
    report = report.replace("概览图：B_C_summary.png", "历史概览图：../roi_weighted_development_v1/review/B_C_summary.png")
    report = report.replace("fixed_visuals内", "../roi_weighted_development_v1/review/fixed_visuals内")
    report = report.replace("完整对照：../B_vs_C_last20.json", "完整对照：../roi_weighted_development_v1/B_vs_C_last20.json")
    report = report.replace("机器可读摘要summary.json", "机器可读历史摘要metrics/summary.json（训练收尾时快照，C工程导出已在本最终报告补充）")
    report = report.replace("fixed_ROIs.csv、groups.csv、all_classes.csv、六份CM CSV、C_epochs.csv", "metrics目录中的fixed_ROIs.csv、groups.csv、all_classes.csv、六份CM CSV、C_epochs.csv")
    report = report.replace("浏览review.html", "浏览index.html")
    report = report.replace("报告复现脚本app/report_roi_weighted_development_v1.py", "最终总览生成脚本app/build_B_C_final_review_v1.py")
    # 原报告保留为历史证据；新总览只改文案与图表位置，不改任何历史数值。
    report += "\n\n## 最终直观结论与下一步数据\n\n" + summary_text + "\n\n" + detail
    report += "\n\n下一步优先补多场地的道路、台阶、路沿、完整人、纸箱等新数据，并保留真正独立测试。本轮不以换成s型号解决，不再启动alpha8/seed/轮数试验。static5把多种静态实体合在一起，仍未与椅子、纸箱等五类命名目标对齐，不能说命名识别已验收。"
    report += "\n\n## 训练与开发曲线、固定图像对照\n\n训练与开发曲线.png：B原CE与C加权CE分开画，不能比较loss下降百分比。五ROI误作地面比例.png：同GT分母的像素比例，不是实例漏检率。原图标签预测对照目录含全部五处ROI及X01/X14/X22，第一行完整画面，第二行仅作显示放大。\n\n"
    report += "## 唯一最小C工程导出\n\n" + export_text
    report += "\n\nC源checkpoint SHA：344f51d1ab369e72a02d5281f19575b258a438a9ecda9fb64487113d7d2bd2ae；stage=C/epoch20/520步；C合同body=8f4dfe9babfdd5f11609f4706499732655c0d49a9ebc152329256528dde2b8ea，训练变体roi_union_ce_weight4。CPU纯ORT包实跑未导入Torch。B/C离线包与权重真实字节数、摘要见主要产物.csv和artifacts.json。"
    report += "\n\n| 输入 | profile | max abs logits | allclose rtol1e-3/atol1e-4 | 类别差像素 | PNG回读 |\n| --- | --- | ---: | --- | ---: | --- |\n"
    report += "\n".join(f"| {r['id']} | {r['profile']} | {r['max_abs_logits']:.9g} | {r['allclose_rtol1e3_atol1e4']} | {r['different_pixels']} | {r['png_roundtrip_pass']} |" for r in c_export["comparisons"])
    structure = read(ROOT / "results/roi_weighted_C_export_v1/B_C_inference_structure.json")
    report += f"\n\nB/C相同模型YAML、全部364项state形状/dtype及参数结构，推理参数量{structure['parameter_count']:,}。三个图均只有images输入、logits输出，图内无ArgMax或训练损失算子；没有把GT或权图放入部署图。预处理及两次连续cv2.INTER_LINEAR恢复与B相同，真实输入SHA又与C保存诊断逐图一致。C导出前后{c_export['protected_file_count']}份历史保护文件SHA未变；导出state和执行源码未变。完整来源/合同/schema/profile/模型路径SHA/inputSHA、差异及纯ORT子进程结果见[工程检查JSON](../roi_weighted_C_export_v1/export_check.json)。"
    report += "\n\nX14差异坐标(y,x)=(565,402)、(1160,658)；不能将数值allclose通过写成逐像素完全一致。完整差异NPZ与Torch/ORT连续logits均保留。CPU入口只导入stdlib/ORT/NumPy/OpenCV，拒绝其他profile；不重跑质量评估。"
    (OUT / "B_C最终比较报告.md").write_text(report, encoding="utf-8")
    roi_rows = "".join(f"<tr><td>{sid}</td><td>{payload['B']['fixed_ROIs'][sid]['target_pixels']:,}</td>"
        f"<td>{payload['B']['fixed_ROIs'][sid]['exact_class_correct_pixels']:,}→{payload['C']['fixed_ROIs'][sid]['exact_class_correct_pixels']:,}</td>"
        f"<td>{pct(payload['B']['fixed_ROIs'][sid]['exact_class_recall'])}→{pct(payload['C']['fixed_ROIs'][sid]['exact_class_recall'])}</td>"
        f"<td>{payload['B']['fixed_ROIs'][sid]['as_ground_pixels']:,}→{payload['C']['fixed_ROIs'][sid]['as_ground_pixels']:,}</td>"
        f"<td>{pct(payload['B']['fixed_ROIs'][sid]['as_ground'])}→{pct(payload['C']['fixed_ROIs'][sid]['as_ground'])}</td></tr>" for sid in FIXED_ROIS)
    group_rows = "".join(f"<tr><td>{name}</td><td>{pct(payload['B']['groups'][name]['miou'])}→{pct(payload['C']['groups'][name]['miou'])}</td>"
        f"<td>{pct(payload['B']['groups'][name]['fixed_GT_supported_miou_auxiliary'])}→{pct(payload['C']['groups'][name]['fixed_GT_supported_miou_auxiliary'])}</td>"
        f"<td>{payload['B']['groups'][name]['miou_included_ids']}→{payload['C']['groups'][name]['miou_included_ids']}</td></tr>" for name in payload['B']['groups'])
    gallery = "".join(f"<figure><h3>{html.escape(v['id'])}</h3><img loading='lazy' src='{v['path']}'><figcaption>原图、批准标签、B与C的同一工作图；GT目标{v['GT_target_pixels']:,}像素，显示裁框不改变统计分母。</figcaption></figure>" for v in visuals)
    artifact_html = "".join(f"<tr><td>{v['role']}</td><td><a href='../../{v['path'].replace(chr(92), '/')}'>{Path(v['path']).name}</a></td><td>{v['bytes']:,}</td><td class='hash'>{v['sha256']}</td></tr>" for v in artifact_rows)
    document = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>B/C最终比较</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:0 20px;color:#172033;background:#f8fafc}}h1{{line-height:1.3}}h2{{margin-top:42px}}.box{{background:white;border:1px solid #cbd5e1;border-radius:12px;padding:20px}}.warning{{border-left:7px solid #dc2626;background:#fff1f2}}img{{max-width:100%;height:auto;border:1px solid #cbd5e1;background:white}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{border:1px solid #cbd5e1;padding:8px;text-align:left}}.scroll{{overflow:auto}}.hash{{font:12px monospace;word-break:break-all}}figure{{margin:30px 0}}a{{color:#0369a1}}nav{{display:flex;flex-wrap:wrap;gap:18px}}</style>
<h1>B/C最终比较：训练内改善，已见开发图总体变差</h1><div class='box warning'><strong>{summary_text}</strong><p>{detail}</p></div>
<p>数据：训练fit=校园18＋公开8；seen开发参考=X01/X14两张、已反复查看；独立test=0。像素误分不等于实例漏检、碰撞或可通行判定。C固定末轮，没有用seen2挑权重或追加训练。</p>
<nav><a href='B_C最终比较报告.md'>完整中文报告</a><a href='artifacts.json'>产物与SHA清单</a><a href='主要产物.csv'>真实文件大小CSV</a><a href='../roi_weighted_development_v1/B_vs_C_last20.json'>全部CM/十类/ROI原始对照</a><a href='../roi_weighted_C_export_v1/export_check.json'>C工程导出检查</a></nav>
<h2>训练与开发参考</h2><p>B/C loss口径不同，各自单独画；训练fit高分不能代替新场地验证。</p><img src='训练与开发曲线.png'>
<div class='scroll'><table><tr><th>数据组</th><th>原mIoU B→C</th><th>同GT支持类辅助均值 B→C</th><th>原mIoU参与类 B→C</th></tr>{group_rows}</table></div>
<h2>五处固定训练ROI</h2><img src='五ROI误作地面比例.png'><div class='scroll'><table><tr><th>ROI</th><th>共同GT分母</th><th>exact像素 B→C</th><th>recall B→C</th><th>ground0像素 B→C</th><th>as-ground B→C</th></tr>{roi_rows}</table></div>
<h2>成功与失败同时看：原图／人工标签／B／C</h2><p>按预定五ROI、道路、台阶及自然地面展示，没有挑成功图片。static5仍是合并类，椅子/纸箱命名没有验收。</p>{gallery}
<h2>三档CPU工程通路</h2><p>{export_text}</p><p>C训练进程CPU峰RSS=null：误采到Windows虚拟环境启动器，原失败记录保留，不为补指标重训。GPU allocated峰735,291,904 bytes是Torch分配峰，不是进程总显存。</p>
<h2>下一步需要的数据</h2><p>优先补多场地、道路/台阶/路沿、完整人、纸箱等数据，建立真正独立test。本轮不靠换s型号作解决结论。训练、开发参考与独立测试必须继续分清。</p>
<h2>主要产物</h2><div class='scroll'><table><tr><th>角色</th><th>文件</th><th>实际bytes</th><th>SHA256</th></tr>{artifact_html}</table></div><p>本轮训练与工程验证均已停止；B、C均未质量通过，默认部署和板端未改变。</p></html>"""
    (OUT / "index.html").write_text(document, encoding="utf-8")
    input_paths = [CROOT / "B_vs_C_last20.json", CROOT / "frozen_inputs/manifest.json",
                   ROOT / "results/development_pilot_v1/frozen_inputs/manifest.json"]
    input_paths += [ROOT / v["path"] for v in artifact_rows]
    manifest = {"report_source_sha256": sha(Path(__file__)), "inputs": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in input_paths],
                "actual_training_sources": {role: run["sources"] for role, run in runs.items()},
                "training_environment": {role: run["environment"] for role, run in runs.items()},
                "contracts": {role: {"body_sha256": run["contract_body_sha256"], "actual_sha256": run["contract_sha256"],
                    "dataset_fingerprint": run["dataset_fingerprint"]} for role, run in runs.items()},
                "visuals": visuals, "new_quality_model_forward_calls": 0, "new_optimizer_steps": 0,
                "C_engineering_export_only_four_images": True, "C_CPU_training_peak_RSS": None}
    save(OUT / "report_execution_manifest.json", manifest)
    shutil.copyfile(Path(__file__), OUT / ("reporter_" + sha(Path(__file__))[:16] + ".py"))
    save(OUT / "artifacts.json", {"primary": artifact_rows, "report_files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
        "sha256": sha(p)} for p in OUT.rglob("*") if p.is_file() and p.name != "artifacts.json"]})
    print(json.dumps({"entry": str(OUT / "index.html"), "new_quality_model_forward_calls": 0, "optimizer_steps": 0,
        "visual_comparisons": len(visuals), "C_export_numerical_pass": c_export["structural_numerical_pass"],
        "C_export_pixel_exact": c_export["pixel_exact_pass"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""复用E十类末轮预测，整理训练改进依据；不启动模型或修改真值。"""

import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from annotation_pilot_v1 import region_mask
from semantic13_expansion_v1 import panel


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/head_warmup_development_v1/stage_E"
PARENTS = ROOT / "results/development_pilot_v1/frozen_inputs"
OUT = ROOT / "results/semantic13_expansion_v1/regression"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_summary_page(report):
    rows = []
    for key, title in [("train_seen", "26张训练已见图"), ("seen_dev_holdout", "2张已反复查看的开发留出")]:
        values = report["groups"][key]
        cells = []
        for metric in ["road_to_ground", "stairs_to_ground", "curb_recall", "person_recall"]:
            value = values[metric]
            cells.append(f"{value['numerator']:,}/{value['denominator']:,}（{value['fraction']:.2%}）")
        rows.append("<tr><td>" + title + "</td>" + "".join("<td>" + v + "</td>" for v in cells) + "</tr>")
    thin = report["thin_structure_screen"]
    text = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E十类开发失败回归</title>
<style>body{max-width:1800px;margin:25px auto;padding:0 18px;font:17px/1.7 system-ui;color:#172033;background:#f5f7fa}table{border-collapse:collapse;background:white}td,th{border:1px solid #ccd3dc;padding:10px}img{max-width:100%}.note{background:#fff0c7;padding:15px}</style>
<h1>已有E十类预测：开发失败回归基线</h1>
<p class="note">复用旧末轮预测，没有新增推理或训练。使用已人工复核的十类父标签；这不是十三类新模型效果，也没有独立测试。红色误分图只比较有效标签，灰色忽略区不计分。</p>
<table><tr><th>数据范围</th><th>车道误分地面</th><th>台阶误分地面</th><th>路沿正确像素/路沿像素</th><th>人正确像素/人体像素</th></tr>""" + "".join(rows) + "</table>"
    text += (f"<p>细杆/栏杆/细支撑：{thin['numerator_coverage_below_half']}/{thin['denominator_nonempty_ROIs']}个非空ROI的正确类别覆盖低于50%。"
             "这是候选漏检筛查；一个ROI可能包含多个部件，不等于真实障碍漏检率或碰撞率。</p>"
             "<p>路沿在训练已见图上也未学会；人与台阶在已见图和开发留出上差异明显。下一轮应优先检查稀有类监督与损失贡献，并补不同实例/场景；不能据此直接断定n容量不足或换s必然改善。</p>")
    for sid in ["C05", "C17", "X01", "X14", "X17"]:
        text += f"<h2>{html.escape(sid)}</h2><img loading='lazy' src='{sid}.jpg'>"
    text += "<p><a href='baseline.json'>原始分母、ROI与来源摘要</a> · <a href='../review.html'>返回十三类新标签复核</a></p></html>"
    (OUT / "index.html").write_text(text, encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=False)
    manifest = json.loads((BASE / "artifact_manifest.json").read_text(encoding="utf-8"))
    digests = {str(Path(row["path"])): row["sha256"] for row in manifest}
    contract = json.loads((BASE / "contract_at_execution.json").read_text(encoding="utf-8"))
    groups, source_rows, risks = {}, [], []
    schema = json.loads((PARENTS / "C05/schema.json").read_text(encoding="utf-8"))
    lut = np.full((256, 3), 145, np.uint8)
    for row in schema["classes"]:
        lut[row["id"]] = row["rgb"]
    for split, ids in [("train_seen", contract["train"]), ("seen_dev_holdout", contract["debug_validation"])]:
        folder = "train_development_diagnostic" if split == "train_seen" else "seen_dev_holdout"
        cm = np.zeros((10, 10), np.int64)
        for sid in ids:
            source = PARENTS / sid
            pred_path = BASE / "diagnostics/epoch_20" / folder / f"{sid}.png"
            digest = sha(pred_path)
            assert digest == digests[str(pred_path.relative_to(ROOT))]
            pred = np.asarray(Image.open(pred_path))
            truth = np.asarray(Image.open(source / "mask.png"))
            annotation = json.loads((source / "annotation.json").read_text(encoding="utf-8"))
            assert annotation["human_review"]["status"] == "approved"
            assert truth.shape == pred.shape and set(np.unique(pred)) <= set(range(10))
            valid = truth != 255
            cm += np.bincount(10 * truth[valid].astype(np.int64) + pred[valid], minlength=100).reshape(10, 10)
            source_rows.append({"id": sid, "split": split, "prediction_path": pred_path.relative_to(ROOT).as_posix(),
                                "prediction_sha256": digest, "truth_sha256": sha(source / "mask.png"),
                                "annotation_sha256": sha(source / "annotation.json")})
            owner = np.full(truth.shape, -1, np.int16)
            for i, reg in enumerate(annotation["regions"]):
                owner[region_mask(reg, (truth.shape[1], truth.shape[0]))] = i
            for risk in annotation.get("risk_regions", []):
                selected = np.zeros(truth.shape, bool)
                for rid in risk["region_ids"]:
                    idx = next(i for i, reg in enumerate(annotation["regions"]) if reg["id"] == rid)
                    selected |= owner == idx
                selected &= region_mask(risk, (truth.shape[1], truth.shape[0])) & valid
                # 只在关联物体最终可见像素内评分，不把栏杆孔洞计成栏杆真值。
                n = int(selected.sum())
                correct = int(((pred == truth) & selected).sum())
                kind = risk.get("risk_type")
                risks.append({"sample_id": sid, "split": split, "risk_id": risk["id"],
                              "risk_type": kind, "target_pixels": n, "correct_pixels": correct,
                              "coverage": correct / n if n else None,
                              "as_ground_pixels": int(((pred == 0) & selected & (truth != 0)).sum()),
                              "thin_structure_screen": kind in {"thin_support", "thin_pole", "railing"},
                              "screen_below_half": bool(n and correct / n < .5)})
            if sid in {"C05", "C17", "X01", "X14", "X17"}:
                work = Image.open(source / "image.png").convert("RGB")
                rgb = np.asarray(work)
                gt_view = Image.fromarray((rgb * .5 + lut[truth] * .5).astype(np.uint8))
                pred_view = Image.fromarray((rgb * .5 + lut[pred] * .5).astype(np.uint8))
                errors = rgb.copy()
                wrong = valid & (truth != pred)
                errors[wrong] = (errors[wrong] * .25 + np.array([255, 30, 45]) * .75).astype(np.uint8)
                panel([work, gt_view, pred_view, Image.fromarray(errors)],
                      [sid + "原图", "已审十类标签", "E十类已缓存预测", "红色=有效标签内误分"], OUT / f"{sid}.jpg")
        def ratio(a, b):
            return {"numerator": int(a), "denominator": int(b), "fraction": float(a / b) if b else None}
        groups[split] = {
            "images": len(ids), "valid_pixels": int(cm.sum()), "confusion_matrix": cm.tolist(),
            "road_to_ground": ratio(cm[1, 0], cm[1].sum()),
            "stairs_to_ground": ratio(cm[3, 0], cm[3].sum()),
            "curb_recall": ratio(cm[4, 4], cm[4].sum()),
            "person_recall": ratio(cm[6, 6], cm[6].sum()),
        }
    thin = [r for r in risks if r["thin_structure_screen"] and r["target_pixels"]]
    report = {
        "model": "E last_epoch20, pilot-v0.2 ten classes; cached outputs only",
        "scope": "开发回归基线，26张训练已见图与2张反复查看的开发留出分别报告；无独立测试",
        "new_model_forwards": 0, "new_optimizer_steps": 0,
        "artifact_manifest_sha256": sha(BASE / "artifact_manifest.json"),
        "groups": groups, "sources": source_rows, "risk_instances": risks,
        "thin_structure_screen": {
            "denominator_nonempty_ROIs": len(thin),
            "numerator_coverage_below_half": sum(r["screen_below_half"] for r in thin),
            "criterion": "低于50%仅作候选漏检筛查，非已冻结安全阈值；ROI不等于真实碰撞事件",
            "target_pixels": sum(r["target_pixels"] for r in thin),
            "correct_pixels": sum(r["correct_pixels"] for r in thin),
        },
        "naming_scope": "十类只能评价父类障碍分割；不能当作椅子/纸箱/树木的细类识别准确率",
    }
    (OUT / "baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_summary_page(report)
    print(json.dumps({"groups": {k: {m: v for m, v in g.items() if m != "confusion_matrix"} for k, g in groups.items()},
                      "thin_structure_screen": report["thin_structure_screen"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

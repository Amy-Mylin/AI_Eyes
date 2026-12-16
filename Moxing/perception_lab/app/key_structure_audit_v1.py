"""已有人工批准轮廓中的细结构检查，不新增推理或虚构空间距离。"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from e13_preserved_development_v1 import ROOT, BACK, read, save


def region_mask(region, wh, normalized):
    w, h = wh
    def convert(points):
        if normalized:
            return [(round(x*(w-1)/1000), round(y*(h-1)/1000)) for x, y in points]
        return [tuple(p) for p in points]
    image = Image.new("L", wh, 0)
    draw = ImageDraw.Draw(image)
    draw.polygon(convert(region["points"]), fill=1)
    for hole in region.get("holes", []):
        draw.polygon(convert(hole), fill=0)
    return np.asarray(image).astype(bool)


def structure_counts(annotation, truth, predicted, item):
    """复用已审ROI的可见GT口径；同图同风险组去重，零分母保留为未评。"""
    h, w = truth.shape
    normalized = annotation["coordinate_system"].startswith("normalized")
    owner = np.full(truth.shape, -1, np.int16)
    ids = [r["id"] for r in annotation["regions"]]
    if len(ids) != len(set(ids)):
        raise ValueError("风险标注区域ID重复")
    for index, region in enumerate(annotation["regions"]):
        owner[region_mask(region, (w, h), normalized)] = index
    rows, warnings, merged = [], [], {}
    types = {"thin_support", "thin_pole", "railing", "curb", "stair_flight"}
    attributes = annotation.get("risk_regions", []) + annotation.get("risk_attributes", [])
    # 历史X18的派生ROI保持原语义，不自动为新样本生成风险真值。
    if item["id"] == "X18":
        region = next(x for x in annotation["regions"] if x["id"] == "visible_front_steps")
        attributes = attributes + [dict(region, risk_type="stair_flight", region_ids=[region["id"]],
                                       expected_class_ids=[3], origin="derived_from_approved_semantic_region")]
    for risk in attributes:
        if risk.get("risk_type") not in types:
            continue
        missing = set(risk.get("region_ids", [])) - set(ids)
        if missing:
            raise ValueError(f"风险ROI关联不存在的区域: {sorted(missing)}")
        expected = risk.get("expected_class_ids", [risk.get("expected_class_id")])
        if not expected or not all(type(c) is int and c in range(13) for c in expected):
            raise ValueError("风险ROI预期类别无效")
        target = region_mask(risk, (w, h), normalized)
        if risk.get("region_ids"):
            target &= np.isin(owner, [ids.index(x) for x in risk["region_ids"]])
        target &= (truth != 255) & np.isin(truth, expected)
        count = int(target.sum())
        if not count:
            warnings.append({"risk_id": risk["id"], "reason": "zero_valid_GT_not_a_pass"})
            continue
        group = "chair_support" if 10 in expected else risk["risk_type"]
        correct = int(((predicted == truth) & target).sum())
        parent_correct = int(((BACK[predicted] == BACK[truth]) & target).sum())
        row = {"risk_id": risk["id"], "group": group, "GT": count,
               "fine_correct": correct, "fine_missed": count - correct,
               "parent_correct": parent_correct, "parent_missed": count - parent_correct,
               "as_walking_surface": int(((predicted == 0) & target).sum()),
               "input_positive_pixels": {str(size): int(cv2.resize(target.astype(np.uint8),
                    (round(w*size/max(h,w)), round(h*size/max(h,w))), interpolation=cv2.INTER_NEAREST).sum())
                    for size in (960, 1280)}}
        rows.append(row)
        merged[group] = merged.get(group, np.zeros(truth.shape, bool)) | target
    summaries = []
    for group, target in merged.items():
        count = int(target.sum())
        correct = int(((predicted == truth) & target).sum())
        parent_correct = int(((BACK[predicted] == BACK[truth]) & target).sum())
        summaries.append({"group": group, "GT": count, "fine_correct": correct,
                          "fine_missed": count-correct, "parent_correct": parent_correct,
                          "parent_missed": count-parent_correct,
                          "as_walking_surface": int(((predicted == 0) & target).sum())})
    return {"status": "scored" if rows else "not_evaluated_no_valid_risk_GT", "rows": rows,
            "summary": summaries, "warnings": warnings,
            "scope": "ROI可见GT像素；排除ignore、孔洞、遮挡；不是碰撞、测距或通过率"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="results/native_person_data49_v1")
    parser.add_argument("--out", default="results/key_structure_audit_v1_r2")
    parser.add_argument("--contract", default="configs/native_person_data49_v1/contract.json")
    args = parser.parse_args()
    out = (ROOT / args.out).resolve()
    assert out.is_relative_to(ROOT / "results")
    assert not out.exists()
    out.mkdir()
    config = read(ROOT / args.contract)
    results = ROOT / args.predictions
    rows, warnings = [], []
    aggregate = defaultdict(lambda: np.zeros(4, np.int64))
    types = {"thin_support", "thin_pole", "railing", "curb", "stair_flight"}
    for item in config["items"]:
        annotation = read(ROOT / item["annotation"])
        # 新人物草稿格式没有风险ROI与区域ID，不强行为它构造风险真值。
        attributes = annotation.get("risk_regions", []) + annotation.get("risk_attributes", [])
        if item["id"] != "X18" and not any(r.get("risk_type") in types for r in attributes):
            continue
        truth = np.asarray(Image.open(ROOT / item["mask"]))
        predicted = np.asarray(Image.open(results / f"{item['id']}.png"))
        h, w = truth.shape
        normalized = annotation["coordinate_system"].startswith("normalized")
        owner = np.full(truth.shape, -1, np.int16)
        ids = [r["id"] for r in annotation["regions"]]
        for index, region in enumerate(annotation["regions"]):
            owner[region_mask(region, (w, h), normalized)] = index
        merged = {}
        risks = list(attributes)
        if item["id"] == "X18":
            region = next(x for x in annotation["regions"] if x["id"] == "visible_front_steps")
            risks.append(dict(region, risk_type="stair_flight", region_ids=[region["id"]],
                              expected_class_ids=[3], origin="derived_from_approved_semantic_region"))
        for risk in risks:
            if risk.get("risk_type") not in types:
                continue
            missing = set(risk.get("region_ids", [])) - set(ids)
            if missing:
                warnings.append({"id": item["id"], "risk": risk["id"], "missing_region_ids": sorted(missing)})
                continue
            expected = risk.get("expected_class_ids", [risk.get("expected_class_id")])
            assert all(c in range(13) for c in expected)
            target = region_mask(risk, (w, h), normalized)
            if risk.get("region_ids"):
                target &= np.isin(owner, [ids.index(x) for x in risk["region_ids"]])
            target &= (truth != 255) & np.isin(truth, expected)
            count = int(target.sum())
            if count == 0:
                warnings.append({"id": item["id"], "risk": risk["id"], "reason": "zero_valid_GT_not_a_pass"})
                continue
            group = "chair_support" if 10 in expected else risk["risk_type"]
            small_counts = {}
            for size in (960, 1280):
                nw, nh = round(w*size/max(h,w)), round(h*size/max(h,w))
                small_counts[str(size)] = int(cv2.resize(target.astype(np.uint8), (nw,nh), interpolation=cv2.INTER_NEAREST).sum())
            correct = int(((predicted == truth) & target).sum())
            parent_correct = int(((BACK[predicted] == BACK[truth]) & target).sum())
            as_ground = int(((predicted == 0) & target).sum())
            rows.append({"id": item["id"], "split": item["split"], "risk_id": risk["id"],
                         "source_risk_type": risk["risk_type"], "group": group, "GT": count,
                         "fine_correct": correct, "parent_correct": parent_correct,
                         "as_walking_surface": as_ground, "input_positive_pixels": small_counts,
                         "geometry_distance_or_passability_validated": False})
            merged[group] = merged.get(group, np.zeros(truth.shape, bool)) | target
        # 同图同风险组去重；不同组并不解释为独立碰撞事件。
        for group, target in merged.items():
            aggregate[(item["split"],group)] += [target.sum(), ((predicted==truth)&target).sum(),
                                                ((BACK[predicted]==BACK[truth])&target).sum(),
                                                ((predicted==0)&target).sum()]
    summaries = [{"split": split, "group": group, "GT": int(v[0]), "fine_correct": int(v[1]),
                  "parent_correct": int(v[2]), "as_walking_surface": int(v[3])}
                 for (split,group),v in aggregate.items()]
    save(out / "counts.json", {"rows": rows, "summary": summaries, "warnings": warnings,
                               "contract": args.contract, "predictions": args.predictions,
                               "extra_model_forwards": 0, "new_training_steps": 0})
    lines = ["# 已审关键结构检查", "", f"只使用指定{len(config['items'])}图合同及预测缓存，不新增推理。ROI内排除遮挡与ignore，绑定已有区域ID或明确可见GT类别；同图同组去重。",
             "input_positive_pixels为按最近邻缩小后的正标签数，不等于模型特征可辨率；未增加网络类别。",
             "", "|集合|风险分组|GT像素|细类正确率|父类正确率|误成步行面|", "|---|---|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"|{r['split']}|{r['group']}|{r['GT']}|{r['fine_correct']/r['GT']:.2%}|{r['parent_correct']/r['GT']:.2%}|{r['as_walking_surface']/r['GT']:.2%}|")
    source_note = ("新X18台阶ROI由已审语义区域直接派生，未把它冒充额外人工风险真值。"
                   if any(x["id"] == "X18" for x in config["items"])
                   else "本合同不含X18；未使用新X18或后续眼位四图。")
    lines += ["", f"有效ROI {len(rows)}；警告{len(warnings)}条，零分母不视为通过。", source_note,
              "本表是图像像素统计，不是漏撞率、距离、高度或身体通过结果。未误成步行面也不等于正确识别或安全。"]
    (out / "关键结构检查.md").write_text("\n".join(lines), encoding="utf-8")
    print({"valid_ROIs":len(rows), "warnings":len(warnings), "summaries": summaries})


if __name__ == "__main__":
    main()

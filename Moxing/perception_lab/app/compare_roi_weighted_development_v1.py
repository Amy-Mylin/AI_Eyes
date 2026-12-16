"""派生B/C末轮完整对照；只读B历史结果，不以seen2选模。"""
import argparse
import copy
from pathlib import Path

from training_gate_v1 import ROOT, read, save, sha
from roi_weighted_contract_v1 import OUT, FIXED_ROIS


def collect(directory):
    train = read(directory / "diagnostics/epoch_20/train_development_diagnostic/metrics.json")
    seen = read(directory / "diagnostics/epoch_20/seen_dev_holdout/metrics.json")
    groups = copy.deepcopy(train["groups"])
    groups["seen_dev_holdout"] = copy.deepcopy(seen["aggregate"])
    rois = {}
    for sid, roi_id in FIXED_ROIS.items():
        sample = next(x for x in train["samples"] if x["id"] == sid)
        rois[sid] = next(x for x in sample["roi"]["records"] if x["id"] == roi_id)
    source_paths = [directory / "result.json",
                    directory / "diagnostics/epoch_20/train_development_diagnostic/metrics.json",
                    directory / "diagnostics/epoch_20/seen_dev_holdout/metrics.json"]
    return {"groups": groups, "fixed_ROIs": rois,
            "sources": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in source_paths]}


def add_fixed_gt_means(value, fixed_ids):
    for name, group in value["groups"].items():
        classes = {x["id"]: x for x in group["classes"]}
        ids = fixed_ids[name]
        group["fixed_GT_supported_ids"] = ids
        group["fixed_GT_supported_miou_auxiliary"] = sum(classes[i]["iou"] for i in ids) / len(ids)
    value["five_ROI_equal_mean"] = {
        metric: sum(row[metric] for row in value["fixed_ROIs"].values()) / 5
        for metric in ("exact_class_recall", "as_ground")}


def baseline_reference():
    value = collect(ROOT / "results/development_pilot_v1/stage_B")
    fixed_ids = {name: [x["id"] for x in group["classes"] if x["gt_support"] > 0]
                 for name, group in value["groups"].items()}
    add_fixed_gt_means(value, fixed_ids)
    value.update(role="read_only_B_last20_comparison_reference", primary="last_epoch20",
                 checkpoint_sha256="6aa4bb35fc13879cc0a15da592e973cf19ac7612ab52de11a6c70ab7432027f3",
                 C_training_executed=False, weighted_loss_percent_comparison=False)
    return value


def compare():
    result = read(OUT / "stage_C/result.json")
    if not result["completed"] or result["optimizer_steps"] != 520 or result["last_checkpoint"]["epoch"] != 20:
        raise RuntimeError("C尚未完成20轮520步，不能生成末轮对照")
    baseline = read(OUT / "B_last20_reference.json")
    for record in baseline["sources"]:
        if sha(ROOT / record["path"]) != record["sha256"]:
            raise RuntimeError("B原始结果变化")
    current = collect(OUT / "stage_C")
    fixed_ids = {name: group["fixed_GT_supported_ids"] for name, group in baseline["groups"].items()}
    add_fixed_gt_means(current, fixed_ids)
    deltas = {"groups": {}, "fixed_ROIs": {}}
    for name, group in current["groups"].items():
        prior = baseline["groups"][name]
        if [x["gt_support"] for x in group["classes"]] != [x["gt_support"] for x in prior["classes"]]:
            raise RuntimeError("B/C GT分母不同")
        deltas["groups"][name] = {
            "historical_union_positive_miou_delta": group["miou"] - prior["miou"],
            "B_union_positive_ids": prior["miou_included_ids"], "C_union_positive_ids": group["miou_included_ids"],
            "fixed_GT_supported_ids": fixed_ids[name],
            "fixed_GT_supported_miou_delta": group["fixed_GT_supported_miou_auxiliary"] - prior["fixed_GT_supported_miou_auxiliary"],
            "class5_FP_delta": group["classes"][5]["fp"] - prior["classes"][5]["fp"],
        }
    for sid, roi in current["fixed_ROIs"].items():
        prior = baseline["fixed_ROIs"][sid]
        if roi["target_pixels"] != prior["target_pixels"]:
            raise RuntimeError("B/C固定ROI分母不同")
        deltas["fixed_ROIs"][sid] = {k + "_delta": roi[k] - prior[k] for k in ("exact_class_recall", "as_ground")}
    payload = {"B": baseline, "C": current, "signed_deltas": deltas,
               "scope": "全部未加权指标与完整10x10混淆矩阵；开发集非独立测试；加权训练loss不作百分比收益",
               "selection": "预注册C末轮；无论收益/退化均保留全部组/类/ROI"}
    path = OUT / "B_vs_C_last20.json"
    if path.exists():
        raise RuntimeError("末轮对照已存在，不覆盖")
    save(path, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if args.baseline_only:
        path = OUT / "B_last20_reference.json"
        if path.exists():
            raise RuntimeError("B只读派生基线已存在，不覆盖")
        save(path, baseline_reference())
    else:
        compare()


if __name__ == "__main__":
    main()

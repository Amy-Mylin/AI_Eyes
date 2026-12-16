"""在有标注像素内评估；模型间一致率只用于数值回归，不称作准确率。"""
import cv2
import numpy as np
from PIL import Image
import json
from pathlib import Path

CONFIG = json.loads((Path(__file__).resolve().parents[1]/"configs/evaluation.json").read_text())

# 只合并双方真实共有的语义，未覆盖的台阶、路缘等保留在风险指标中。
COMMON = CONFIG["common_classes"]
CITY_TO_COMMON = np.array(CONFIG["city_to_common"], np.uint8)
SANPO_TO_COMMON = np.full(256, 255, np.uint8)
for label, common in CONFIG["sanpo_to_common"].items():
    SANPO_TO_COMMON[int(label)] = common
GROUND_IDS = CONFIG["candidate_ground_sanpo"]
RISK_IDS = CONFIG["risk_sanpo"]


def read_truth(path):
    array = np.asarray(Image.open(path).convert("RGB"))
    # SANPO官方RGB第一通道为semantic，不能使用OpenCV的BGR第一通道。
    semantic = array[:,:,0]
    if semantic.max() > 30:
        raise ValueError("SANPO类别超出官方labelmap")
    return semantic


def boundary(mask, valid):
    edge = np.zeros(mask.shape, bool)
    different = (mask[1:] != mask[:-1]) & valid[1:] & valid[:-1]
    edge[1:] |= different
    edge[:-1] |= different
    different = (mask[:,1:] != mask[:,:-1]) & valid[:,1:] & valid[:,:-1]
    edge[:,1:] |= different
    edge[:,:-1] |= different
    return edge & valid


def quality(prediction, semantic, details=False):
    truth = SANPO_TO_COMMON[semantic]
    pred = CITY_TO_COMMON[prediction]
    valid = truth != 255
    cm = np.bincount(13 * truth[valid].astype(np.int32) + pred[valid], minlength=169).reshape(13,13)
    # 原图3像素欧氏容差；先剔除ignore边缘3像素，防止越过无标注区域匹配。
    yy, xx = np.ogrid[-3:4,-3:4]
    kernel = ((xx*xx + yy*yy) <= 9).astype(np.uint8)
    safe = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0).astype(bool)
    bp, bt = boundary(pred, safe), boundary(truth, safe)
    dp = cv2.dilate(bp.astype(np.uint8), kernel).astype(bool)
    dt = cv2.dilate(bt.astype(np.uint8), kernel).astype(bool)
    labeled = semantic > 0
    ground = prediction == 1
    gt_ground = np.isin(semantic, GROUND_IDS)
    risk = np.isin(semantic, RISK_IDS)
    record = {"confusion": cm.tolist(), "pixels": int(semantic.size),
              "labeled_pixels": int(labeled.sum()), "common_pixels": int(valid.sum()),
              "predicted_ground_labeled": int((ground & labeled).sum()),
              "correct_ground": int((ground & gt_ground).sum()),
              "truth_ground": int(gt_ground.sum()), "risk_pixels": int(risk.sum()),
              "risk_as_ground": int((ground & risk).sum()),
              "road_as_ground": int((ground & (semantic == 1)).sum()),
              "pred_boundary": int(bp.sum()), "truth_boundary": int(bt.sum()),
              "matched_pred_boundary": int((bp & dt).sum()),
              "matched_truth_boundary": int((bt & dp).sum())}
    if details:
        bins = {"small_lt1024": [0,0,0], "medium_1024_32767": [0,0,0],
                "large_ge32768": [0,0,0]}
        for category in [4,5,6,10,11,12]:
            count, components, stats, _ = cv2.connectedComponentsWithStats(
                (truth == category).astype(np.uint8), connectivity=8)
            areas = stats[1:, cv2.CC_STAT_AREA]
            correct = np.bincount(components[(truth == category) & (pred == category)],
                                  minlength=count)[1:]
            for key, choose in [("small_lt1024", areas < 1024),
                                ("medium_1024_32767", (areas >= 1024)&(areas <32768)),
                                ("large_ge32768", areas >=32768)]:
                bins[key][0] += int(choose.sum())
                bins[key][1] += int(areas[choose].sum())
                bins[key][2] += int(correct[choose].sum())
        record["object_component_recall_counts"] = bins
    return record


def ratio(a, b):
    return float(a / b) if b else None


def summarize_quality(records):
    cm = np.sum([r["confusion"] for r in records], axis=0)
    tp = cm.diagonal()
    union = cm.sum(0) + cm.sum(1) - tp
    ious = [ratio(int(a),int(b)) for a,b in zip(tp,union)]
    totals = {k: sum(r[k] for r in records) for k in records[0]
              if isinstance(records[0][k], int)}
    precision = ratio(totals["matched_pred_boundary"], totals["pred_boundary"])
    recall = ratio(totals["matched_truth_boundary"], totals["truth_boundary"])
    f1 = 2*precision*recall/(precision+recall) if precision and recall else 0.0
    return {"images": len(records), "confusion": cm.tolist(),
            "per_class_iou": dict(zip(COMMON,ious)),
            "miou": float(np.mean([v for v in ious if v is not None])),
            "boundary_f1_tolerance_3px": f1, "boundary_precision": precision,
            "boundary_recall": recall,
            "candidate_ground_precision": ratio(totals["correct_ground"],totals["predicted_ground_labeled"]),
            "candidate_ground_recall": ratio(totals["correct_ground"],totals["truth_ground"]),
            "risk_as_ground_rate": ratio(totals["risk_as_ground"],totals["risk_pixels"]),
            "common_coverage_of_labeled": ratio(totals["common_pixels"],totals["labeled_pixels"]),
            "totals": totals}


def summarize_latency(rows):
    keys = [k for k in rows[0] if k.endswith("_ms") and rows[0][k] is not None]
    return {key: {"p50": float(np.percentile([x[key] for x in rows],50)),
                  "p95": float(np.percentile([x[key] for x in rows],95)),
                  "p99": float(np.percentile([x[key] for x in rows],99)),
                  "max": max(x[key] for x in rows),
                  "mean": float(np.mean([x[key] for x in rows]))} for key in keys}

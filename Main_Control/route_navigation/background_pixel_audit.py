"""人工选定固定背景图块的独立像素位移核对；只评估，不给定位器真值。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "Scene_Capture/captures/20261109_213545_dynamic/samples"
REFERENCE = "f01843"
QUERIES = ("f01848", "f01858", "f01873")
# 由原RGB目视选出的稳定背景：左上摆件/墙、柜门框、右侧柜面；避开绿包与手臂。
PATCHES = {"wall_ornament": (45, 25, 115, 90),
           "cabinet_frame": (205, 10, 105, 125),
           "right_cabinet": (535, 30, 85, 210)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference, query, box):
    x, y, w, h = box
    patch = reference[y:y+h, x:x+w]
    radius = 20
    x0, y0 = max(0, x-radius), max(0, y-radius)
    x1, y1 = min(query.shape[1], x+w+radius), min(query.shape[0], y+h+radius)
    scores = cv2.matchTemplate(query[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, best = cv2.minMaxLoc(scores)
    return {"dx_px": best[0] + x0 - x, "dy_px": best[1] + y0 - y,
            "normalized_correlation": round(float(score), 4)}


def top_band_lk(first, last):
    mask = np.zeros_like(first)
    mask[:140] = 255
    points = cv2.goodFeaturesToTrack(first, maxCorners=300, qualityLevel=0.01,
                                     minDistance=7, mask=mask)
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(first, last, points, None)
    backward, back_ok, _ = cv2.calcOpticalFlowPyrLK(last, first, forward, None)
    valid = (ok.reshape(-1) == 1) & (back_ok.reshape(-1) == 1)
    valid &= np.linalg.norm(backward.reshape(-1, 2) - points.reshape(-1, 2), axis=1) < 0.5
    flow = forward.reshape(-1, 2)[valid] - points.reshape(-1, 2)[valid]
    length = np.linalg.norm(flow, axis=1)
    return {"valid_points": int(len(flow)), "flow_median_px": round(float(np.median(length)), 4),
            "flow_p95_px": round(float(np.percentile(length, 95)), 4),
            "median_dxdy_px": np.round(np.median(flow, axis=0), 5).tolist()}


if __name__ == "__main__":
    reference_path = FOLDER / f"{REFERENCE}.jpg"
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    result = {"scope": "manual background ROI pixel check; not camera metric ground truth",
              "roi_selection": "original RGB inspection before locator repair; static cabinet/wall patches outside green object and arm",
              "reference": REFERENCE, "reference_sha256": sha(reference_path), "patches_xywh": PATCHES,
              "queries": []}
    for name in QUERIES:
        path = FOLDER / f"{name}.jpg"
        query = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        result["queries"].append({"sample_id": name, "sha256": sha(path),
                                  "patch_results": {label: compare(reference, query, box)
                                                    for label, box in PATCHES.items()}})
    start = FOLDER / "f01568.jpg"
    maximum = FOLDER / "f02448.jpg"
    result["long_interval_top_band"] = {"start": "f01568", "end": "f02448",
                                        "start_sha256": sha(start), "end_sha256": sha(maximum),
                                        "region": "original RGB y<140, chosen by fixed background visual audit",
                                        "method": "ShiTomasi+LK, forward-backward error <0.5px",
                                        **top_band_lk(cv2.imread(str(start), cv2.IMREAD_GRAYSCALE),
                                                      cv2.imread(str(maximum), cv2.IMREAD_GRAYSCALE))}
    output = Path(__file__).resolve().parent / "evidence" / "background_pixel_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["queries"], ensure_ascii=False))

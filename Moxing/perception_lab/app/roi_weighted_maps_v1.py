"""C训练权图：沿用已批准多边形的最终owner，重叠目标只计一次。"""
import cv2
import numpy as np

from semantic10_metrics_v1 import rasterize_owner, region_mask


def build_weights(annotation, truth):
    if truth.ndim != 2 or truth.dtype != np.uint8:
        raise ValueError("权图需要二维uint8批准GT")
    wh = (truth.shape[1], truth.shape[0])
    raster, owner, ids = rasterize_owner(annotation, wh)
    if not np.array_equal(raster, truth):
        raise ValueError("canonical最终栅格与批准mask不一致")
    target = np.zeros(truth.shape, dtype=bool)
    records = []
    seen = set()
    for roi in annotation["risk_regions"]:
        expected, selected = roi.get("expected_class_ids", []), roi.get("region_ids", [])
        if (roi["id"] in seen or not expected or not selected or set(selected) - set(ids)
                or set(expected) - set(range(10))):
            raise ValueError("ROI来源/类别/ID不完整或重复")
        seen.add(roi["id"])
        owned = np.isin(owner, [ids.index(key) for key in selected])
        pixels = region_mask(roi, wh) & owned & np.isin(truth, expected) & (truth != 0) & (truth != 255)
        target |= pixels
        records.append({"id": roi["id"], "risk_type": roi.get("risk_type"),
                        "target_pixels": int(pixels.sum()), "expected_class_ids": expected,
                        "region_ids": selected})
    weights = (truth != 255).astype(np.float32)
    weights[target] = 4.0
    validate_weights(truth, weights)
    return weights, target, records


def validate_weights(truth, weights):
    if weights.shape != truth.shape or weights.dtype != np.float32 or set(np.unique(weights)) - {0., 1., 4.}:
        raise ValueError("权图规格或权值不符")
    if not np.array_equal(weights == 0, truth == 255):
        raise ValueError("ignore必须且仅有权值0")
    target = weights == 4
    if np.any(target & np.isin(truth, [0, 255])):
        raise ValueError("加权目标落在ground/ignore")
    valid = int((truth != 255).sum())
    count = int(target.sum())
    if float(weights.sum(dtype=np.float64)) != valid + 3 * count:
        raise ValueError("权值总和不等于valid+3*target")
    return {"valid": valid, "target": count, "sum_weights": valid + 3 * count}


def map_to_B(truth, weights):
    # 必须与B实际GT路径一致：同round、cv2最近邻、stride32、居中pad。
    h, w = truth.shape
    gain = 960 / max(h, w)
    nh, nw = round(h * gain), round(w * gain)
    ih, iw = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
    top, left = (ih - nh) // 2, (iw - nw) // 2
    mask = np.full((ih, iw), 255, dtype=np.uint8)
    mapped = np.zeros((ih, iw), dtype=np.float32)
    mask[top:top + nh, left:left + nw] = cv2.resize(truth, (nw, nh), interpolation=cv2.INTER_NEAREST)
    mapped[top:top + nh, left:left + nw] = cv2.resize(weights, (nw, nh), interpolation=cv2.INTER_NEAREST)
    validate_weights(mask, mapped)
    tx = {"reference_hw": [h, w], "tensor_hw": [ih, iw], "valid_hw": [nh, nw], "pad_top_left": [top, left],
          "reference_to_input": [[nw/w, 0, left], [0, nh/h, top], [0, 0, 1]], "crop": False}
    return mask, mapped, tx

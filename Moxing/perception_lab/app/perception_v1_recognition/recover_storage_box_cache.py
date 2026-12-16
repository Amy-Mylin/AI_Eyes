"""只用已保存的D02解码张量，恢复未确认实体的反事实后处理几何。"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics.utils import nms, ops


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition"
RAW = ROOT / "results/yoloe_object_frontend_v1/comparison/N06D02/raw_model_output.pt"
IMAGE = ROOT / "results/development_capture_20261106/frames/N06D02.png"
IDS = ROOT / "results/object_frontend_inputs_v1/N06D02_instance_ids.png"
VALID = ROOT / "results/object_frontend_inputs_v1/N06D02_object_eval_valid.png"
CHAIR = ROOT / "results/yoloe_object_frontend_v1/comparison/N06D02/prediction_000.png"
CLASS_ID = 3916  # 原生词表storage box；不映射成项目纸箱。


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    contract = OUT / "storage_box_cache_contract.json"
    if not contract.is_file():
        raise FileNotFoundError("缺预冻结合同")
    raw = torch.load(RAW, map_location="cpu", weights_only=True)
    decoded, proto = raw[0]
    assert decoded.shape == (1, 4621, 10710) and proto.shape == (1, 32, 136, 240)
    matrix = decoded[0]
    score, anchor = matrix[4 + CLASS_ID].max(dim=0)
    winner_score, winner_class = matrix[4:4 + 4585, anchor].max(dim=0)
    anchor_xywh = matrix[:4, anchor].tolist()
    # 与原固定流程同版NMS、阈值和mask路径，仅反事实选择原生3916。
    predictions = nms.non_max_suppression(
        raw[0], conf_thres=0.25, iou_thres=0.7, classes=[CLASS_ID],
        agnostic=True, max_det=50, nc=4585, end2end=False)
    pred = predictions[0].clone()
    original = np.asarray(Image.open(IMAGE).convert("RGB"))
    assert original.shape == (720, 1280, 3)
    pred[:, :4] = ops.scale_boxes((544, 960), pred[:, :4], original.shape[:2])
    masks = ops.process_mask_native(proto[0], pred[:, 6:], pred[:, :4], original.shape[:2]) if len(pred) else torch.zeros((0, 720, 1280))
    nonempty = masks.amax((-2, -1)) > 0 if len(pred) else torch.zeros((0,), dtype=torch.bool)
    pred, masks = pred[nonempty], masks[nonempty]
    ids = np.asarray(Image.open(IDS))
    valid = np.asarray(Image.open(VALID)) != 0
    chair = np.asarray(Image.open(CHAIR)) != 0
    assert ids.shape == valid.shape == chair.shape == (720, 1280)
    records = []
    for index, (box, mask_tensor) in enumerate(zip(pred, masks)):
        mask = mask_tensor.numpy() != 0
        path = OUT / f"D02_storage_candidate_{index:02d}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(path)
        overlap = {str(object_id): {"intersection_pixels": int((mask & valid & (ids == object_id)).sum()),
                                    "reference_pixels": int((valid & (ids == object_id)).sum())}
                   for object_id in (1, 2, 3)}
        records.append({"index": index, "native_class_id": int(box[5]),
                        "label": "未确认实体候选(storage box原生名)", "score": float(box[4]),
                        "box_xyxy_original": [float(value) for value in box[:4]],
                        "mask_pixels": int(mask.sum()), "mask_path": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "mask_sha256": sha(path), "overlap_with_reference": overlap,
                        "overlap_with_existing_chair_mask_pixels": int((mask & chair).sum())})
    if records:
        selected = min(records, key=lambda r: abs(r["score"] - float(score)))
        selected_mask = np.asarray(Image.open(ROOT / selected["mask_path"])) != 0
        left = original.copy()
        left[chair] = (.5 * left[chair] + .5 * np.array([45, 170, 255])).astype(np.uint8)
        right = original.copy()
        right[selected_mask] = (.45 * right[selected_mask] + .55 * np.array([255, 85, 155])).astype(np.uint8)
        for object_id, color in ((1, (0, 190, 255)), (2, (0, 255, 100)), (3, (255, 210, 0))):
            contour, _ = cv2.findContours(((ids == object_id) & valid).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(right, contour, -1, color, 2)
        x1, y1, x2, y2 = map(int, selected["box_xyxy_original"])
        cv2.rectangle(right, (x1, y1), (x2, y2), (255, 85, 155), 2)
        panel = np.concatenate([left, right], axis=1)
        Image.fromarray(panel).save(OUT / "D02_storage_cache_comparison.jpg", quality=93)
    result = {
        "contract_sha256": sha(contract), "raw_cache_sha256": sha(RAW),
        "new_model_forwards": 0, "NMS_class_filter_counterfactual": [CLASS_ID],
        "anchor": {"index": int(anchor), "storage_box_score": float(score),
                   "winning_class_id": int(winner_class), "winning_score": float(winner_score),
                   "input_xywh": anchor_xywh},
        "post_NMS_nonempty_candidates": len(records), "candidates": records,
        "boundary": "同组开发单帧的缓存恢复；名称与材料均未确认，未接入现用输出，不作新质量评测"}
    (OUT / "storage_box_cache_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: value for k, value in result.items() if k != "raw_cache_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

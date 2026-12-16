"""旧批O01视觉参考，对同组开发三帧各做一次受限预测。"""
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition/visual_reference_O01_v1"
CONTRACT = ROOT / "results/perception_v1_recognition/visual_reference_contract.json"
MANIFEST = ROOT / "results/object_frontend_inputs_v1/inputs.json"
WEIGHT = ROOT / "models/yoloe_object_frontend_v1/yoloe-26n-seg.pt"
REFERENCE = ROOT / "data/eyeview_structure_batch_v1/working_images/O01.png"
ANNOTATION = ROOT / "data/eyeview_structure_batch_v1/O01.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, expected):
    actual = sha(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(f"输入SHA不符：{path}")


def match_instances(gt_ids, valid, masks, classes):
    gt = [(gt_ids == i) & valid for i in (1, 2, 3)]
    p = [mask & valid for mask in masks]
    matrix = [[float((mask & ref).sum() / (mask | ref).sum()) if (mask | ref).any() else 0.0
               for ref in gt] for mask in p]
    intersection = [[int((mask & ref).sum()) for ref in gt] for mask in p]
    eligible = [(-matrix[j][k], j, k + 1) for j in range(len(p)) for k in range(3)
                if p[j].any() and classes[j] == (0 if k == 0 else 1) and matrix[j][k] >= .5]
    used_pred, used_gt, matches = set(), set(), []
    for negative_iou, pred_index, gt_id in sorted(eligible):
        if pred_index not in used_pred and gt_id not in used_gt:
            matches.append({"prediction_index": pred_index, "GT_id": gt_id, "IoU": -negative_iou})
            used_pred.add(pred_index)
            used_gt.add(gt_id)
    outside = [j for j, mask in enumerate(p) if not mask.any()]
    false_positive = [j for j in range(len(p)) if j not in used_pred and j not in outside]
    return {"IoU_matrix": matrix, "intersection_matrix": intersection, "matched": matches,
            "FN_GT_ids": [i for i in (1, 2, 3) if i not in used_gt],
            "FP_prediction_indices": false_positive, "outside_valid_prediction_indices": outside}


def preflight(contract, manifest):
    check(WEIGHT, contract["model"]["sha256"])
    check(REFERENCE, contract["reference"]["image_sha256"])
    check(ANNOTATION, contract["reference"]["annotation_sha256"])
    check(MANIFEST, contract["target"]["manifest_sha256"])
    annotation = json.loads(ANNOTATION.read_text(encoding="utf-8"))
    regions = {r["id"]: r for r in annotation["regions"]}
    for region_id, cls, box in zip(contract["reference"]["prompt_region_ids"],
                                   (10, 11, 11), contract["reference"]["prompt_boxes_xyxy"]):
        region = regions[region_id]
        points = region["points"]
        actual = [min(p[0] for p in points), min(p[1] for p in points),
                  max(p[0] for p in points), max(p[1] for p in points)]
        assert region["review_status"] == "approved_by_user" and region["class_id"] == cls and actual == box
    frames = {f["id"]: f for f in manifest["frames"]}
    assert set(contract["target"]["ids"]) <= set(frames)
    for sid in contract["target"]["ids"]:
        frame = frames[sid]
        for key in ("image", "instance_ids", "object_evaluation_valid"):
            check(ROOT / frame[key]["path"], frame[key]["sha256"])
        assert frame["source"]["complete_capture_group"] == contract["target"]["group"]
    return frames


def evaluate(sid, frame, result):
    folder = OUT / sid
    folder.mkdir()
    image = np.asarray(Image.open(ROOT / frame["image"]["path"]).convert("RGB"))
    ids = np.asarray(Image.open(ROOT / frame["instance_ids"]["path"]))
    valid = np.asarray(Image.open(ROOT / frame["object_evaluation_valid"]["path"])) == 1
    boxes = result.boxes.data.cpu().numpy() if result.boxes is not None else np.zeros((0, 6))
    masks = result.masks.data.cpu().numpy().astype(bool) if result.masks is not None else np.zeros((0, *ids.shape), bool)
    assert image.shape == (720, 1280, 3) and ids.shape == valid.shape == (720, 1280)
    assert len(boxes) == len(masks)
    classes = [int(b[5]) for b in boxes]
    assert all(c in (0, 1) for c in classes)
    matching = match_instances(ids, valid, masks, classes)
    overlay = image.copy()
    records = []
    for index, (box, mask) in enumerate(zip(boxes, masks)):
        path = folder / f"prediction_{index:02d}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(path)
        color = np.array([50, 185, 255] if int(box[5]) == 0 else [255, 85, 155])
        overlay[mask] = (.45 * overlay[mask] + .55 * color).astype(np.uint8)
        contour, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contour, -1, color.tolist(), 1)
        records.append({"index": index, "visual_group": int(box[5]), "name": f"object{int(box[5])}",
                        "confidence": float(box[4]), "box_xyxy": [float(x) for x in box[:4]],
                        "mask_path": str(path.relative_to(ROOT)).replace("\\", "/"), "mask_sha256": sha(path)})
    Image.fromarray(overlay).save(folder / "overlay.png")
    risk_files = sorted((ROOT / "results/yoloe_object_frontend_v1/comparison" / sid).glob("ROI_*.png"))
    assert len(risk_files) == 1
    roi = np.asarray(Image.open(risk_files[0])) != 0
    chair_union = np.any(masks[np.array(classes) == 0], axis=0) if 0 in classes else np.zeros(ids.shape, bool)
    pf = json.loads((ROOT / "results/yoloe_object_frontend_v1/comparison" / sid / "metrics.json").read_text(encoding="utf-8"))["chair_support"][0]
    roi_pixels = int(roi.sum())
    assert roi_pixels == pf["GT_visible_pixels"]
    covered = int((chair_union & roi).sum())
    drop_pp = 100 * (pf["any_chair_covered"] - covered) / roi_pixels
    return {"id": sid, "prediction_count": len(records), "predictions": records, "matching": matching,
            "chair_support": {"ROI": str(risk_files[0].relative_to(ROOT)).replace("\\", "/"),
                              "GT_visible_pixels": roi_pixels, "visual_chair_covered": covered,
                              "PF_chair_covered": pf["any_chair_covered"], "drop_percentage_points": drop_pp},
            "predictor_speed_ms": result.speed,
            "scope": "同组开发帧；视觉组1为箱形定位，不证明纸质"}


def main():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    frames = preflight(contract, manifest)
    if OUT.exists():
        raise RuntimeError("固定视觉实验目录已存在，禁止重复前向")
    OUT.mkdir(parents=True)
    (OUT / "run_lock.json").write_text(json.dumps({"contract_sha256": sha(CONTRACT), "script_sha256": sha(Path(__file__))}, indent=2), encoding="utf-8")

    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"))
    network_attempts = []
    def deny_network(*args, **kwargs):
        network_attempts.append("socket_operation")
        raise PermissionError("视觉参考实验禁止网络")
    for method in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, method, deny_network)
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    sys.addaudithook(lambda event, args: deny_network() if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"} else None)

    import torch
    from ultralytics import YOLOE
    from ultralytics.nn.tasks import BaseModel, YOLOEModel
    from ultralytics.nn.autobackend import AutoBackend

    counters = {"setup_forwards": 0, "reference_forwards": 0, "target_forwards": 0,
                "visual_embedding_calls": 0, "text_calls": 0, "jit_load_calls": 0,
                "warmup_suppressed": 0}
    phase = ["setup"]
    original_forward = BaseModel.forward
    def count_forward(self, *args, **kwargs):
        key = phase[0] + "_forwards"
        counters[key] += 1
        if counters["setup_forwards"] > 0 or counters["reference_forwards"] > 1 or counters["target_forwards"] > 3:
            raise RuntimeError("超出冻结前向预算")
        return original_forward(self, *args, **kwargs)
    BaseModel.forward = count_forward
    def deny_text(*args, **kwargs):
        counters["text_calls"] += 1
        raise RuntimeError("禁止文本编码")
    YOLOEModel.get_text_pe = deny_text
    def deny_jit(*args, **kwargs):
        counters["jit_load_calls"] += 1
        raise RuntimeError("禁止加载MobileCLIP/文本TorchScript")
    torch.jit.load = deny_jit
    def no_warmup(*args, **kwargs):
        counters["warmup_suppressed"] += 1
    AutoBackend.warmup = no_warmup

    from ultralytics.models.yolo.yoloe.predict import YOLOEVPSegPredictor
    original_get_vpe = YOLOEVPSegPredictor.get_vpe
    timings = {"reference_encoding_wall_ms": None, "first_predict_total_wall_ms": None,
               "target_predict_wall_ms": []}
    def timed_vpe(self, source):
        phase[0] = "reference"
        start = time.perf_counter()
        try:
            value = original_get_vpe(self, source)
            counters["visual_embedding_calls"] += 1
            if counters["visual_embedding_calls"] > 1:
                raise RuntimeError("视觉参考编码超过一次")
            return value
        finally:
            timings["reference_encoding_wall_ms"] = (time.perf_counter() - start) * 1000
            phase[0] = "target"
    YOLOEVPSegPredictor.get_vpe = timed_vpe

    status = {"completed": False, "contract_sha256": sha(CONTRACT), "weight_sha256": sha(WEIGHT),
              "reference_image_sha256": sha(REFERENCE), "training_steps": 0,
              "license": "AGPL local development only; product unresolved", "frames": []}
    try:
        model = YOLOE(str(WEIGHT))
        assert not model.model.model[-1].is_fused
        assert counters["setup_forwards"] == 0
        params = dict(imgsz=960, device=0, half=False, conf=.25, iou=.7, max_det=50,
                      retina_masks=True, rect=True, nms=True, agnostic_nms=True,
                      augment=False, compile=False, save=False, verbose=False, batch=1)
        prompts = {"bboxes": np.asarray(contract["reference"]["prompt_boxes_xyxy"], np.float32),
                   "cls": np.asarray(contract["reference"]["prompt_cls"], np.int64)}
        for index, sid in enumerate(contract["target"]["ids"]):
            source = str(ROOT / frames[sid]["image"]["path"])
            start = time.perf_counter()
            if index == 0:
                result = model.predict(source, refer_image=str(REFERENCE), visual_prompts=prompts,
                                       predictor=YOLOEVPSegPredictor, **params)[0]
                timings["first_predict_total_wall_ms"] = (time.perf_counter() - start) * 1000
            else:
                result = model.predict(source, **params)[0]
            timings["target_predict_wall_ms"].append((time.perf_counter() - start) * 1000)
            assert counters["reference_forwards"] == 1 and counters["target_forwards"] == index + 1
            assert counters["visual_embedding_calls"] == 1 and counters["text_calls"] == counters["jit_load_calls"] == 0
            assert model.model.names == {0: "object0", 1: "object1"}
            status["frames"].append(evaluate(sid, frames[sid], result))
        status["completed"] = True
    finally:
        status["counters"] = counters
        status["timings"] = timings
        status["network_attempts"] = network_attempts
        status["scope"] = "3个同组开发帧；实物是否同一套未核；非独立验收、非盒端、未训练"
        (OUT / "result.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": status["completed"], "counters": counters, "timings": timings,
                      "frame_summary": [{"id": r["id"], "count": r["prediction_count"],
                                         "matches": r["matching"]["matched"],
                                         "FP": r["matching"]["FP_prediction_indices"],
                                         "support": r["chair_support"]} for r in status["frames"]]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

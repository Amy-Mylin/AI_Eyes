"""两张教室多椅的PF固定开发诊断；保留全部候选，不训练不接设备。"""
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build_c18_c19_instance_reference import GROUPS, region_mask


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "results/perception_v1_recognition/C18_C19_pf_contract.json"
RECOVERY = ROOT / "results/perception_v1_recognition/C18_C19_pf_recovery_01.json"
OUT = ROOT / "results/perception_v1_recognition/C18_C19_pf_diagnostic_recovery_01"
WEIGHT = ROOT / "models/yoloe_object_frontend_v1/yoloe-26n-seg-pf.pt"
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, expected):
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f"输入SHA不符：{path}")


def evaluate(frame, result):
    sid = frame["id"]
    folder = OUT / sid
    folder.mkdir()
    source = np.asarray(Image.open(ROOT / frame["image"]).convert("RGB"))
    ids = np.asarray(Image.open(ROOT / frame["reference"]))
    valid = ids != 65535
    assert source.shape == (1920, 1080, 3) and ids.shape == (1920, 1080)
    boxes = result.boxes.data.cpu().numpy() if result.boxes is not None else np.zeros((0, 6))
    masks = result.masks.data.cpu().numpy().astype(bool) if result.masks is not None else np.zeros((0, *ids.shape), bool)
    assert len(boxes) == len(masks)
    chair_indices = [index for index, box in enumerate(boxes) if int(box[5]) == 821]
    candidate_rows = []
    overlay = source.copy()
    for index, (box, mask) in enumerate(zip(boxes, masks)):
        path = folder / f"prediction_{index:02d}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(path)
        color = np.array((40, 200, 255) if int(box[5]) == 821 else (255, 90, 155))
        overlay[mask] = (.55 * overlay[mask] + .45 * color).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color.tolist(), 2)
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color.tolist(), 2)
        cv2.putText(overlay, f"#{index} {int(box[5])} {box[4]:.2f}", (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, color.tolist(), 2, cv2.LINE_AA)
        candidate_rows.append({"index": index, "native_class_id": int(box[5]), "score": float(box[4]),
                               "xyxy_original": [float(x) for x in box[:4]], "mask_pixels": int(mask.sum()),
                               "mask_path": str(path.relative_to(ROOT)).replace("\\", "/"),
                               "mask_sha256": sha(path), "valid_pixels": int((mask & valid).sum())})
    Image.fromarray(overlay).save(folder / "all_candidates_overlay.png")
    gt = [(ids == i) for i in (1, 2, 3)]
    iou = np.zeros((len(chair_indices), 3), float)
    inter = np.zeros((len(chair_indices), 3), int)
    coverage = np.zeros((len(chair_indices), 3), float)
    for row_index, pred_index in enumerate(chair_indices):
        mask = masks[pred_index] & valid
        for target_index, target in enumerate(gt):
            n = int((mask & target).sum())
            union = int((mask | target).sum())
            inter[row_index, target_index] = n
            iou[row_index, target_index] = n / union if union else 0
            coverage[row_index, target_index] = n / int(target.sum())
    pairs = [(-iou[row, col], row, col) for row in range(len(chair_indices)) for col in range(3) if iou[row, col] >= .5]
    used_candidate, used_gt, matched = set(), set(), []
    for neg, row, col in sorted(pairs):
        if row not in used_candidate and col not in used_gt:
            matched.append({"candidate_index": chair_indices[row], "instance_id": col + 1, "IoU": -neg})
            used_candidate.add(row)
            used_gt.add(col)
    duplicates = []
    for col in range(3):
        competing = [chair_indices[row] for row in range(len(chair_indices)) if coverage[row, col] >= .10]
        if len(competing) >= 2:
            duplicates.append({"instance_id": col + 1, "candidate_indices": competing,
                               "other_chair_coverage_by_candidate":
                               {str(chair_indices[row]): [float(x) for x in coverage[row]] for row in range(len(chair_indices)) if chair_indices[row] in competing}})
    annotation = json.loads((ROOT / frame["annotation"]).read_text(encoding="utf-8"))
    legs = {}
    for number in (1, 2, 3):
        leg_mask = np.zeros(ids.shape, bool)
        for region in annotation["regions"]:
            if region["class_id"] != 10 or "_leg_" not in region["id"]:
                continue
            if any(region["id"].startswith(prefix) and group_id == number for prefix, group_id in GROUPS[sid].items()):
                leg_mask |= region_mask(region, (ids.shape[1], ids.shape[0]))
        leg_mask &= ids == number
        Image.fromarray(leg_mask.astype(np.uint8) * 255).save(folder / f"leg_reference_{number}.png")
        denom = int(leg_mask.sum())
        match = next((row for row in matched if row["instance_id"] == number), None)
        matched_covered = int((masks[match["candidate_index"]] & leg_mask).sum()) if match else None
        any_covered = int((np.any(masks[chair_indices], axis=0) & leg_mask).sum()) if chair_indices else 0
        legs[str(number)] = {"reference_pixels": denom, "matched_candidate_index": match["candidate_index"] if match else None,
                             "matched_covered": matched_covered, "any_chair_covered": any_covered,
                             "matched_below_half": matched_covered < denom / 2 if match and denom else None}
    unmatched = [chair_indices[row] for row in range(len(chair_indices)) if row not in used_candidate]
    review = Image.new("RGB", (1080, 1020), (25, 30, 35))
    reference = Image.open(ROOT / "results/perception_v1_recognition/C18_C19_instances" / sid / "overlay.png").convert("RGB")
    review.paste(reference.resize((540, 960)), (0, 60))
    review.paste(Image.fromarray(overlay).resize((540, 960)), (540, 60))
    pen = ImageDraw.Draw(review)
    pen.text((15, 15), f"{sid}  左：派生三椅局部参考", font=FONT, fill="white")
    pen.text((555, 15), "右：PF全部当前候选", font=FONT, fill="white")
    review.save(folder / "reference_vs_PF.jpg", quality=93)
    return {"id": sid, "predictions": candidate_rows, "chair_candidate_indices": chair_indices,
            "GT_visible_pixels": {str(i): int(target.sum()) for i, target in enumerate(gt, 1)},
            "valid_pixels": int(valid.sum()), "ignored_pixels": int((~valid).sum()),
            "IoU_matrix": iou.tolist(), "intersection_matrix": inter.tolist(),
            "coverage_matrix": coverage.tolist(), "matched": matched,
            "unmatched_instance_ids": [i for i in (1, 2, 3) if i - 1 not in used_gt],
            "unmatched_chair_candidate_indices_within_valid": [i for i in unmatched if candidate_rows[i]["valid_pixels"] > 0],
            "duplicates_10pct": duplicates, "leg_coverage": legs,
            "predictor_speed_ms": result.speed,
            "limit": "只评局部已标区域；ignore内候选不当误报，实例参考为助手派生"}


def main():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    previous = json.loads((ROOT / "results/perception_v1_recognition/C18_C19_pf_diagnostic/result.json").read_text(encoding="utf-8"))
    if previous["counters"]["image_forwards"] != 0 or previous["completed"]:
        raise RuntimeError("上次并非零前向，拒绝恢复")
    if not RECOVERY.is_file():
        raise FileNotFoundError("缺少冻结恢复合同")
    check(WEIGHT, contract["model"]["sha256"])
    for row in contract["inputs"]:
        for label in ("image", "reference", "annotation"):
            check(ROOT / row[label], row[f"{label}_sha256"])
    if OUT.exists():
        raise RuntimeError("固定诊断目录已存在，拒绝覆盖或重复前向")
    OUT.mkdir(parents=True)
    (OUT / "run_lock.json").write_text(json.dumps({"contract_sha256": sha(CONTRACT), "recovery_sha256": sha(RECOVERY),
                                               "runner_sha256": sha(Path(__file__))}, indent=2), encoding="utf-8")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"))
    attempts = []
    def deny_network(*args, **kwargs):
        attempts.append("socket_operation")
        raise PermissionError("固定开发诊断禁止网络")
    for method in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, method, deny_network)
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    sys.addaudithook(lambda event, args: deny_network() if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"} else None)

    import torch
    from ultralytics import YOLOE
    from ultralytics.nn.tasks import BaseModel, YOLOEModel
    from ultralytics.nn.autobackend import AutoBackend
    counters = {"setup_forwards": 0, "image_forwards": 0, "text_calls": 0, "jit_load_calls": 0, "warmup_suppressed": 0}
    phase = ["setup"]
    original_forward = BaseModel.forward
    def counted(self, *args, **kwargs):
        key = f"{phase[0]}_forwards"
        counters[key] += 1
        if counters["setup_forwards"] > 0 or counters["image_forwards"] > 2:
            raise RuntimeError("超过两图前向预算")
        return original_forward(self, *args, **kwargs)
    BaseModel.forward = counted
    def deny_text(*args, **kwargs):
        counters["text_calls"] += 1
        raise RuntimeError("禁止文本编码")
    YOLOEModel.get_text_pe = deny_text
    def deny_jit(*args, **kwargs):
        counters["jit_load_calls"] += 1
        raise RuntimeError("禁止TorchScript文本模型")
    torch.jit.load = deny_jit
    def no_warmup(*args, **kwargs):
        counters["warmup_suppressed"] += 1
    AutoBackend.warmup = no_warmup
    result = {"completed": False, "contract_sha256": sha(CONTRACT), "recovery_sha256": sha(RECOVERY),
              "weight_sha256": sha(WEIGHT),
              "training_steps": 0, "frames": []}
    try:
        model = YOLOE(str(WEIGHT))
        assert model.model.names[821] == "chair" and model.model.end2end is False
        assert counters["setup_forwards"] == 0
        params = {key: value for key, value in contract["parameters"].items() if key != "automatic_warmup"}
        phase[0] = "image"
        for index, row in enumerate(contract["inputs"]):
            start = time.perf_counter()
            prediction = model.predict(str(ROOT / row["image"]), **params)[0]
            wall_ms = (time.perf_counter() - start) * 1000
            assert counters["image_forwards"] == index + 1
            info = evaluate(row, prediction)
            info["wall_ms_including_decode_and_postprocess"] = wall_ms
            result["frames"].append(info)
        result["completed"] = True
    finally:
        result["counters"] = counters
        result["network_attempts"] = attempts
        result["scope"] = "C18/C19同组开发局部实例参考，非独立泛化、整图误报、NX或通行验收"
        (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": result["completed"], "counters": counters,
                      "frames": [{"id": f["id"], "candidate_count": len(f["predictions"]),
                                  "chair_count": len(f["chair_candidate_indices"]),
                                  "matched": f["matched"], "missed": f["unmatched_instance_ids"],
                                  "duplicates": f["duplicates_10pct"], "legs": f["leg_coverage"]}
                                 for f in result["frames"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

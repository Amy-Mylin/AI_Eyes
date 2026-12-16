"""pilot-v0.2十类开发诊断：只读已保存预测，不运行模型，不改旧SANPO指标。"""
import argparse
import copy
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from training_gate_v1 import ROOT, PILOT_NAMES, read, save, sha, content_hash, taxonomy

OUT = ROOT / "results/semantic10_metrics_v1"
RUN = ROOT / "results/semantic10_smoke_v1/run.json"
TRUTH_BINDING = ROOT / "results/semantic10_smoke_v1/admission_at_start.json"


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def schema_signature(schema):
    if not isinstance(schema, dict):
        raise ValueError("missing_schema")
    classes = schema.get("classes", [])
    expected = list(enumerate(PILOT_NAMES))
    actual = [(x.get("id"), x.get("name")) for x in classes]
    if (schema.get("version") != "pilot-v0.2" or schema.get("ignore_id") != 255
            or schema.get("allowed_values") != list(range(10)) + [255] or actual != expected):
        raise ValueError("incompatible_schema")
    return {"version": "pilot-v0.2", "id_name": dict(expected), "ignore_id": 255}


def validate_model_metadata(metadata, expected_schema):
    schema_signature(metadata.get("schema"))
    schema_signature(expected_schema)
    if metadata["schema"] != expected_schema:
        raise ValueError("model_truth_schema_mismatch")
    if metadata.get("artifact_role") != "engineering_debug_only":
        raise ValueError("model_role_not_trained_debug")
    if metadata.get("trained_optimizer_steps") != 8 or metadata.get("formal_training_completed") is not False:
        raise ValueError("model_training_provenance_mismatch")
    if metadata.get("nc", 10) != 10:
        raise ValueError("model_channel_count_mismatch")
    if "state_dict" in metadata:
        heads = ("model.17.classifier.1.weight", "model.17.classifier.1.bias",
                 "model.17.aux_head.1.weight", "model.17.aux_head.1.bias")
        if any(key not in metadata["state_dict"] or metadata["state_dict"][key].shape[0] != 10 for key in heads):
            raise ValueError("checkpoint_actual_head_channels_mismatch")
    names = metadata.get("names", {})
    if not isinstance(names, dict) or len(names) != 10:
        raise ValueError("model_class_names_missing")
    if any(names.get(k, names.get(str(k))) != name for k, name in enumerate(PILOT_NAMES)):
        raise ValueError("model_class_names_mismatch")


def validate_human_truth(annotation, mask_sha256, approval):
    review = annotation.get("human_review", {})
    digest = content_hash(annotation)
    if (annotation.get("is_human_ground_truth") is not True or review.get("status") != "approved"
            or not review.get("reviewer") or not review.get("reviewed_at")
            or review.get("approved_content_sha256") != digest):
        raise ValueError("human_truth_pending_or_changed")
    samples = [s for s in approval.get("samples", []) if s.get("id") == annotation["sample_id"]]
    if (approval.get("event") != "explicit_user_approval" or not approval.get("reviewer")
            or not approval.get("scope") or len(samples) != 1
            or samples[0].get("approved_content_sha256") != digest
            or samples[0].get("mask_sha256_at_approval") != mask_sha256):
        raise ValueError("human_approval_evidence_mismatch")


def validate_arrays(truth, prediction):
    if truth.ndim != 2 or prediction.ndim != 2 or truth.shape != prediction.shape:
        raise ValueError("prediction_truth_dimension_mismatch")
    if truth.dtype != np.uint8 or prediction.dtype != np.uint8:
        raise ValueError("mask_must_be_uint8")
    if set(np.unique(truth)) - set(list(range(10)) + [255]):
        raise ValueError("invalid_truth_ids")
    if set(np.unique(prediction)) - set(range(10)):
        raise ValueError("invalid_prediction_ids")
    if not np.any(truth != 255):
        raise ValueError("all_ignore_truth")


def summarize_confusion(confusion):
    cm = np.asarray(confusion, dtype=np.int64)
    if cm.shape != (10, 10) or np.any(cm < 0):
        raise ValueError("invalid_confusion_matrix")
    rows = []
    for k, name in enumerate(PILOT_NAMES):
        gt, pred, tp = int(cm[k].sum()), int(cm[:, k].sum()), int(cm[k, k])
        fp, fn = pred - tp, gt - tp
        union = tp + fp + fn
        rows.append({"id": k, "name": name, "gt_support": gt, "pred_support": pred,
                     "tp": tp, "fp": fp, "fn": fn, "union": union,
                     "precision": ratio(tp, pred), "recall": ratio(tp, gt), "iou": ratio(tp, union),
                     "as_ground_pixels": int(cm[k, 0]), "as_ground_rate": ratio(int(cm[k, 0]), gt)})
    average_ids = [r["id"] for r in rows if r["union"] > 0]
    risk_ids = [3, 4, 5, 6, 7, 8]
    risk_pixels = int(cm[risk_ids, :].sum())
    road_pixels = int(cm[1].sum())
    return {"confusion_matrix_gt_rows_pred_columns": cm.tolist(), "valid_pixels": int(cm.sum()), "classes": rows,
            "miou": float(np.mean([rows[i]["iou"] for i in average_ids])) if average_ids else None,
            "miou_included_ids": average_ids, "gt_absent_ids": [r["id"] for r in rows if r["gt_support"] == 0],
            "ground0": {"tp": rows[0]["tp"], "gt_pixels": rows[0]["gt_support"], "pred_pixels": rows[0]["pred_support"],
                        "precision": rows[0]["precision"], "recall": rows[0]["recall"]},
            "road1_as_ground": {"target_pixels": road_pixels, "as_ground_pixels": int(cm[1, 0]),
                                "rate": ratio(int(cm[1, 0]), road_pixels)},
            "risk_as_ground": {"class_ids": risk_ids, "target_pixels": risk_pixels,
                               "as_ground_pixels": int(cm[risk_ids, 0].sum()),
                               "rate": ratio(int(cm[risk_ids, 0].sum()), risk_pixels),
                               "meaning": "语义风险候选像素误分地面；不是几何碰撞率、真实高度或通行结论"}}


def boundary(mask, valid):
    # 与旧评测同样使用四邻域两侧边界；不导入旧SANPO映射或改变其实现。
    edge = np.zeros(mask.shape, dtype=bool)
    diff_y = (mask[1:] != mask[:-1]) & valid[1:] & valid[:-1]
    diff_x = (mask[:, 1:] != mask[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    edge[1:] |= diff_y
    edge[:-1] |= diff_y
    edge[:, 1:] |= diff_x
    edge[:, :-1] |= diff_x
    return edge & valid


def boundary_counts(truth, prediction):
    yy, xx = np.ogrid[-3:4, -3:4]
    kernel = ((xx * xx + yy * yy) <= 9).astype(np.uint8)
    valid = truth != 255
    safe = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0).astype(bool)
    bt, bp = boundary(truth, safe), boundary(prediction, safe)
    dt = cv2.dilate(bt.astype(np.uint8), kernel).astype(bool)
    dp = cv2.dilate(bp.astype(np.uint8), kernel).astype(bool)
    return {"pred_boundary_pixels": int(bp.sum()), "gt_boundary_pixels": int(bt.sum()),
            "matched_pred_boundary_pixels": int((bp & dt).sum()),
            "matched_gt_boundary_pixels": int((bt & dp).sum()), "safe_valid_pixels": int(safe.sum())}


def summarize_boundary(counts):
    npred, ngt = counts["pred_boundary_pixels"], counts["gt_boundary_pixels"]
    precision = ratio(counts["matched_pred_boundary_pixels"], npred)
    recall = ratio(counts["matched_gt_boundary_pixels"], ngt)
    if not npred and not ngt:
        f1 = None
    elif not precision or not recall:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {**counts, "precision": precision, "recall": recall, "f1": f1,
            "tolerance": {"radius": 3, "unit": "annotation_working_image_pixels", "distance": "Euclidean",
                          "ignore_guard": "valid按同一半径3圆盘腐蚀，图边界外视为无效"},
            "meaning": "类别无关语义边界；不是高分辨率摄影源文件的3px，也不替代类别IoU"}


def region_mask(region, wh):
    w, h = wh
    def points(polygon):
        if len(polygon) < 3 or any(len(p) != 2 or not all(0 <= v <= 1000 for v in p) for p in polygon):
            raise ValueError("invalid_normalized_polygon")
        return [(round(x / 1000 * (w - 1)), round(y / 1000 * (h - 1))) for x, y in polygon]
    image = Image.new("L", wh, 0)
    draw = ImageDraw.Draw(image)
    draw.polygon(points(region["points"]), fill=1)
    for hole in region.get("holes", []):
        draw.polygon(points(hole), fill=0)
    return np.asarray(image).astype(bool)


def rasterize_owner(annotation, wh):
    owner = np.full((wh[1], wh[0]), -1, dtype=np.int32)
    truth = np.full(owner.shape, 255, dtype=np.uint8)
    ids = [r["id"] for r in annotation["regions"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate_region_id")
    for k, region in enumerate(annotation["regions"]):
        pixels = region_mask(region, wh)
        if region["class_id"] not in list(range(10)) + [255]:
            raise ValueError("invalid_region_class")
        owner[pixels] = k
        truth[pixels] = region["class_id"]
    return truth, owner, ids


def roi_counts(target, expected_pass, truth, prediction):
    total = int(target.sum())
    exact = int((target & (prediction == truth)).sum())
    covered = int((target & expected_pass).sum())
    ground = int((target & (prediction == 0)).sum())
    return {"target_pixels": total, "exact_class_correct_pixels": exact, "exact_class_recall": ratio(exact, total),
            "expected_set_correct_pixels": covered, "expected_set_coverage": ratio(covered, total),
            "as_ground_pixels": ground, "as_ground": ratio(ground, total)}


def risk_regions(annotation, truth, prediction):
    wh = (truth.shape[1], truth.shape[0])
    raster, owner, ids = rasterize_owner(annotation, wh)
    if not np.array_equal(raster, truth):
        raise ValueError("annotation_raster_does_not_match_approved_mask")
    valid = truth != 255
    all_target = np.zeros_like(valid)
    risk_target = np.zeros_like(valid)
    # 对重叠ROI，集合命中须满足该像素涉及的所有ROI预期，避免并集放宽类别。
    all_coverage = np.ones_like(valid)
    risk_coverage = np.ones_like(valid)
    rows = []
    risk_ids = [r["id"] for r in annotation["risk_regions"]]
    if len(risk_ids) != len(set(risk_ids)):
        raise ValueError("duplicate_risk_region_id")
    for region in annotation["risk_regions"]:
        expected = region.get("expected_class_ids", [])
        selected_ids = region.get("region_ids", [])
        if not expected or not selected_ids or set(selected_ids) - set(ids) or set(expected) - set(range(10)):
            raise ValueError("incomplete_risk_region_scope")
        roi = region_mask(region, wh)
        selected = [ids.index(key) for key in selected_ids]
        selected_original = np.zeros_like(valid)
        for k in selected:
            selected_original |= region_mask(annotation["regions"][k], wh)
        selected_owner = np.isin(owner, selected)
        target = roi & selected_owner & np.isin(truth, expected) & valid
        expected_pass = np.isin(prediction, expected)
        rows.append({"id": region["id"], "risk_type": region.get("risk_type"), "region_ids": selected_ids,
                     "expected_class_ids": expected, "roi_pixels": int(roi.sum()),
                     "ignore_pixels": int((roi & ~valid).sum()),
                     "selected_original_pixels_in_roi": int((roi & selected_original).sum()),
                     "occluded_selected_pixels": int((roi & selected_original & ~selected_owner).sum()),
                     "owned_but_wrong_gt_class_pixels": int((roi & selected_owner & valid & ~np.isin(truth, expected)).sum()),
                     **roi_counts(target, expected_pass, truth, prediction), "instance_count": None, "miss_rate": None})
        all_target |= target
        all_coverage &= ~target | expected_pass
        if 0 not in expected:
            risk_target |= target
            risk_coverage &= ~target | expected_pass
    return {"records": rows, "roi_record_count": len(rows), "instance_count": None, "miss_rate": None,
            "instance_limitation": "未冻结单对象范围和漏检阈值；ROI数量不当作实例数量",
            "target_definition": "final owner属于region_ids AND ROI AND GT属于expected_class_ids AND GT!=255",
            "occluded_definition": "所选原始区域在ROI内但最终owner不再属于所选region_ids；包括后写ignore遮挡",
            "all_roi_pixel_union": roi_counts(all_target, all_coverage, truth, prediction),
            "risk_roi_pixel_union_excluding_ground_targets": roi_counts(risk_target, risk_coverage, truth, prediction),
            "union_policy": "每张图像素并集去重；expected_set_coverage在重叠像素满足所有涉及ROI的预期集合",
            "owner_map_sha256": hashlib.sha256(owner.tobytes()).hexdigest(), "owner_id_order": ids}


def evaluate_arrays(truth, prediction, annotation=None):
    validate_arrays(truth, prediction)
    valid = truth != 255
    flat = truth[valid].astype(np.int64) * 10 + prediction[valid].astype(np.int64)
    cm = np.bincount(flat, minlength=100).reshape(10, 10)
    result = {"total_pixels": int(truth.size), "ignore_pixels": int((~valid).sum()),
              **summarize_confusion(cm), "boundary": summarize_boundary(boundary_counts(truth, prediction))}
    if annotation is not None:
        result["roi"] = risk_regions(annotation, truth, prediction)
    return result


def checked_bound_file(root, item, role):
    record = item["files"][role]
    path = Path(record["path"])
    path = path if path.is_absolute() else root / path
    if not path.resolve().is_relative_to(root.resolve()) or sha(path) != record["sha256"]:
        raise ValueError("bound_file_changed:" + role)
    return path


def validate_prediction_record(item, record, binding, root=ROOT):
    if item["id"] != record.get("id") or binding["id"] != item["id"]:
        raise ValueError("prediction_sample_id_mismatch")
    for role in ("image", "mask", "annotation", "schema", "source", "provenance"):
        checked_bound_file(root, binding, role)
    # 同时核run中当时采用的图像等摘要，防把别的图的PNG配到当前GT。
    if item["files"] != binding["files"]:
        raise ValueError("run_and_admission_binding_mismatch")
    png = Path(record["png"])
    png = png if png.is_absolute() else root / png
    if not png.resolve().is_relative_to(root.resolve()) or sha(png) != record.get("png_sha256"):
        raise ValueError("prediction_png_changed")
    with Image.open(png) as im:
        if im.mode != "L" or list(im.size) != record.get("png_wh"):
            raise ValueError("prediction_png_metadata_mismatch")
        prediction = np.asarray(im).copy()
    with Image.open(checked_bound_file(root, binding, "image")) as im:
        if im.size != (prediction.shape[1], prediction.shape[0]):
            raise ValueError("prediction_image_dimension_mismatch")
    return prediction, png


def run_saved_diagnostics():
    snapshots = []
    for path in (Path(__file__).resolve(), ROOT / "app/training_gate_v1.py"):
        snapshot = OUT / "sources" / (path.stem + "_" + sha(path)[:16] + ".py")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
        snapshots.append({"path": str(path), "sha256": sha(path), "snapshot": str(snapshot)})
    run = read(RUN)
    admission = read(TRUTH_BINDING)
    if (run.get("artifact_role") != "debug_only_training_smoke" or run.get("optimizer_steps") != 8
            or run.get("completed") is not True or run.get("debug_validation_ids") != ["X01", "X14"]
            or run.get("final_test_ids") != []):
        raise ValueError("unsupported_run_scope")
    model = Path(run["weights"]["path"])
    if not model.resolve().is_relative_to(ROOT.resolve()) or sha(model) != run["weights"]["sha256"]:
        raise ValueError("model_binding_changed")
    # 只读取受信任本地调试checkpoint元数据；没有构造模型、forward或梯度。
    import torch
    metadata = torch.load(model, map_location="cpu", weights_only=False)
    records = run["validation"]["samples"]
    if [x["id"] for x in records] != ["X01", "X14"]:
        raise ValueError("prediction_record_scope_mismatch")
    samples, manifest_rows = [], []
    for record in records:
        sid = record["id"]
        matched = [x for x in admission["items"] if x["id"] == sid]
        if len(matched) != 1:
            raise ValueError("ambiguous_truth_binding")
        binding = matched[0]
        if binding["split"] != "val" or not binding["human_review_current"]:
            raise ValueError("truth_not_reviewed_development_validation")
        item = {"id": sid, "files": run["source_files"][sid]}
        prediction, png = validate_prediction_record(item, record, binding)
        schema_path = checked_bound_file(ROOT, binding, "schema")
        schema = taxonomy(read(schema_path))
        validate_model_metadata(metadata, schema)
        ann_path = checked_bound_file(ROOT, binding, "annotation")
        mask_path = checked_bound_file(ROOT, binding, "mask")
        annotation = read(ann_path)
        approval_info = binding["approval"]
        approval_path = ROOT / approval_info["path"]
        if sha(approval_path) != approval_info["sha256"]:
            raise ValueError("human_approval_record_changed")
        approval = read(approval_path)
        validate_human_truth(annotation, sha(mask_path), approval)
        with Image.open(mask_path) as im:
            if im.mode != "L":
                raise ValueError("truth_mask_encoding_mismatch")
            truth = np.asarray(im).copy()
        if annotation["sample_id"] != sid:
            raise ValueError("annotation_sample_id_mismatch")
        value = evaluate_arrays(truth, prediction, annotation)
        samples.append({"id": sid, **value})
        manifest_rows.append({"id": sid, "image": binding["files"]["image"], "prediction_png": {
            "path": str(png), "sha256": sha(png), "wh": [prediction.shape[1], prediction.shape[0]], "mode": "L"},
            "mask": binding["files"]["mask"], "annotation": binding["files"]["annotation"],
            "approved_content_sha256": content_hash(annotation), "approval": approval_info,
            "schema_file": {"path": str(schema_path), "sha256": sha(schema_path)}, "schema": schema_signature(schema)})
    total_cm = np.sum([s["confusion_matrix_gt_rows_pred_columns"] for s in samples], axis=0)
    boundary_keys = ("pred_boundary_pixels", "gt_boundary_pixels", "matched_pred_boundary_pixels",
                     "matched_gt_boundary_pixels", "safe_valid_pixels")
    counts = {k: sum(s["boundary"][k] for s in samples) for k in boundary_keys}
    roi_unions = {}
    for name in ("all_roi_pixel_union", "risk_roi_pixel_union_excluding_ground_targets"):
        summed = {k: sum(s["roi"][name][k] for s in samples) for k in (
            "target_pixels", "exact_class_correct_pixels", "expected_set_correct_pixels", "as_ground_pixels")}
        total = summed["target_pixels"]
        roi_unions[name] = {**summed, "exact_class_recall": ratio(summed["exact_class_correct_pixels"], total),
                           "expected_set_coverage": ratio(summed["expected_set_correct_pixels"], total),
                           "as_ground": ratio(summed["as_ground_pixels"], total)}
    result = {"scope": "8步开发诊断：仅X01/X14既有保存预测，不能解释为全项目准确率",
              "model_role": "engineering_debug_only", "model_forward_calls": 0, "optimizer_steps": 0,
              "independent_test_images": 0, "samples": samples,
              "aggregate": {**summarize_confusion(total_cm), "boundary": summarize_boundary(counts),
                            "total_pixels": sum(s["total_pixels"] for s in samples),
                            "ignore_pixels": sum(s["ignore_pixels"] for s in samples), "roi_unions": roi_unions,
                            "roi_record_count": sum(s["roi"]["roi_record_count"] for s in samples),
                            "instance_count": None, "miss_rate": None},
              "untested": ["其余8张训练图预测", "校园人工真值", "正式独立测试", "几何碰撞/通行", "摄影源文件尺寸3px边界"]}
    save(OUT / "diagnostics.json", result)
    save(OUT / "input_manifest.json", {"run": {"path": str(RUN), "sha256": sha(RUN)},
         "admission": {"path": str(TRUTH_BINDING), "sha256": sha(TRUTH_BINDING)},
         "model": {"path": str(model), "sha256": sha(model), "model_role": "engineering_debug_only",
                   "trained_optimizer_steps": metadata["trained_optimizer_steps"], "schema": schema_signature(metadata["schema"]),
                   "actual_head_shapes": {k: list(v.shape) for k, v in metadata["state_dict"].items()
                                          if "classifier.1." in k or "aux_head.1." in k}},
         "evaluator_sources": snapshots, "samples": manifest_rows})
    return result


def self_test():
    tests = []
    def expect(name, observed, expected, denominator=None):
        tests.append({"case": name, "observed": observed, "expected": expected,
                      "hand_count": denominator, "pass": observed == expected})
    def rejects(name, action, expected):
        try:
            action()
            code = "accepted"
        except ValueError as exc:
            code = str(exc)
        expect(name, code, expected)

    truth = np.array([[0, 1, 3, 255], [5, 8, 0, 255]], dtype=np.uint8)
    perfect = truth.copy()
    perfect[truth == 255] = 9
    value = evaluate_arrays(truth, perfect)
    expect("perfect_prediction", [value["valid_pixels"], value["miou"], value["ground0"]["precision"], value["ground0"]["recall"]],
           [6, 1.0, 1.0, 1.0], "6 valid; class0=2; classes1/3/5/8=1 each; ignore=2")
    changed = perfect.copy()
    changed[truth == 255] = 0
    other = evaluate_arrays(truth, changed)
    expect("ignore_prediction_change_invariant", other, value, "ignore 2 excluded from CM/ROI/boundary safe mask")
    rejects("all_ignore_rejected", lambda: evaluate_arrays(np.full((2, 2), 255, np.uint8), np.zeros((2, 2), np.uint8)), "all_ignore_truth")
    gt = np.array([[0, 1]], np.uint8)
    pred = np.array([[2, 1]], np.uint8)
    v = evaluate_arrays(gt, pred)
    c = v["classes"][2]
    expect("absent_gt_with_false_positive_iou_zero", [c["gt_support"], c["pred_support"], c["fp"], c["union"], c["recall"], c["iou"]],
           [0, 1, 1, 1, None, 0.0], "GT2=0; pred2=1; union=1")
    expect("miou_union_filter_and_absent_union_null", [v["miou_included_ids"], v["miou"], v["classes"][9]["iou"]],
           [[0, 1, 2], 1 / 3, None], "IoU0=0/1; IoU1=1/1; IoU2=0/1; absent9 union0 excluded")
    expect("no_predicted_ground", [v["ground0"]["precision"], v["ground0"]["recall"]], [None, 0.0], "pred0=0; GT0=1; TP0=0")
    collapsed = evaluate_arrays(truth, np.full(truth.shape, 5, np.uint8))
    expect("all_obstacle_collapse_not_perfect", [collapsed["miou"], collapsed["ground0"]["recall"]], [1 / 30, 0.0], "IoU5=1/6; 5 GT/pred union classes; mIoU=1/30")
    schema = {"version": "pilot-v0.2", "ignore_id": 255, "allowed_values": list(range(10)) + [255],
              "classes": [{"id": i, "name": name} for i, name in enumerate(PILOT_NAMES)]}
    metadata = {"schema": schema, "artifact_role": "engineering_debug_only", "trained_optimizer_steps": 8,
                "formal_training_completed": False, "names": dict(enumerate(PILOT_NAMES))}
    validate_model_metadata(metadata, schema)
    expect("correct_ten_class_metadata_accepted", True, True)
    bad = copy.deepcopy(metadata)
    bad["schema"]["version"] = "Cityscapes19"
    rejects("nineteen_schema_even_if_pixels_below_ten", lambda: validate_model_metadata(bad, schema), "incompatible_schema")
    bad_channels = dict(metadata, nc=19)
    rejects("nineteen_channels_with_ten_class_png_rejected", lambda: validate_model_metadata(bad_channels, schema), "model_channel_count_mismatch")
    bad_state = dict(metadata, state_dict={"model.17.classifier.1.weight": np.zeros((19, 1, 1, 1))})
    rejects("nineteen_actual_head_despite_ten_class_metadata", lambda: validate_model_metadata(bad_state, schema), "checkpoint_actual_head_channels_mismatch")
    bad_role = copy.deepcopy(metadata)
    bad_role["artifact_role"] = "untrained_10class_interface_probe"
    rejects("untrained_probe_rejected", lambda: validate_model_metadata(bad_role, schema), "model_role_not_trained_debug")
    no_schema = dict(metadata)
    no_schema.pop("schema")
    rejects("missing_schema_rejected", lambda: validate_model_metadata(no_schema, schema), "missing_schema")
    rejects("wrong_dimensions", lambda: evaluate_arrays(truth, np.zeros((3, 3), np.uint8)), "prediction_truth_dimension_mismatch")

    def rect(x1, y1, x2, y2, w=5, h=5):
        return [[x1 * 1000 / (w - 1), y1 * 1000 / (h - 1)], [x2 * 1000 / (w - 1), y1 * 1000 / (h - 1)],
                [x2 * 1000 / (w - 1), y2 * 1000 / (h - 1)], [x1 * 1000 / (w - 1), y2 * 1000 / (h - 1)]]
    annotation = {"sample_id": "FIXTURE", "schema_version": "pilot-v0.2", "coordinate_system": "fixture_normalized",
                  "regions": [{"id": "background", "class_id": 0, "points": rect(0, 0, 4, 4)},
                              {"id": "original", "class_id": 5, "points": rect(0, 0, 4, 4), "holes": [rect(2, 2, 2, 2)]},
                              {"id": "later_same_class", "class_id": 5, "points": rect(3, 0, 4, 4)}],
                  "risk_regions": [{"id": "selected_object_roi", "expected_class_ids": [5], "region_ids": ["original"], "points": rect(0, 0, 4, 4)}]}
    gt, _, _ = rasterize_owner(annotation, (5, 5))
    v = evaluate_arrays(gt, gt.copy(), annotation)
    row = v["roi"]["records"][0]
    expect("hole_preserves_background_owner", [int(gt[2, 2]), int((gt == 0).sum())], [0, 1], "5x5=25; 1 hole background")
    expect("later_same_class_owner_excluded", [row["target_pixels"], row["occluded_selected_pixels"], row["exact_class_recall"]],
           [14, 10, 1.0], "selected original=24; later same-class cols3/4=10; final selected=14; hole=1 excluded")
    annotation["risk_regions"].append(dict(annotation["risk_regions"][0], id="overlap_roi"))
    v = evaluate_arrays(gt, gt.copy(), annotation)
    expect("overlapping_roi_union_deduplicates", [sum(r["target_pixels"] for r in v["roi"]["records"]), v["roi"]["all_roi_pixel_union"]["target_pixels"]],
           [28, 14], "two identical ROI targets14 each; union14")
    a = {"regions": [{"id": "static", "class_id": 5, "points": rect(0, 0, 1, 4)},
                      {"id": "plant", "class_id": 8, "points": rect(2, 0, 4, 4)}],
         "risk_regions": [{"id": "mixed", "expected_class_ids": [5, 8], "region_ids": ["static", "plant"], "points": rect(0, 0, 4, 4)}]}
    gt, _, _ = rasterize_owner(a, (5, 5))
    swapped = np.where(gt == 5, 8, 5).astype(np.uint8)
    v = evaluate_arrays(gt, swapped, a)["roi"]["records"][0]
    expect("expected_set_does_not_replace_exact_class", [v["target_pixels"], v["exact_class_recall"], v["expected_set_coverage"]],
           [25, 0.0, 1.0], "GT5=10/GT8=15; all swapped; exact0/25; expected set25/25")
    pending = copy.deepcopy(annotation)
    pending.update(is_human_ground_truth=False, human_review={"status": "pending"})
    rejects("campus_pending_human_truth_rejected", lambda: validate_human_truth(pending, "fixture", {}), "human_truth_pending_or_changed")
    real_ann = read(ROOT / "data/xiamen_annotation_pilot_v1/annotations/X01.json")
    real_proof = read(ROOT / "results/xiamen_annotation_pilot_v1/human_review_first_four.json")
    modified_ann = copy.deepcopy(real_ann)
    modified_ann["regions"][0]["class_id"] = 5
    rejects("real_approved_content_edit_rejected", lambda: validate_human_truth(modified_ann, "fixture", real_proof), "human_truth_pending_or_changed")
    rejects("real_approved_mask_edit_rejected", lambda: validate_human_truth(real_ann, "0" * 64, real_proof), "human_approval_evidence_mismatch")
    campus_ann = read(ROOT / "data/campus_annotation_pilot_v1/annotations/C01.json")
    rejects("real_campus_pending_rejected", lambda: validate_human_truth(campus_ann, "fixture", {}), "human_truth_pending_or_changed")
    # 临时文件只验证文件/图像绑定，不伪造人审记录，也不落真实数据目录。
    with tempfile.TemporaryDirectory(prefix="semantic10_metrics_") as temp:
        root = Path(temp)
        for name in ("image", "mask", "annotation", "schema", "source", "provenance"):
            if name in {"image", "mask", "source"}:
                Image.fromarray(np.zeros((5, 5, 3), np.uint8) if name != "mask" else np.zeros((5, 5), np.uint8)).save(root / (name + ".png"))
            else:
                save(root / (name + ".json"), {})
        files = {role: {"path": str(next(root.glob(role + ".*"))), "sha256": sha(next(root.glob(role + ".*")))}
                 for role in ("image", "mask", "annotation", "schema", "source", "provenance")}
        pred_path = root / "pred.png"
        Image.fromarray(np.zeros((5, 5), np.uint8)).save(pred_path)
        item, binding = {"id": "F", "files": files}, {"id": "F", "files": files}
        record = {"id": "F", "png": str(pred_path), "png_sha256": sha(pred_path), "png_wh": [5, 5]}
        validate_prediction_record(item, record, binding, root)
        rejects("wrong_image_id_rejected", lambda: validate_prediction_record(item, dict(record, id="OTHER"), binding, root), "prediction_sample_id_mismatch")
        changed_binding = copy.deepcopy(binding)
        changed_binding["files"]["image"]["sha256"] = "0" * 64
        rejects("wrong_image_hash_rejected", lambda: validate_prediction_record(item, record, changed_binding, root), "bound_file_changed:image")
    # 边界手算：21x21有效框腐蚀3后15x15；直界两列各15=30，忽略区外不能贡献。
    gt = np.zeros((21, 21), np.uint8)
    gt[:, 10:] = 5
    value = summarize_boundary(boundary_counts(gt, gt.copy()))
    expect("boundary_perfect_hand_counts", [value["safe_valid_pixels"], value["gt_boundary_pixels"], value["pred_boundary_pixels"], value["f1"]],
           [225, 30, 30, 1.0], "valid eroded to15x15=225; boundary columns9/10 times15=30")
    gt[:, :4] = 255
    pred = np.where(gt == 255, 0, gt).astype(np.uint8)
    a = boundary_counts(gt, pred)
    pred[gt == 255] = 9
    expect("boundary_ignore_erosion_invariant", boundary_counts(gt, pred), a, "ignored cols0..3 cannot generate safe boundary")
    return {"all_pass": all(x["pass"] for x in tests), "cases": tests, "real_truth_copied_to_predictions": False,
            "synthetic_truth_copy_only_in_fixtures": True, "model_forward_calls": 0, "temporary_files_removed": True}


def report(result):
    agg = result["aggregate"]
    def fmt(value):
        return "null" if value is None else f"{value:.6f}"
    rows = "\n".join(f'| {r["id"]} {r["name"]} | {r["gt_support"]} | {r["pred_support"]} | {r["tp"]} | {r["fp"]} | {r["fn"]} | {r["union"]} | {fmt(r["recall"])} | {fmt(r["iou"])} |'
                     for r in agg["classes"])
    roi_rows = "\n".join(f'| {s["id"]}/{r["id"]} | {r["target_pixels"]} | {r["ignore_pixels"]} | {r["occluded_selected_pixels"]} | {fmt(r["exact_class_recall"])} | {fmt(r["expected_set_coverage"])} | {fmt(r["as_ground"])} |'
                         for s in result["samples"] for r in s["roi"]["records"])
    text = f"""# 十类8步开发诊断

仅只读本次8步工程调试权重已保存的X01、X14预测PNG，没有运行模型，没有补造其余8张训练图预测。模型角色engineering_debug_only；独立test=0。下列数值不能宣传为全项目准确率、独立泛化、避障或通行效果。

本次两图开发诊断显示类别质量仍弱：mIoU约{agg['miou']*100:.2f}%，道路1误分地面约{agg['road1_as_ground']['rate']*100:.2f}%；X01路沿ROI与X14台阶ROI精确召回均为0。风险候选误分地面比例很低，不代表风险类别已识别正确，仍需同时检查精确类别召回及塌缩。8步检查只证明工程链路可训练，不能据此部署。

## 绑定与拒绝条件

input_manifest.json绑定run.json、checkpoint、图像、预测PNG、GT mask、annotation、人工批准、schema的路径与SHA和尺寸。pilot-v0.2精确10个ID/name必须与checkpoint元数据一致，不能仅因PNG最大值小于10就接受Cityscapes19。未训练probe、缺schema、过期人工批准、校园pending、错图/错尺寸均拒绝。检查真实当前批准内容和批准时mask摘要，未改任何标签、批准或训练历史。

## 全图有效像素

完整标注工作图总像素{agg['total_pixels']}；ignore={agg['ignore_pixels']}；有效GT!=255像素{agg['valid_pixels']}。CM为GT行、pred列。每个c→ground0率分母是该GT类有效像素；道路1单列，风险集合3/4/5/6/7/8汇总仅为语义风险候选，不是几何碰撞。

| ID/类别 | GT | pred | TP | FP | FN | union | recall | IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{rows}

mIoU={agg['miou']}；只对union>0类平均，参与ID={agg['miou_included_ids']}；GT缺类={agg['gt_absent_ids']}。recall仅GT支持0时null；IoU仅union0时null。ground0 precision={agg['ground0']['precision']}，recall={agg['ground0']['recall']}。road1→0={agg['road1_as_ground']}；风险集合→0={agg['risk_as_ground']}。逐类c→0分子/分母及10×10CM见diagnostics.json。

## ROI与最终owner

目标=final owner∈region_ids ∩ ROI ∩ GT∈expected_class_ids ∩ valid。holes不覆盖下层owner；后写同类区域也会替换owner，不能算回原对象。ignore_pixels统计ROI内所有255；occluded_selected_pixels统计所选原区域被其他最终owner覆盖的像素，可能包括后写ignore；二者不是互斥分母。exact按pred==GT；expected_set_coverage单独报告，特别是[5,8]不能互换算exact正确。

| 图/ROI实际id | target | ROI ignore | selected被遮挡 | exact recall | expected coverage | as_ground |
| --- | --- | --- | --- | --- | --- | --- |
{roi_rows}

逐图ROI像素并集去重，再跨图相加；不是逐ROI分母直接相加。所有ROI并集={agg['roi_unions']['all_roi_pixel_union']}。剔除ground目标的风险ROI并集={agg['roi_unions']['risk_roi_pixel_union_excluding_ground_targets']}。重叠处expected_set_coverage要求满足所有相关ROI预期集合。ROI记录数{agg['roi_record_count']}；instance_count=null，miss_rate=null：尚无冻结单对象范围/漏检阈值，不把ROI数量冒充实例数量。

## 边界与验证范围

边界F1={agg['boundary']['f1']}，precision={agg['boundary']['precision']}，recall={agg['boundary']['recall']}。复用既有四邻域两侧边界定义，欧氏圆盘容差3px，valid按同圆盘腐蚀，图边界外无效；分母计数见JSON。参考是完整标注工作图原尺寸，**不是更高分辨率摄影源文件的3px**。类别无关边界吻合不能替代类别IoU。没有新独立样本，也没有完整风险事件/实例漏检/几何评测套件。

复现（工作目录E:/AI_Eyes/Moxing/perception_lab）：

```powershell
.venv/Scripts/python.exe app/semantic10_metrics_v1.py --self-test
.venv/Scripts/python.exe app/semantic10_metrics_v1.py
```

合成手算验收见self_test.json；truth-copy只在合成fixture。真实预测来自原run，未用真值替代。模型/输入/GT绑定失败会抛错停止，不降级为无来源评分。
"""
    (OUT / "十类开发诊断报告.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
        save(OUT / "self_test.json", result)
        print(json.dumps({"all_pass": result["all_pass"], "case_count": len(result["cases"]),
                          "failed": [r["case"] for r in result["cases"] if not r["pass"]]}, ensure_ascii=False))
        return 0 if result["all_pass"] else 1
    result = run_saved_diagnostics()
    report(result)
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in list(OUT.rglob("*")) + [Path(__file__)] if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps({"images": len(result["samples"]), "model_forward_calls": 0,
                      "valid_pixels": result["aggregate"]["valid_pixels"], "miou": result["aggregate"]["miou"],
                      "instance_count": None, "independent_test_images": 0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

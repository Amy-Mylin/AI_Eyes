"""冻结三候选的离线开发评测；默认先核来源和真人批准，已知样本回归单列。"""

import argparse
import copy
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import unquote

import cv2
import numpy as np
from PIL import Image

from e13_preserved_development_v1 import ROOT, BACK, read, save, sha, summarize
from key_structure_audit_v1 import structure_counts
from parent5_fit_probe_v1 import continuous
from semantic13_smoke_v1 import pair

FROZEN = ROOT / "configs/next_development_eval_v1/candidates.json"
FROZEN_SHA = "dd8e6271a3872e0a208f39c08b7d7f506d773445397b7ed992d31305bfc880bf"
RESULTS = ROOT / "results/frozen_development_eval_v1"
KNOWN_FILES = [
    "configs/development_pilot_v1/source_groups.json",
    "data/xiamen_annotation_pilot_v1/manifest.json",
    "data/xiamen_capture_v1/manifest.json",
    "data/xiamen_capture_v1/phone_source_registry.json",
    "data/xiamen_capture_incoming/phone_originals_20261104/scene_groups.json",
]
SCOPE = ("仅已批准有效像素的开发比较；自动排查只覆盖记录的已知来源，"
         "不证明新场地独立，不是最终测试、训练拟合或通行/碰撞验收")


class InputRejected(ValueError):
    """在推理之前拒绝缺证据、变更或泄漏输入。"""


def need(condition, message):
    if not condition:
        raise InputRejected(message)


def local(path):
    p = (ROOT / path).resolve()
    need(p.is_relative_to(ROOT), "路径必须位于perception_lab")
    return p


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def name(value):
    return unquote(str(value)).replace("\\", "/").strip().casefold()


def text_field(value, label):
    need(isinstance(value, str) and bool(value.strip()) and name(value) not in
         {"unknown", "pending", "todo", "待填", "未知", "未批准"} and "<" not in value,
         f"缺少明确的{label}")


def bound_file(path, expected, label):
    p = local(path)
    need(p.is_file(), f"缺少{label}: {p}")
    need(isinstance(expected, str) and sha(p) == expected, f"{label} SHA256不匹配")
    return p


def load_candidates():
    need(sha(FROZEN) == FROZEN_SHA, "冻结candidates.json改变")
    frozen = read(FROZEN)
    need([r["id"] for r in frozen["candidates"]] == ["native_B", "native_D", "structure53"],
         "冻结候选集合改变")
    for candidate in frozen["candidates"]:
        for key in ("checkpoint", "contract", "result"):
            b = candidate[key]
            bound_file(b["path"], b["sha256"], candidate["id"] + "/" + key)
        contract = read(local(candidate["contract"]["path"]))
        need({str(k): v for k, v in contract["names"].items()} == frozen["names"], "候选标签定义不同")
        need(contract["software"] == {k: metadata.version(k) for k in contract["software"]},
             "运行环境与冻结合同不同")
    return frozen


def known_inventory(frozen):
    """只建立现有来源闭包；未知地理关系仍须人核，不从不同hash推断独立。"""
    inventory = {k: set() for k in ("hashes", "pixels", "identities", "groups", "batches", "locations", "ids", "paths")}
    files = {}
    identity_keys = {"source_identity", "source_family", "source_family_id", "video_id", "source_video_id"}
    group_keys = {"group", "leakage_group", "scene_group", "capture_session_id"}
    batch_keys = {"capture_batch", "capture_round"}
    path_keys = {"source_path", "source_video", "preferred_path", "wechat_path", "original_path",
                 "current_path", "preferred_source_path", "image"}

    def walk(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, str):
                    if re.fullmatch(r"[0-9a-f]{64}", v):
                        inventory["hashes"].add(v)
                    if k in identity_keys:
                        inventory["identities"].add(name(v))
                    if k in group_keys:
                        inventory["groups"].add(name(v))
                    if k in batch_keys:
                        inventory["batches"].add(name(v))
                    if k in {"location", "room", "site"} and name(v) != "unknown":
                        inventory["locations"].add(name(v))
                    if k in path_keys:
                        inventory["paths"].add(name(v))
                        inventory["identities"].add(name(Path(v).name))
                    if k == "id":
                        inventory["ids"].add(name(v))
                        inventory["identities"].add(name(v))
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    def include(path, expected=None):
        p = local(path)
        if expected is not None:
            bound_file(path, expected, "已知来源")
        value = read(p)
        files[p.relative_to(ROOT).as_posix()] = sha(p)
        walk(value)
        return value

    for path in KNOWN_FILES:
        include(path)
    protected = frozen["protected_sources"]
    bound_file(protected["manifest"], protected["manifest_sha256"], "保护来源清单")
    unique_items = {}
    for candidate in frozen["candidates"]:
        contract = include(candidate["contract"]["path"], candidate["contract"]["sha256"])
        for item in contract["items"]:
            unique_items[item["id"]] = item
            for key, expected in item["binding"].items():
                bound_file(item[key], expected, "既有标签/输入")
            include(item["annotation"], item["binding"]["annotation"])
    for item in unique_items.values():
        rgb = np.asarray(Image.open(local(item["image"])).convert("RGB"))
        inventory["pixels"].add(hashlib.sha256(rgb.tobytes()).hexdigest())
    inventory["evidence"] = files
    inventory["known_unique_images"] = len(unique_items)
    return inventory


def approval_payload(item, group):
    """整项来源/坐标说明及可选ROI一起绑定；批准文件本身由manifest绑定。"""
    return {"id": item["id"], "split": item["split"], "image": item["image"], "mask": item["mask"],
            "binding": item["binding"], "source": item["source"], "group": group,
            "risk_annotation": item.get("risk_annotation")}


def validate_mask(item):
    with Image.open(local(item["image"])) as image:
        reference_hw = (image.height, image.width)
    with Image.open(local(item["mask"])) as mask:
        truth = np.asarray(mask)
    need(truth.dtype == np.uint8 and truth.ndim == 2 and truth.shape == reference_hw,
         "mask必须为与图像同尺寸的单通道uint8")
    need(set(np.unique(truth)) <= set(range(13)) | {255}, "mask含未知类ID")
    need(bool((truth != 255).any()), "空或全ignore标签不能评分")
    return truth


def validate_manifest(manifest, inventory):
    need(manifest.get("version") == "frozen-development-manifest-v1" and
         manifest.get("purpose") == "new_development", "必须使用新开发manifest")
    items, groups = manifest.get("items", []), manifest.get("groups", [])
    need(bool(items), "待输入：没有新开发已审图像")
    need(bool(groups), "缺少完整采集组记录")
    lookup, complete_groups = {}, {}
    for group in groups:
        for key in ("id", "capture_batch", "site", "room", "complete_capture_group"):
            text_field(group.get(key), key)
        need(group.get("site_relation") in {"same_site_new_batch", "reported_new_site"},
             "缺少场地关系声明：同场地新批次或人工记录新场地")
        need(group["id"] not in lookup, "重复采集组ID")
        lookup[group["id"]] = group
        group_key = (name(group["capture_batch"]), name(group["complete_capture_group"]))
        need(group_key not in complete_groups, "同完整拍摄组被拆为多个组")
        complete_groups[group_key] = group["id"]
        for key in ("id", "complete_capture_group"):
            need(name(group[key]) not in inventory["groups"], "同完整拍摄组泄漏")
        need(name(group["capture_batch"]) not in inventory["batches"], "同采集批次泄漏")
        if group["site_relation"] == "reported_new_site":
            need(not any(name(group[key]) in inventory["locations"] for key in ("site", "room")),
                 "新场地声明与已知场地/房间记录冲突；同场地新批次须如实声明")
    seen_ids, seen_images, seen_pixels, source_groups, source_files = set(), set(), set(), {}, set()
    for item in items:
        sid = item.get("id")
        need(isinstance(sid, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]+", sid)), "无效样本ID")
        need(sid not in seen_ids and name(sid) not in inventory["ids"], "重复或既有样本ID")
        seen_ids.add(sid)
        need(item.get("split") == "new_development", "新输入只能用于开发")
        need(item.get("group") in lookup, "图像未绑定完整采集组")
        group = lookup[item["group"]]
        for key in ("image", "mask"):
            bound_file(item.get(key, ""), item.get("binding", {}).get(key), key)
        truth = validate_mask(item)
        image_hash = item["binding"]["image"]
        pixel_hash = hashlib.sha256(np.asarray(Image.open(local(item["image"])).convert("RGB")).tobytes()).hexdigest()
        need(image_hash not in inventory["hashes"] and pixel_hash not in inventory["pixels"], "既有训练/seen图像泄漏")
        need(image_hash not in seen_images and pixel_hash not in seen_pixels, "重复开发图像")
        seen_images.add(image_hash)
        seen_pixels.add(pixel_hash)
        source = item.get("source", {})
        need(source.get("kind") in {"video", "image"}, "缺少源图/源视频种类")
        for key in ("identity", "extraction"):
            text_field(source.get(key), "source." + key)
        source_key = (source.get("path", ""), source.get("sha256"))
        if source_key not in source_files:
            bound_file(*source_key, "源图/视频")
            source_files.add(source_key)
        need(source["sha256"] not in inventory["hashes"] and
             name(source["identity"]) not in inventory["identities"] and
             name(source["path"]) not in inventory["paths"] and
             name(Path(source["path"]).name) not in inventory["identities"], "已知训练/保护来源泄漏")
        if source["kind"] == "video":
            t = source.get("timestamp_seconds")
            need(type(t) in (int, float) and math.isfinite(t) and t >= 0, "视频帧缺少有效PTS")
        for key in (source["sha256"], name(source["identity"])):
            need(key not in source_groups or source_groups[key] == item["group"], "同一来源跨组")
            source_groups[key] = item["group"]
        risk = item.get("risk_annotation")
        if risk:
            p = bound_file(risk["path"], risk["sha256"], "风险ROI")
            annotation = read(p)
            need(annotation.get("is_human_ground_truth") is True and
                 annotation.get("human_review", {}).get("status") == "approved", "风险ROI未获真人批准")
            need(annotation.get("coordinate_system", "").startswith(("normalized", "pixel_xy")), "风险ROI坐标定义缺失")
            # 提前检查区域关联；统计时排除ignore、孔洞与遮挡，零GT不给通过。
            structure_counts(annotation, truth, truth, item)
        approval = item.get("approval", {})
        p = bound_file(approval.get("path", ""), approval.get("sha256"), "真人批准记录")
        evidence = read(p)
        need(evidence.get("status") == "approved" and evidence.get("source_and_group_reviewed") is True
             and evidence.get("capture_group_not_in_known_sets") is True, "标签/来源/完整组尚未获真人批准")
        for key in ("reviewer", "reviewed_at", "source", "statement"):
            text_field(evidence.get(key), "批准." + key)
        records = [r for r in evidence.get("records", []) if r.get("id") == sid]
        need(len(records) == 1 and records[0].get("approved_payload_sha256") == digest(approval_payload(item, group)),
             "真人批准未绑定当前图/标签/来源/完整组hash")
    need(set(lookup) == {i["group"] for i in items}, "采集组记录与图像不对应")
    return items


def score(item, predicted):
    truth = validate_mask(item)
    need(predicted.shape == truth.shape and predicted.dtype == np.uint8 and
         set(np.unique(predicted)) <= set(range(13)), "预测PNG格式错误")
    valid = truth != 255
    cm = np.bincount(13 * truth[valid].astype(np.int64) + predicted[valid], minlength=169).reshape(13, 13)
    risk = item.get("risk_annotation")
    risks = (structure_counts(read(local(risk["path"])), truth, predicted, item) if risk else
             {"status": "not_evaluated_no_approved_risk_ROI", "rows": [], "summary": []})
    return {"id": item["id"], "split": item["split"], "group": item["group"],
            "fine13": summarize(cm), "risks": risks,
            "class_GT_scope": "局部有效像素；GT为0不证明整图无此物体"}


def build_model(candidate, counter):
    """沿用n_fit的架构构造与严格state覆盖；不创建优化器、不训练。"""
    import torch
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
    from ultralytics.nn.tasks import BaseModel

    checkpoint = torch.load(local(candidate["checkpoint"]["path"]), map_location="cpu", weights_only=False)
    contract = read(local(candidate["contract"]["path"]))
    need({str(k): v for k, v in checkpoint["names"].items()} == {str(k): v for k, v in contract["names"].items()},
         "权重类别与冻结合同不同")
    trainer = object.__new__(SemanticSegmentationTrainer)
    trainer.data = {"nc": 13, "channels": 3, "names": contract["names"]}
    trainer.args = SimpleNamespace(cls_remap=False)
    original_forward = BaseModel.forward

    def count_dummy(self, x, *args, **kwargs):
        need(x.device.type == "cpu" and tuple(x.shape) == (1, 3, 256, 256), "非预期构造前向")
        counter["constructor_dummy_forwards"] += 1
        return original_forward(self, x, *args, **kwargs)

    BaseModel.forward = count_dummy
    try:
        model = trainer.get_model(cfg=copy.deepcopy(checkpoint["yaml"]), verbose=False)
    finally:
        BaseModel.forward = original_forward
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.args = SimpleNamespace(data=contract["schema_version"])
    model.names = {int(k): v for k, v in contract["names"].items()}
    model.model[-1].export = False
    return model.to("cuda").float().eval().requires_grad_(False)


def setup_runtime():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache/ultralytics")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    need(torch.cuda.is_available(), "冻结FP32回归要求当前CUDA环境")
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.manual_seed(20261105)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def predict(model, item, counter):
    import torch
    array, _, tx = pair(item)
    with torch.inference_mode():
        raw = model(torch.from_numpy(array).to("cuda"))
    counter["real_image_forwards"] += 1
    need(isinstance(raw, torch.Tensor) and raw.shape[1] == 13 and bool(torch.isfinite(raw).all()),
         "无效13通道输出")
    predicted = continuous(raw[0].cpu().numpy(), tx).argmax(2).astype(np.uint8)
    return predicted, tx, hashlib.sha256(array.tobytes()).hexdigest()


def summary(rows):
    cm = sum((np.asarray(r["fine13"]["confusion_matrix"]) for r in rows), np.zeros((13, 13), np.int64))
    return summarize(cm)


def write_prediction(out, item, predicted):
    p = out / (item["id"] + ".png")
    Image.fromarray(predicted).save(p)
    need(np.array_equal(predicted, np.asarray(Image.open(p))), "PNG回读失败")
    return sha(p)


def implementation_provenance():
    paths = [Path(__file__), ROOT / "app/semantic13_smoke_v1.py", ROOT / "app/parent5_fit_probe_v1.py",
             ROOT / "app/e13_preserved_development_v1.py", ROOT / "app/key_structure_audit_v1.py"]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def file_signature(path):
    s = local(path).stat()
    return (s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def verify_running_inputs(manifest_path, manifest_sha, source_signatures, item):
    """大源文件只作变更检查；批前/结束仍查完整SHA，当前小输入每次重核。"""
    need(sha(manifest_path) == manifest_sha, "运行中manifest改变")
    need(all(file_signature(p) == signature for p, signature in source_signatures.items()),
         "运行中源图/视频文件改变")
    for key in ("image", "mask"):
        bound_file(item[key], item["binding"][key], "运行中" + key)
    for key in ("approval", "risk_annotation"):
        if item.get(key):
            bound_file(item[key]["path"], item[key]["sha256"], "运行中" + key)


def run(manifest_path, out):
    coverage_gate=ROOT / "configs/annotation_coverage_revision_v2/status.json"
    if coverage_gate.exists():
        need(read(coverage_gate).get("new_quality_evaluation_allowed") is True,
             "标注覆盖修订待复核，暂停新增质量评估；旧结果仅保留原局部GT口径")
    frozen = load_candidates()
    inventory = known_inventory(frozen)
    need(manifest_path.is_file(), "待输入：缺少新开发manifest")
    manifest_sha = sha(manifest_path)
    manifest = read(manifest_path)
    items = validate_manifest(manifest, inventory)
    source_signatures = {i["source"]["path"]: file_signature(i["source"]["path"]) for i in items}
    # 校验失败不创建结果，也不占用旧结果目录。
    out.mkdir(parents=True, exist_ok=False)
    save(out / "manifest.json", manifest)
    counter = {"real_image_forwards": 0, "constructor_dummy_forwards": 0}
    result = {"completed": False, "mode": "new_development", "scope": SCOPE,
              "independent_test": 0, "independent_site_claim": False, "quality_pass": None,
              "new_training_steps": 0, "default_changed": False, "candidates": [],
              "manifest_sha256": manifest_sha, "frozen_sha256": sha(FROZEN),
              "implementation_sha256": implementation_provenance(),
              "known_inventory_evidence": inventory["evidence"], "known_unique_images": inventory["known_unique_images"]}
    try:
        setup_runtime()
        for candidate in frozen["candidates"]:
            verify_running_inputs(manifest_path, manifest_sha, source_signatures, items[0])
            model = build_model(candidate, counter)
            folder = out / candidate["id"]
            folder.mkdir()
            rows = []
            for item in items:
                verify_running_inputs(manifest_path, manifest_sha, source_signatures, item)
                predicted, tx, tensor_sha = predict(model, item, counter)
                row = score(item, predicted)
                row.update(transform=tx, input_tensor_sha256=tensor_sha,
                           prediction_sha256=write_prediction(folder, item, predicted))
                rows.append(row)
            metrics = {"images": rows, "summary": summary(rows),
                       "by_group": {g: summary([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
                       "scope": SCOPE, "quality_pass": None}
            save(folder / "metrics.json", metrics)
            result["candidates"].append({**candidate, "metrics_sha256": sha(folder / "metrics.json")})
            del model
        load_candidates()
        need(sha(manifest_path) == manifest_sha, "运行中manifest改变")
        validate_manifest(manifest, inventory)
        result["completed"] = True
        result["causal_scope"] = "候选训练历史不同；同一开发组仅比较最终表现，不作单因素因果归因"
    finally:
        result.update(counter)
        save(out / "result.json", result)
    return result


def self_check(out):
    """固定已审seen输入；不接受manifest，不能用作新开发门槛的绕过开关。"""
    frozen = load_candidates()
    out.mkdir(parents=True, exist_ok=False)
    counter = {"real_image_forwards": 0, "constructor_dummy_forwards": 0}
    result = {"completed": False, "mode": "known_input_regression", "new_development_images": 0,
              "independent_test": 0, "new_training_steps": 0, "default_changed": False,
              "frozen_sha256": sha(FROZEN), "comparisons": [], "scope": "仅X01/X14缓存统计和X14重现，不是新开发或质量通过"}
    result["implementation_sha256"] = implementation_provenance()
    try:
        setup_runtime()
        for candidate in frozen["candidates"]:
            config = read(local(candidate["contract"]["path"]))
            folder = out / candidate["id"]
            folder.mkdir()
            old_metrics = read(local(candidate["result"]["path"]).parent / "metrics.json")
            rows = []
            for sid in ("X01", "X14"):
                item = next(r for r in config["items"] if r["id"] == sid)
                need(item["split"] == "seen", "self-check固定为历史seen输入")
                for key, expected in item["binding"].items():
                    bound_file(item[key], expected, "历史已审输入")
                cache = local(candidate["result"]["path"]).parent / (sid + ".png")
                predicted = np.asarray(Image.open(cache))
                row = score(item, predicted)
                old = next(r for r in old_metrics["rows"] if r["id"] == sid)
                need(row["fine13"] == old["fine13"], "缓存统计与历史分母/指标不同")
                row["cache_sha256"] = sha(cache)
                row["cached_metrics_exact"] = True
                rows.append(row)
            need(summary(rows) == old_metrics["by_split"]["seen"], "seen2汇总不同")
            item = next(r for r in config["items"] if r["id"] == "X14")
            model = build_model(candidate, counter)
            predicted, tx, tensor_sha = predict(model, item, counter)
            prediction_sha = write_prediction(folder, item, predicted)
            cache = local(candidate["result"]["path"]).parent / "X14.png"
            different = int((predicted != np.asarray(Image.open(cache))).sum())
            comparison = {"candidate": candidate["id"], "cache_rows": rows, "seen2_summary": summary(rows),
                          "real_forward_id": "X14", "different_pixels": different,
                          "PNG_bytes_exact": prediction_sha == sha(cache), "prediction_sha256": prediction_sha,
                          "transform": tx, "input_tensor_sha256": tensor_sha,
                          "real_forward_metrics": score(item, predicted),
                          "model": candidate, "input_binding": item["binding"]}
            save(folder / "comparison.json", comparison)
            result["comparisons"].append(comparison)
            del model
        result["completed"] = True
        result["engineering_pass"] = all(r["different_pixels"] == 0 for r in result["comparisons"])
        load_candidates()
    finally:
        result.update(counter)
        save(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/xiamen_capture_incoming/development_next/manifest.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-check", action="store_true", help="只运行固定X01/X14缓存核对及3次X14真实前向")
    args = parser.parse_args()
    out = local(args.out or (RESULTS / ("self_check" if args.self_check else "new_development")))
    need(out.is_relative_to(RESULTS) and out != RESULTS, "输出必须是results/frozen_development_eval_v1下的新子目录")
    if args.self_check and args.manifest != parser.get_default("manifest"):
        parser.error("self-check不接受外部manifest")
    try:
        result = self_check(out) if args.self_check else run(local(args.manifest), out)
    except (InputRejected, FileExistsError) as error:
        print(json.dumps({"status": "rejected_waiting_for_input", "reason": str(error),
                          "new_development_evaluation_completed": False}, ensure_ascii=False))
        raise SystemExit(2)
    print(json.dumps({k: result[k] for k in ("completed", "mode", "real_image_forwards", "constructor_dummy_forwards")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

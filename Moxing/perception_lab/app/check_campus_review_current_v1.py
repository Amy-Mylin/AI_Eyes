"""批准后的校园当前检查；首次pending技术报告与8步训练审计始终保留。"""
import copy
import json
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import campus_annotation_pilot_v1 as pilot
import campus_annotation_review_v1 as review
from annotation_pilot_v1 import annotation_content_hash, rasterize


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"src", "href"} and value and not value.startswith(("#", "http:", "https:")):
                self.refs.append(value)


def check_current():
    root, data, out = review.ROOT, review.DATA, review.CURRENT
    event = review.read(review.EVENT)
    manifest = review.read(data / "manifest.json")
    annotations = pilot.validate_drafts(manifest)
    render_checks = review.read(out / "checks.json")
    history = review.RESULTS / "revisions/before_user_approval_20261102"
    rows = []
    for entry in manifest["items"]:
        sid = entry["id"]
        annotation = annotations[sid]
        approved = next(x for x in event["samples"] if x["id"] == sid)
        prior = root / approved["revision_before"]
        prior_annotation = review.read(prior)
        mask_path = data / "masks" / (sid + ".png")
        with Image.open(mask_path) as image:
            mask = np.asarray(image).copy()
            mode, wh = image.mode, image.size
        canonical_exact = np.array_equal(mask, rasterize(annotation, wh))
        old_content = annotation_content_hash(prior_annotation)
        same_content = old_content == annotation_content_hash(annotation) == approved["approved_content_sha256"]
        exported = review.read(data / "labelme_exports" / (sid + ".json"))
        restored = Image.new("L", wh, 255)
        draw = ImageDraw.Draw(restored)
        assert exported["flags"]["human_reviewed"] is True and exported["flags"]["assistant_draft"] is False
        for shape in exported["shapes"]:
            assert shape["flags"]["assistant_draft"] is False
            draw.polygon([tuple(p) for p in shape["points"]], fill=int(shape["label"]))
        labelme_exact = np.array_equal(np.asarray(restored), mask)
        details = review.review_details(annotation)
        row = {"id": sid, "human_review": details, "approved_content_sha256": approved["approved_content_sha256"],
               "annotation_file_sha256": review.sha(data / "annotations" / (sid + ".json")),
               "prior_pending_file_sha256": review.sha(prior), "prior_revision_hash_matches": review.sha(prior) == approved["annotation_before_sha256"],
               "geometry_semantics_ignore_content_unchanged": same_content,
               "mask_sha256": review.sha(mask_path), "mask_bytes_unchanged_since_approval": review.sha(mask_path) == approved["mask_sha256_at_approval"],
               "canonical_raster_exact": canonical_exact, "mask_mode": mode, "mask_wh": list(wh), "mask_dtype": str(mask.dtype),
               "ignore_pixels": int((mask == 255).sum()), "class_pixels": {str(v): int((mask == v).sum()) for v in np.unique(mask)},
               "labelme_raster_exact": labelme_exact, "nested_points_checked": pilot.check_nested_coordinates(annotation),
               "leakage_group": entry["leakage_group"], "split": entry["split"], "training_allowed": entry["training_allowed"]}
        assert details["approved"] and same_content and canonical_exact and labelme_exact and row["mask_bytes_unchanged_since_approval"]
        assert mode == "L" and mask.dtype == np.uint8 and wh == (1080, 1920)
        assert set(np.unique(mask)).issubset(set(range(10)) | {255}) and row["prior_revision_hash_matches"]
        assert entry["leakage_group"] == "campus_C_same_day_01" and entry["split"] == "pilot_development_only"
        assert entry["training_allowed"] is False
        if sid == "C04":
            metal = next(r for r in annotation["regions"] if r["id"] == "metal_strip_structure_uncertain")
            selected = pilot.common.region_mask(metal, wh)
            sidecar = review.read(review.SIDECAR)
            sidecar_bound = (sidecar["region_id"] == metal["id"] and sidecar["approved_content_sha256"] == approved["approved_content_sha256"]
                             and sidecar["mask_sha256_at_approval"] == approved["mask_sha256_at_approval"]
                             and sidecar["statement_verbatim"] == review.ONSITE and sidecar["included_in_geometry_approval_hash"] is False)
            assert metal["class_id"] == 255 and np.all(mask[selected] == 255) and sidecar_bound
            row["metal_cover"] = {"kind_confirmed_by_user": True, "pixels": int(selected.sum()), "all_original_pixels_remain_255": True,
                "stairs_curb_entity_ground_pixels": int(np.isin(mask[selected], [0, 3, 4, 5]).sum()),
                "sidecar_binding_pass": sidecar_bound, "sidecar_sha256": review.sha(review.SIDECAR), "height_or_traversability_measured": False}
        rows.append(row)
    protected = []
    for name in ("checks.json", "extended_checks.json", "final_visual_check.json", "技术检查报告.md"):
        old = history / name
        now = review.RESULTS / name
        same = old.exists() and now.exists() and review.sha(old) == review.sha(now)
        protected.append({"path": str(now.relative_to(root)), "sha256": review.sha(now), "historical_bytes_preserved": same})
        assert same
    # 既有公开8步的run、admission与权重继续与原交付清单绑定，不刷新旧campus pending配置。
    old_smoke_manifest = review.read(root / "results/semantic10_smoke_v1/artifact_manifest.json")
    smoke_files = []
    for record in old_smoke_manifest:
        if record["path"].replace("\\", "/") in {
            "results/semantic10_smoke_v1/run.json", "results/semantic10_smoke_v1/admission_at_start.json",
            "models/semantic10_smoke_v1/yolo26n_semantic10_8steps_debug_only.pt"}:
            same = review.sha(root / record["path"]) == record["sha256"]
            smoke_files.append({"path": record["path"], "sha256_matches_historical_manifest": same})
            assert same
    assert len(smoke_files) == 3
    progress = review.read(root / "data/xiamen_capture_v1/annotation_progress.json")
    # 本检查只负责首4批准；后续批次变化不能使首4批准失效。
    assert progress["human_reviewed_campus_frames"] >= 4 and progress["training_started"] is False
    progress_first = [x for x in progress["items"] if x["sample_id"] in review.IDS]
    assert len(progress_first) == 4 and all(x["human_review"] == "approved" for x in progress_first)
    remaining = progress["remaining_without_draft"]
    pending_other = progress.get("pending_assistant_drafts", 0)
    schema = review.read(data / "label_schema_draft.json")
    old_schema = review.read(history / "data/label_schema_draft.json")
    assert review.taxonomy_hash(schema) == review.taxonomy_hash(old_schema)
    pages = []
    for page in (review.RESULTS / "review.html", out / "review.html"):
        text = page.read_text(encoding="utf-8")
        refs = References()
        refs.feed(text)
        missing = [p for p in refs.refs if not (page.parent / p).resolve().exists()]
        assert not missing
        assert "4张用户单人复核通过，0张待审" in text and "种类已确认，当前像素保留原批准ignore范围" in text
        assert "4份均待人工复核" not in text
        pages.append({"path": str(page.relative_to(root)), "sha256": review.sha(page), "local_reference_count": len(refs.refs), "missing": missing})
    tests = [{"case": "current_four_approved", "pass": all(review.review_is_current(a) for a in annotations.values())}]
    changed = copy.deepcopy(annotations["C01"])
    changed["regions"][0]["points"][0][0] += 0.1
    tests.append({"case": "semantic_edit_invalidates_approval", "pass": not review.review_is_current(changed)})
    original_sha = review.sha
    def changed_mask_sha(path):
        return "0" * 64 if Path(path) == data / "masks/C01.png" else original_sha(path)
    with patch("campus_annotation_review_v1.sha", side_effect=changed_mask_sha):
        tests.append({"case": "mask_edit_invalidates_approval", "pass": not review.review_is_current(annotations["C01"])})
    pending = review.read(root / next(x for x in event["samples"] if x["id"] == "C01")["revision_before"])
    tests.append({"case": "pending_revision_not_approved", "pass": not review.review_is_current(pending)})
    original_read = pilot.read
    def draft_read(path):
        if Path(path).parent == data / "annotations":
            sid = Path(path).stem
            return review.read(root / next(x for x in event["samples"] if x["id"] == sid)["revision_before"])
        return original_read(path)
    with patch("campus_annotation_pilot_v1.read", side_effect=draft_read):
        draft_annotations = pilot.validate_drafts(manifest)
        tests.append({"case": "pending_mode_remains_valid", "pass": all(not review.review_is_current(a) for a in draft_annotations.values())})
    assert all(t["pass"] for t in tests)
    result = {"event": str(review.EVENT.relative_to(root)), "event_sha256": review.sha(review.EVENT),
              "statement": event["statement"], "source": event["source"], "recorded_at": event["recorded_at"],
              "timestamp_scope": event["timestamp_note"], "samples": rows, "human_review_pass": True,
              "human_reviewed_first_four": 4, "human_reviewed_campus_frames": progress["human_reviewed_campus_frames"],
              "pending_first_four": 0, "remaining_without_draft": remaining, "pending_other_batch_drafts": pending_other,
              "all_mask_bytes_unchanged": True, "all_geometry_semantics_ignore_content_unchanged": True,
              "ten_class_definitions_unchanged": True, "historical_technical_reports": protected, "historical_smoke_files": smoke_files,
              "pages": pages, "regressions": tests, "regressions_pass": True, "training_allowed_by_this_result": False,
              "campus_training_started": False, "model_forward_calls": 0,
              "historical_training_gate_note": "旧8步smoke配置的campus排除与pending绑定保持原样；当前校园状态看本报告，不重写旧审计",
              "untested": ["专业双人逐像素标注", "具体mm/距离/边缘形态与通行", "其余42张", "校园模型评分或训练", "Labelme GUI"]}
    review.write(out / "approval_checks.json", result)
    current_csv = out / "review.csv"
    if current_csv.exists():
        # root CSV为当前状态入口；批准前原CSV已经单独存档。
        import shutil
        shutil.copyfile(current_csv, review.RESULTS / "review.csv")
    report_rows = "\n".join(f'| {r["id"]} | {r["approved_content_sha256"]} | {r["mask_sha256"]} | {r["ignore_pixels"]} |' for r in rows)
    report = f"""# 校园首4用户复核当前检查

记录时间：{event['recorded_at']}（仅系统记账时间，不是看图耗时）。用户原话：“{event['statement']}”。来源：{event['source']}。

当前C01栏杆/C02椅脚/C03台阶/C04C201弱光4张均经用户单人复核，0张待审。本页只负责首4；统一进度当前另有{pending_other}份待审草稿、{remaining}张未起草，不在首4批准范围。正式训练准入仍为false，没有进行校园训练，既有公开8步历史不变。

| 样本 | approved content SHA256 | mask SHA256 | ignore像素 |
| --- | --- | --- | --- |
{report_rows}

4份批准前pending JSON保存在annotations/revisions；文件hash、几何/语义摘要前后相同、mask字节未变、canonical栅格与mask一致、Labelme导出与mask一致均通过。10类字典未变。当前render未写mask；新增派生检查位于current_review_20261102，首次checks/extended_checks/final_visual_check/技术检查报告原字节保留。

C04现场原话：“{review.ONSITE}”。种类已确认是地下线缆金属盖板、略微凸起；当前metal_strip_structure_uncertain像素保留原批准255范围。sidecar绑定本次C04内容与mask摘要，不进入几何批准摘要。具体高度mm、边缘形态、距离和能否通过均未测，不自动改3/4/5或0。旧canonical note是历史图像描述，最新事实以sidecar补充说明；以后改像素须新修订复核。

页面及全部本地引用通过；当前页面明示4张通过、无正式训练准入。原复核问题与限制按历史措辞折叠留存，不向用户重复要求批准。5项针对性回归通过：有效批准、语义编辑失效、mask编辑失效、pending不能冒充批准、pending草稿模式兼容。负例均在内存执行，不改真实标注。

未测：专业双人精标、Labelme GUI、首4之外的其他批次人工接受、几何/距离/通行、校园预测评分和训练。没有模型前向、设备连接或新采集。

复现：`.venv/Scripts/python.exe app/campus_annotation_pilot_v1.py render`，再运行`.venv/Scripts/python.exe app/campus_annotation_check_v1.py`。此处读取已存在的批准事件，不记录新批准；record脚本重复执行会拒绝覆盖已有事件。
"""
    (out / "当前复核检查报告.md").write_text(report, encoding="utf-8")
    review.write(review.RESULTS / "current_review.json", {"scope": "校园首4当前状态入口；旧pending报告保留为历史",
        "human_reviewed": 4, "pending": 0, "remaining_without_draft": remaining,
        "pending_other_batch_drafts": pending_other,"training_allowed": False,
        "event": str(review.EVENT.relative_to(root)), "event_sha256": review.sha(review.EVENT),
        "checks": str((out / "approval_checks.json").relative_to(root)), "report": str((out / "当前复核检查报告.md").relative_to(root)),
        "sidecar": str(review.SIDECAR.relative_to(root)), "review_page": str((review.RESULTS / "review.html").relative_to(root))})
    print(json.dumps({"human_review_pass": True, "human_reviewed": 4, "remaining_without_draft": remaining,
                      "mask_bytes_unchanged": True, "regressions_pass": True, "training_allowed": False}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    check_current()

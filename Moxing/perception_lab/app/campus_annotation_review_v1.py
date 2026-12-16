"""校园专用人工复核记录及验证；批准只来源于本次已收到的明确用户回复。"""
import argparse
import copy
import hashlib
import json
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
from PIL import Image
from annotation_pilot_v1 import annotation_content_hash, review_is_current as content_review_current, rasterize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/campus_annotation_pilot_v1"
RESULTS = ROOT / "results/campus_annotation_pilot_v1"
IDS = ("C01", "C02", "C03", "C04")
EVENT = RESULTS / "human_review_first_four_20261102.json"
CURRENT = RESULTS / "current_review_20261102"
SIDECAR = DATA / "onsite_facts/C04_user_onsite_20261102.json"
STATEMENT = "这四张都通过"
ONSITE = "就是一个金属盖，用于盖地下的线，凸起不是很大，只有一点点"
SOURCE = "本主控聊天2026-11-02用户对校园4图复核请求的明确回复及C04现场批注"
SCOPE = "已展示校园首4张C01栏杆/C02椅脚/C03台阶/C04C201弱光的当前canonical区域及ignore范围；用户单人复核，不含其余42候选，不代表正式训练准入、专业双人精标或几何/通行验收"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def taxonomy_hash(schema):
    value = {k: schema[k] for k in ("version", "classes", "ignore_id", "allowed_values")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def review_details(annotation):
    """同时验证内容与批准时mask；过期批准不能因status文字保留而通过。"""
    if annotation.get("sample_id") not in IDS:
        from campus_primary14_review_v1 import review_details as primary_review_details
        return primary_review_details(annotation)
    if not EVENT.exists() or not content_review_current(annotation):
        return {"approved": False, "reason": "pending_or_content_changed"}
    event = read(EVENT)
    sid = annotation["sample_id"]
    rows = [x for x in event.get("samples", []) if x.get("id") == sid]
    if (event.get("event") != "explicit_user_approval" or event.get("statement") != STATEMENT
            or event.get("source") != SOURCE or not event.get("reviewer") or len(rows) != 1):
        return {"approved": False, "reason": "approval_event_invalid"}
    row = rows[0]
    review = annotation["human_review"]
    if (review.get("statement") != event["statement"] or review.get("source") != event["source"]
            or review.get("reviewer") != event["reviewer"] or review.get("reviewed_at") != event["recorded_at"]):
        return {"approved": False, "reason": "annotation_review_event_mismatch"}
    mask = DATA / "masks" / (sid + ".png")
    if not mask.exists() or sha(mask) != row["mask_sha256_at_approval"]:
        return {"approved": False, "reason": "approved_mask_changed"}
    if row["approved_content_sha256"] != annotation_content_hash(annotation):
        return {"approved": False, "reason": "approved_content_changed"}
    image = ROOT / row["working_image"]
    if not image.exists() or sha(image) != row["working_image_sha256_at_approval"]:
        return {"approved": False, "reason": "approved_working_image_changed"}
    if taxonomy_hash(read(DATA / "label_schema_draft.json")) != row["schema_taxonomy_sha256"]:
        return {"approved": False, "reason": "approved_taxonomy_changed"}
    return {"approved": True, "reason": "content_mask_image_taxonomy_match", "event": str(EVENT.relative_to(ROOT)),
            "approved_content_sha256": row["approved_content_sha256"], "mask_sha256_at_approval": row["mask_sha256_at_approval"]}


def review_is_current(annotation):
    return review_details(annotation)["approved"]


def record(statement, onsite):
    if statement != STATEMENT or onsite != ONSITE:
        raise ValueError("必须逐字保留已收到的批准及现场原话")
    if EVENT.exists():
        raise FileExistsError("校园本次批准已记录，不重复覆盖")
    manifest = read(DATA / "manifest.json")
    if [x["id"] for x in manifest["items"]] != list(IDS):
        raise ValueError("本次批准只限C01-C04当前四份")
    schema = read(DATA / "label_schema_draft.json")
    inputs = []
    for entry in manifest["items"]:
        sid = entry["id"]
        path = DATA / "annotations" / (sid + ".json")
        annotation = read(path)
        if annotation.get("human_review", {}).get("status") != "pending" or annotation.get("is_human_ground_truth") is True:
            raise ValueError("不能覆盖已有批准:" + sid)
        mask_path = DATA / "masks" / (sid + ".png")
        image_path = ROOT / entry["working_image"]
        with Image.open(mask_path) as image:
            pixels = np.asarray(image).copy()
            if image.mode != "L" or image.size != (1080, 1920):
                raise ValueError("当前mask规格不符")
        if not np.array_equal(pixels, rasterize(annotation, (1080, 1920))):
            raise ValueError("canonical与当前展示mask不一致，停止记录:" + sid)
        if sha(image_path) != entry["working_sha256"]:
            raise ValueError("工作图已变化:" + sid)
        inputs.append((entry, path, annotation, sha(mask_path)))
    recorded_at = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    event = {"event": "explicit_user_approval", "dataset": "campus_annotation_pilot_v1", "recorded_at": recorded_at,
             "reviewer": "项目用户（主控聊天明确回复）", "reviewer_count": 1, "statement": STATEMENT,
             "source": SOURCE, "scope": SCOPE, "timestamp_note": "recorded_at及逐图reviewed_at仅为系统记账时间；未提供看图时间或耗时",
             "onsite_statement_verbatim": ONSITE, "onsite_sidecar": str(SIDECAR.relative_to(ROOT)), "samples": [],
             "training_allowed_by_this_event": False, "remaining_42_approved": False}
    history = RESULTS / "revisions/before_user_approval_20261102"
    if history.exists():
        raise FileExistsError("已有本次修订历史，先核对未完成记录，不覆盖")
    history.mkdir(parents=True)
    # 首次报告与技术检查保持原位置原内容；这些备份也保留页面和元数据的批准前版本。
    for path in list(RESULTS.glob("*.json")) + list(RESULTS.glob("*.md")) + [RESULTS / "review.html", RESULTS / "review.csv"]:
        if path.exists():
            shutil.copyfile(path, history / path.name)
    for path in (DATA / "manifest.json", DATA / "label_schema_draft.json", ROOT / "data/xiamen_capture_v1/annotation_progress.json"):
        target = history / "data" / path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
    for path in (ROOT / "app/campus_annotation_pilot_v1.py", ROOT / "app/campus_annotation_check_v1.py"):
        shutil.copyfile(path, history / path.name)
    for entry, path, annotation, mask_hash in inputs:
        sid = entry["id"]
        before_hash = sha(path)
        previous = DATA / "annotations/revisions" / f"{sid}_before_user_approval_{before_hash[:12]}.json"
        previous.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, previous)
        content = annotation_content_hash(annotation)
        annotation["human_review"] = {"status": "approved", "reviewer": event["reviewer"], "reviewed_at": recorded_at,
            "timestamp_note": event["timestamp_note"], "statement": STATEMENT, "source": SOURCE, "scope": SCOPE,
            "approved_content_sha256": content, "approval_event": str(EVENT.relative_to(ROOT)), "independent_second_reviewer": False}
        annotation.update(status="human_reviewed_assistant_annotation", is_human_ground_truth=True,
                          ground_truth_scope="用户单人复核的校园试标；仅有效标注像素，255及未标对象排除；非几何或通行真值")
        for region in annotation["regions"] + annotation["risk_regions"]:
            region["review_status"] = "approved_by_user"
        if annotation_content_hash(annotation) != content:
            raise ValueError("记录批准不能改变几何/语义摘要")
        write(path, annotation)
        event["samples"].append({"id": sid, "approved_content_sha256": content, "mask_sha256_at_approval": mask_hash,
            "annotation_before_sha256": before_hash, "annotation_after_sha256": sha(path), "revision_before": str(previous.relative_to(ROOT)),
            "working_image": entry["working_image"], "working_image_sha256_at_approval": entry["working_sha256"],
            "source_sha256": entry["source_sha256"], "mask_wh": [1080, 1920], "schema_version": schema["version"],
            "schema_taxonomy_sha256": taxonomy_hash(schema)})
        entry.update(annotation_status="human_reviewed_assistant_annotation", human_review_status="approved",
                     is_human_ground_truth=True, training_allowed=False, split="pilot_development_only",
                     annotation_sha256=sha(path), human_review_event=str(EVENT.relative_to(ROOT)))
    c04 = next(row for row in event["samples"] if row["id"] == "C04")
    write(SIDECAR, {"sample_id": "C04", "region_id": "metal_strip_structure_uncertain",
        "approval_event": str(EVENT.relative_to(ROOT)), "approved_content_sha256": c04["approved_content_sha256"],
        "mask_sha256_at_approval": c04["mask_sha256_at_approval"],
        "kind": "user_onsite_supplement", "recorded_at": recorded_at,
        "timestamp_note": "仅系统记账时间，不代表现场测量或看图耗时", "source": SOURCE, "statement_verbatim": ONSITE,
        "known": {"object": "金属线缆盖板", "purpose": "覆盖地下线缆", "qualitative_protrusion": "略微凸起（用户口述）"},
        "unmeasured": {"height_mm": None, "edge_shape": None, "distance_m": None, "traversability": None},
        "annotation_effect": "本次不改几何/类别/ignore；原metal_strip_structure_uncertain区域保持255，等后续规则审定",
        "current_interpretation": "种类已确认，当前像素保留原批准ignore范围；具体高差和边缘未测；不自动改3/4/5或0，后续改像素需新修订复核",
        "included_in_geometry_approval_hash": False, "automatic_stair_or_curb_assignment": False})
    schema.update(status="campus_first_four_single_reviewer_approved", human_ground_truth=True,
                  training_allowed=False, review_evidence=[str(EVENT.relative_to(ROOT))],
                  review_scope="仅C01-C04当前试标及ignore范围经用户单人复核；42候选未批准，不代表全场景/正式训练准入",
                  annotation_truth_status="须逐图内容摘要及批准时mask摘要仍匹配；255排除评分")
    write(DATA / "label_schema_draft.json", schema)
    manifest.update(human_ground_truth=True, human_reviewed_count=4, pending_count=0,
                    training_allowed=False, review_event=str(EVENT.relative_to(ROOT)))
    write(DATA / "manifest.json", manifest)
    progress_path = ROOT / "data/xiamen_capture_v1/annotation_progress.json"
    progress = read(progress_path)
    progress.update(human_reviewed_campus_frames=4, remaining_without_draft=42, pending_assistant_drafts=0,
                    assistant_authored_annotations=4, training_started=False,
                    training_scope="仅校园数据未训练；不改既有公开8步debug历史", human_review_event=str(EVENT.relative_to(ROOT)),
                    assistant_drafts_note="assistant_drafts保留来源数量4，其中4份现已人审；pending_assistant_drafts为当前待审数")
    for item in progress["items"]:
        if item["sample_id"] in IDS:
            item.update(status="human_reviewed_assistant_annotation", human_review="approved", is_human_ground_truth=True,
                        annotation_sha256=sha(ROOT / item["annotation_path"]), training_allowed=False,
                        leakage_group="campus_C_same_day_01", split="pilot_development_only")
    write(progress_path, progress)
    write(EVENT, event)
    print(json.dumps({"approved_ids": list(IDS), "event": str(EVENT), "mask_files_written": 0,
                      "remaining_without_draft": 42, "training_allowed": False}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statement", required=True)
    parser.add_argument("--onsite-statement", required=True)
    args = parser.parse_args()
    record(args.statement, args.onsite_statement)

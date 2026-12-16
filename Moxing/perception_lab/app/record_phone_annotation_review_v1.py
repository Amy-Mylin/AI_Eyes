"""记录用户对新原片四张局部标签的明确批准，保留几何和掩膜。"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from annotation_pilot_v1 import annotation_content_hash, review_is_current

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phone_annotation_pilot_20261104"
OUT = ROOT / "results/phone_annotation_pilot_20261104"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    evidence = OUT / "human_review_first_four_20261104.json"
    if evidence.exists():
        raise FileExistsError("已记录批准，不覆盖")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    assert [x["id"] for x in manifest["items"]] == [f"N04A0{i}" for i in range(1, 5)]
    inputs = []
    for item in manifest["items"]:
        path = ROOT / item["annotation"]
        a = json.loads(path.read_text(encoding="utf-8"))
        assert a["human_review"]["status"] == "pending" and not a["is_human_ground_truth"]
        assert sha(path) == item["annotation_sha256"]
        assert sha(ROOT / item["mask"]) == item["mask_sha256"]
        inputs.append((item, path, a, path.read_bytes()))
    recorded = datetime.now(timezone.utc).isoformat()
    event = {
        "event": "explicit_user_phone_first4_approval", "statement": "4张均通过（已看过）",
        "source": "本聊天request_user_input_async回复call_8d3a1c3bee4d47e08047774ae581fa9f，项目0",
        "recorded_at_UTC": recorded, "reviewer": "项目用户", "reviewer_count": 1,
        "scope": "N04A01～04当前局部标签及已展示忽略区；不扩大为整图精标、未标椅脚批准或模型质量通过",
        "mask_or_geometry_changed": False, "training_allowed_by_this_event": False, "records": [],
    }
    revisions = DATA / "annotations/revisions"
    revisions.mkdir(exist_ok=True)
    for item, path, a, before in inputs:
        sid = item["id"]
        (revisions / f"{sid}_before_user_approval_{sha(path)[:12]}.json").write_bytes(before)
        digest = annotation_content_hash(a)
        a["human_review"] = {
            "status": "approved", "reviewer": event["reviewer"], "reviewer_count": 1,
            "reviewed_at": recorded, "statement": event["statement"], "source": event["source"],
            "scope": event["scope"], "approved_content_sha256": digest,
            "approved_mask_sha256": item["mask_sha256"], "independent_second_reviewer": False,
            "event": evidence.relative_to(ROOT).as_posix(),
        }
        a.update(status="human_reviewed_assistant_annotation", is_human_ground_truth=True,
                 ground_truth_scope="用户单人复核的局部监督；255与未标对象排除，非专业双人整图真值")
        for row in a["regions"] + a["risk_regions"]:
            row["review_status"] = "approved_by_user"
            if "metric_status" in row:
                row["metric_status"] = "not_scored_requires_prediction_mapping"
        assert review_is_current(a)
        save(path, a)
        item.update(human_review="approved", annotation_sha256=sha(path))
        event["records"].append({"id": sid, "approved_content_sha256": digest,
                                 "mask_sha256": item["mask_sha256"],
                                 "annotation_sha256_after_review": sha(path)})
        lm_path = DATA / "labelme_exports" / f"{sid}.json"
        lm = json.loads(lm_path.read_text(encoding="utf-8"))
        lm["flags"] = {"human_review_pending": False, "human_review_approved": True}
        for shape in lm["shapes"]:
            shape["flags"] = dict(lm["flags"])
        save(lm_path, lm)
    save(evidence, event)
    manifest.update(human_review="approved", approval_event=evidence.relative_to(ROOT).as_posix())
    save(DATA / "manifest.json", manifest)
    p = DATA / "label_schema.json"
    schema = json.loads(p.read_text(encoding="utf-8"))
    schema.update(status="human_reviewed_local_supervision", human_ground_truth=True,
                  reviewed_sample_ids=[x["id"] for x in manifest["items"]], review_scope=event["scope"])
    save(p, schema)
    p = OUT / "review.html"
    text = p.read_text(encoding="utf-8").replace("，待人工复核", "，用户单人复核通过")
    text = text.replace("全部为助手草稿，不能视为人工真值。", "用户已明确回复“4张均通过（已看过）”，当前4张局部标签获单人批准；预览图保留生成时的待审字样。")
    text = text.replace("请集中指出通过图号或修改位置，未看过写未复核。", "本轮复核已完成，批准不覆盖灰色未标区域或模型质量。")
    p.write_text(text, encoding="utf-8")
    print(json.dumps({"new_human_approved": 4, "total_human_approved": 32,
                      "paper_box_approved_positive_images": 2, "mask_changes": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()

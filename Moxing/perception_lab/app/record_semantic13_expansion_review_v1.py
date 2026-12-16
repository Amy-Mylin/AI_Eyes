"""记录本聊天对新增24张的明确真人批准，不扩大到训练或模型质量。"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from annotation_pilot_v1 import annotation_content_hash, rasterize, review_is_current

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/semantic13_expansion_v1"
OUT = ROOT / "results/semantic13_expansion_v1"
STATEMENT = "可以，我检查过了，没有问题"
SOURCE = "本主控聊天request_user_input_async回复：call_c028894fbb544c8991e4af95116018b8，项目0"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    event_path = OUT / "human_review_new24_20261103.json"
    if event_path.exists():
        raise FileExistsError("已经记录本次批准，不覆盖")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["items"]) == 24 and manifest["human_review"] == "pending"
    inputs = []
    for item in manifest["items"]:
        path = ROOT / item["annotation"]
        a = json.loads(path.read_text(encoding="utf-8"))
        assert a["human_review"]["status"] == "pending" and not a["is_human_ground_truth"]
        assert sha(path) == item["annotation_sha256"]
        assert sha(ROOT / item["mask"]) == item["mask_sha256"]
        work = Image.open(ROOT / item["parent"]["image"]["path"])
        assert np.array_equal(rasterize(a, work.size), np.asarray(Image.open(ROOT / item["mask"])))
        inputs.append((item, path, a, path.read_bytes()))
    recorded = datetime.now(timezone.utc).isoformat()
    event = {
        "event": "explicit_user_semantic13_new24_approval", "statement": STATEMENT,
        "source": SOURCE, "recorded_at_UTC": recorded,
        "timestamp_scope": "系统记账时间，不推测实际看图时间或耗时",
        "reviewer": "项目用户", "reviewer_count": 1,
        "approval_scope": "当前新增24张十三类标签、保留类别和已展示的忽略区；原四张不重记",
        "training_allowed_by_this_event": False, "mask_or_geometry_changed_by_review": False,
        "paper_box_positive_images": 0, "records": [],
    }
    revisions = DATA / "annotations/revisions"
    revisions.mkdir(exist_ok=True)
    for item, path, a, before in inputs:
        sid = item["id"]
        digest = annotation_content_hash(a)
        (revisions / f"{sid}_before_approval_{hashlib.sha256(before).hexdigest()[:12]}.json").write_bytes(before)
        a["human_review"] = {
            "status": "approved", "reviewer": "项目用户", "reviewer_count": 1,
            "reviewed_at": recorded, "statement": STATEMENT, "source": SOURCE,
            "scope": event["approval_scope"], "approved_content_sha256": digest,
            "approved_semantic_content_sha256": digest, "approved_mask_sha256": item["mask_sha256"],
            "independent_second_reviewer": False,
            "event": event_path.relative_to(ROOT).as_posix(),
        }
        a.update(status="human_reviewed_assistant_annotation", is_human_ground_truth=True,
                 ground_truth_scope="用户单人复核助手派生十三类标签；排除255和未标区域，非专业双人精标或模型质量验收")
        for region in a["regions"] + a.get("risk_regions", []):
            region["review_status"] = "approved_by_user"
            if "metric_status" in region:
                region["metric_status"] = "not_scored_requires_prediction_mapping"
        assert review_is_current(a)
        save(path, a)
        item["annotation_sha256"] = sha(path)
        item["human_review"] = "approved"
        event["records"].append({"id": sid, "approved_content_sha256": digest,
                                 "mask_sha256": item["mask_sha256"],
                                 "annotation_before_sha256": hashlib.sha256(before).hexdigest(),
                                 "annotation_sha256_after_review": sha(path)})
        lm_path = DATA / "labelme_exports" / f"{sid}.json"
        lm = json.loads(lm_path.read_text(encoding="utf-8"))
        lm["flags"] = {"human_review_pending": False, "human_review_approved": True}
        for shape in lm["shapes"]:
            shape["flags"] = dict(lm["flags"])
        save(lm_path, lm)
    save(event_path, event)
    manifest.update(human_review="approved", approval_event=event_path.relative_to(ROOT).as_posix())
    save(DATA / "manifest.json", manifest)
    schema_path = DATA / "label_schema_draft.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema.update(status="human_reviewed_pilot_schema", human_ground_truth=True,
                  reviewed_sample_ids=[x["id"] for x in manifest["items"]],
                  review_scope=event["approval_scope"], training_allowed=False)
    save(schema_path, schema)
    readiness_path = OUT / "readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    readiness.update(human_approved_images=28, new_approved=24, new_pending=0,
                     approval_event=event_path.relative_to(ROOT).as_posix())
    readiness["blockers"] = ["纸箱正例0，完整十三类监督未覆盖"]
    readiness["independent_test_limitation"] = "独立场景尚缺，仅限制泛化验收，不阻止有界开发或工程链路检查"
    save(readiness_path, readiness)
    html_path = OUT / "review.html"
    text = html_path.read_text(encoding="utf-8")
    text = text.replace("助手草稿，待复核", "用户单人复核通过")
    text = text.replace("新增24张待人工复核", "新增24张已获用户复核")
    text = text.replace("这是训练标签草稿，不是模型识别结果。", "这批标签已获用户单人复核，不是模型识别结果。")
    text = text.replace("请看完后集中回复通过的图号和需要修改的位置；未看过写“未复核”。这次请求仅针对新增24张语义，旧四张不重复批准。没有你的实际复核，不能进入对应训练标签。", "用户已明确回复“可以，我检查过了，没有问题”，当前新增24张均通过单人复核。类别、轮廓、忽略与掩膜未改；本批准不代表纸箱能力、模型质量或完整训练已经通过。")
    html_path.write_text(text, encoding="utf-8")
    print(json.dumps({"new_approved": 24, "total_approved": 28, "masks_changed": False,
                      "training_allowed_by_event": False, "evidence": str(event_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

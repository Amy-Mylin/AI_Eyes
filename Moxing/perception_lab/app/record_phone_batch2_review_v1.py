"""把本批六张的明确人工批准绑定到当前几何；不改掩膜。"""

from datetime import datetime, timezone
from pathlib import Path
import copy

from annotation_pilot_v1 import annotation_content_hash, review_is_current
from e13_preserved_development_v1 import ROOT, read, save, sha

DATA = ROOT / "data/phone_annotation_batch2_20261104"
OUT = ROOT / "results/phone_annotation_batch2_20261104"


def main():
    evidence = OUT / "human_review_batch6_20261104.json"
    assert not evidence.exists(), "批准已记录，禁止覆盖"
    manifest = read(DATA / "manifest.json")
    old = read(ROOT / "configs/e13_preserved_development_v1/contract.json")
    old_bindings = {x["id"]: {k: sha(ROOT / x[k]) for k in x["binding"]} for x in old["items"]}
    assert all(old_bindings[x["id"]] == x["binding"] for x in old["items"])
    assert [x["id"] for x in manifest["items"]] == [f"N04B{i:02d}" for i in range(1, 7)]
    assert manifest["items"][4]["annotation_revision"].startswith("r2d")
    assert manifest["items"][5]["annotation_revision"].startswith("r3")
    assert read(OUT / "arrow_feedback_20261104/revision_checks.json")["passed"]
    inputs = []
    for item in manifest["items"]:
        path = ROOT / item["annotation"]
        a = read(path)
        assert a["human_review"]["status"] == "pending" and not a["is_human_ground_truth"]
        assert sha(path) == item["annotation_sha256"]
        assert sha(ROOT / item["mask"]) == item["mask_sha256"]
        assert sha(ROOT / item["working_image"]) == item["working_sha256"]
        inputs.append((item, path, a, path.read_bytes()))
    recorded = datetime.now(timezone.utc).isoformat()
    event = {
        "event": "explicit_user_phone_batch6_approval", "statement": "本批6张均通过（已看过）",
        "source": "本聊天request_user_input_async回复call_37481ca177334320b1d5c56d92abbf22，项目0",
        "recorded_at_UTC": recorded, "reviewer": "项目用户", "reviewer_count": 1,
        "scope": "N04B01～06当前局部标签，B05 r2d、B06 r3；255排除，非整图精标或模型质量通过",
        "mask_or_geometry_changed": False, "training_allowed_by_this_event": False,
        "training_scope_note": "像素批准与本轮36+2有界训练合同分别记录", "records": [],
    }
    revisions = DATA / "annotations/revisions"
    revisions.mkdir(exist_ok=True)
    for item, path, a, before in inputs:
        sid = item["id"]
        before_sha = sha(path)
        backup = revisions / f"{sid}_before_user_approval_{before_sha[:12]}.json"
        backup.write_bytes(before)
        content = annotation_content_hash(a)
        a["human_review"] = {
            "status": "approved", "reviewer": event["reviewer"], "reviewer_count": 1,
            "reviewed_at": recorded, "statement": event["statement"], "source": event["source"],
            "scope": event["scope"], "approved_content_sha256": content,
            "approved_mask_sha256": item["mask_sha256"], "independent_second_reviewer": False,
            "event": evidence.relative_to(ROOT).as_posix(),
        }
        a.update(status="human_reviewed_assistant_annotation", is_human_ground_truth=True,
                 ground_truth_scope="用户单人复核的局部监督；255与未标对象排除，非专业双人整图真值")
        for row in a["regions"] + a["risk_regions"]:
            row["review_status"] = "approved_by_user"
            if "metric_status" in row:
                row["metric_status"] = "not_scored_requires_prediction_mapping"
        assert review_is_current(a) and annotation_content_hash(a) == content
        save(path, a)
        assert sha(ROOT / item["mask"]) == item["mask_sha256"]
        item.update(status="human_reviewed_assistant_annotation", human_review="approved",
                    annotation_sha256=sha(path))
        event["records"].append({"id": sid, "approved_content_sha256": content,
            "mask_sha256": item["mask_sha256"], "annotation_sha256_after_review": sha(path),
            "annotation_sha256_before_review": before_sha, "backup": backup.relative_to(ROOT).as_posix(),
            "revision": item.get("annotation_revision", "original")})
        p = DATA / "labelme_exports" / f"{sid}.json"
        lm = read(p)
        shapes_before = copy.deepcopy(lm["shapes"])
        lm["flags"].update(human_review_pending=False, human_review_approved=True)
        for shape in lm["shapes"]:
            shape["flags"].update(human_review_pending=False, human_review_approved=True)
        assert all({k: v for k, v in a.items() if k != "flags"} ==
                   {k: v for k, v in b.items() if k != "flags"}
                   for a, b in zip(shapes_before, lm["shapes"]))
        save(p, lm)
    save(evidence, event)
    manifest.update(human_review="approved", approval_event=evidence.relative_to(ROOT).as_posix())
    save(DATA / "manifest.json", manifest)
    p = DATA / "label_schema.json"
    schema = read(p)
    schema.update(status="human_reviewed_local_supervision", human_ground_truth=True,
                  reviewed_sample_ids=[x["id"] for x in manifest["items"]], review_scope=event["scope"])
    save(p, schema)
    notice = ("<p class='note'><strong>当前状态：本批6张已获用户单人批准。</strong>"
              "原话“本批6张均通过（已看过）”；绑定B05 r2d、B06 r3。"
              "几何与掩膜未改，灰色255继续排除。下方修订过程与预览保留生成时状态，"
              "历史待审字样不代表当前未批准。旧32张不重审。"
              "<a href='human_review_batch6_20261104.json'>批准依据与摘要</a></p>")
    for name in ["review.html", "review_B05_B06_r2.html", "review_N04B06_r3.html"]:
        p = OUT / name
        text = p.read_text(encoding="utf-8")
        # 历史段落原样保留，并把当前状态放在所有历史内容之前。
        position = text.index("</style>") + len("</style>")
        p.write_text(text[:position] + notice + "<p>以下为历史修订事实与原预览：</p>" + text[position:], encoding="utf-8")
    assert all({k: sha(ROOT / x[k]) for k in x["binding"]} == old_bindings[x["id"]] for x in old["items"])
    save(OUT / "approval_checks.json", {"passed": True, "new_approved": 6, "total_approved": 38,
         "old32_bytes_unchanged": True, "geometry_changes": 0, "mask_changes": 0,
         "approval_sha256": sha(evidence), "training_allowed_by_this_check": False})
    print("批准已绑定：新增6张，累计38张；旧32、几何及掩膜不变。")


if __name__ == "__main__":
    main()

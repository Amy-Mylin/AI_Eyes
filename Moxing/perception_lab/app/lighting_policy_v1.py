"""首轮主训的两帧光照用途检查；不授予标签批准或完整训练准入。"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "configs/training_pilot_v1/lighting_policy_v1.json"
USAGE = ROOT / "data/campus_annotation_batch2_v1/sample_usage_v1.json"
OUT = ROOT / "results/training_preflight_v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_policy(root=ROOT):
    policy = read(root / "configs/training_pilot_v1/lighting_policy_v1.json")
    proof = policy["confirmation_event"]
    event = read(root / proof["path"])
    if (policy.get("status") != "user_confirmed" or policy.get("scope") != "first_primary_training_round_only"
            or sha(root / proof["path"]) != proof["sha256"] or event.get("event") != "explicit_user_policy_confirmation"
            or event.get("statement_verbatim") != "可以，就按你说的" or event.get("label_approval") is not False):
        raise ValueError("光照用途策略缺少有效的本次用户确认")
    return policy


def file_identity(item, role, root):
    value = item.get("source" if role == "source" else "working_image", item.get("image") if role == "working_image" else None)
    if isinstance(value, dict):
        path, declared = value.get("path"), value.get("sha256")
    else:
        path = value
        declared = item.get("source_sha256" if role == "source" else "working_sha256")
        declared = declared or item.get("binding", {}).get("source" if role == "source" else "image")
    actual = sha(root / path) if path and (root / path).is_file() else None
    return actual, declared, bool(actual and declared and actual != declared)


def audit_selection(items, root=ROOT):
    """按ID/candidate/实际PNG摘要识别精确两帧；不按视频族或亮度阈值扩张排除。"""
    root = Path(root)
    policy = load_policy(root)
    restricted = policy["restricted_samples"]
    blockers, matched = [], []
    for item in items:
        source, source_claim, source_changed = file_identity(item, "source", root)
        working, working_claim, working_changed = file_identity(item, "working_image", root)
        matches = [r for r in restricted if item.get("id") == r["id"] or item.get("candidate_id") == r["candidate_id"]
                   or source in {r["source"]["sha256"], r["working_image"]["sha256"]}
                   or working in {r["source"]["sha256"], r["working_image"]["sha256"]}]
        if not matches:
            continue
        ids = {r["id"] for r in matches}
        if len(ids) != 1:
            blockers.append({"code":"lighting_policy_sample_identity_mismatch","sample_id":item.get("id")})
            continue
        rule = matches[0]
        if (source_changed or working_changed or source != rule["source"]["sha256"]
                or working != rule["working_image"]["sha256"]):
            blockers.append({"code":"lighting_policy_sample_identity_mismatch","sample_id":item.get("id"),"policy_sample_id":rule["id"]})
            continue
        matched.append({"sample_id":item.get("id"),"policy_sample_id":rule["id"],"candidate_id":rule["candidate_id"],
                        "source_sha256":source,"working_sha256":working,"primary_training_policy_permitted":False})
        if item.get("split") == "train" or item.get("requested_use") == "primary_training":
            blockers.append({"code":"lighting_policy_primary_training_excluded","sample_id":item.get("id"),
                             "policy_sample_id":rule["id"],"candidate_id":rule["candidate_id"],
                             "reason":"用户已确认：此精确帧暂不进入首轮主训，保留困难观察/后续开发失败回归候选"})
    return {"scope":"lighting_constraint_only_first_primary_round","policy_status":"user_confirmed",
            "blocked":bool(blockers),"blockers":blockers,"matched_restricted_samples":matched,
            "training_authorized_by_this_audit":False,
            "prerequisites":"没有光照阻断也仍需人审/许可/划分/配置准入；当前新6仍pending",
            "regression_scope":"已批准标签可作开发失败回归；新独立泛化/最终验收另需训练隔离来源组",
            "policy_sha256":sha(root / "configs/training_pilot_v1/lighting_policy_v1.json")}


def self_test():
    usage = read(USAGE)
    protected = usage["protected_files_before_sha256"]
    tests = []
    for sid in ("C08", "C09"):
        item = copy.deepcopy(next(x for x in usage["items"] if x["id"] == sid))
        item["split"] = "train"
        result = audit_selection([item])
        tests.append({"case":sid+"_actual_frame_mistakenly_in_train","pass":result["blocked"] and any(
            x["code"]=="lighting_policy_primary_training_excluded" for x in result["blockers"]),"blockers":result["blockers"]})
    renamed = copy.deepcopy(next(x for x in usage["items"] if x["id"] == "C09"))
    renamed.update(id="RENAMED_SAME_FRAME",candidate_id="RENAMED",split="train")
    result = audit_selection([renamed])
    tests.append({"case":"same_frame_renamed_still_restricted","pass":result["blocked"],"blockers":result["blockers"]})
    mismatch = copy.deepcopy(next(x for x in usage["items"] if x["id"] == "C08"))
    mismatch["working_sha256"] = "0"*64
    tests.append({"case":"restricted_frame_binding_mismatch_rejected","pass":audit_selection([mismatch])["blocked"]})
    candidates = [dict(x,split="train") for x in usage["items"] if x["id"] in {"C05","C06","C07","C10"}]
    tests.append({"case":"four_other_candidates_not_lighting_blocked_or_approved","pass":not audit_selection(candidates)["blocked"]
        and all(x["human_review_status"]=="pending" and not x["primary_training_allowed"] for x in candidates)})
    c04 = next(x for x in read(ROOT/"data/campus_annotation_pilot_v1/manifest.json")["items"] if x["id"]=="C04")
    tests.append({"case":"C04_not_automatically_excluded_for_darkness_or_ignore","pass":not audit_selection([dict(c04,split="train")])["blocked"]})
    frozen = read(ROOT/"data/xiamen_capture_v1/annotation_candidates/phone_originals_v1_manifest.json")["items"]
    excluded_candidates = {x["candidate_id"] for x in usage["items"] if x["id"] in {"C08","C09"}}
    for family in ("V007","V008"):
        row = next(x for x in frozen if x["source_id"]==family and x["id"] not in excluded_candidates)
        other = {"id":"OTHER_FRAME_"+family,"candidate_id":row["id"],"source":row["path"],"working_image":row["path"],
                 "source_sha256":row["sha256"],"working_sha256":row["sha256"],"split":"train"}
        tests.append({"case":"not_entire_"+family+"_video_excluded","pass":not audit_selection([other])["blocked"]})
    current = audit_selection(usage["items"])
    tests.append({"case":"current_observation_and_candidate_uses_pass_lighting_only","pass":not current["blocked"]})
    from training_gate_v1 import audit, CONFIG
    legacy = read(CONFIG)
    campus_manifest = read(ROOT/"data/campus_annotation_batch2_v1/manifest.json")
    for sid in ("C08","C09"):
        source = next(x for x in campus_manifest["items"] if x["id"]==sid)
        item = {"id":sid,"candidate_id":source["candidate_id"],"split":"train","source":source["source"],
            "image":source["working_image"],"mask":f"data/campus_annotation_batch2_v1/masks/{sid}.png",
            "annotation":f"data/campus_annotation_batch2_v1/annotations/{sid}.json",
            "schema":"data/campus_annotation_batch2_v1/label_schema_draft.json",
            "provenance":"data/campus_annotation_batch2_v1/sample_usage_v1.json"}
        item["binding"] = {k:sha(ROOT/item[k]) for k in ("image","source","mask","annotation","schema","provenance")}
        changed = copy.deepcopy(legacy)
        changed["items"].append(item)
        integrated = audit(ROOT,changed,purpose="smoke_debug")
        lighting = [x for x in integrated["blockers"] if x["code"]=="lighting_policy_primary_training_excluded"]
        tests.append({"case":sid+"_integrated_gate_rejects_actual_misadmission","pass":integrated["blocked"] and bool(lighting),
                      "lighting_blockers":lighting})
    old = audit_selection(legacy["items"])
    full = audit(ROOT,legacy,purpose="smoke_debug")
    tests.append({"case":"existing_8_plus_2_membership_unaffected","pass":not old["blocked"] and not full["blocked"],
                  "train_ids":[x["id"] for x in legacy["items"] if x["split"]=="train"],
                  "val_ids":[x["id"] for x in legacy["items"] if x["split"]=="val"]})
    # 旧统一进度hash仅是当时快照；后续获授权的新批次会合法更新总数。
    protected_static={p:d for p,d in protected.items() if p!="data/xiamen_capture_v1/annotation_progress.json"}
    unchanged = all(sha(ROOT/path)==digest for path,digest in protected_static.items())
    tests.append({"case":"canonical_masks_feedback_manifest_materials_smoke_history_unchanged","pass":unchanged})
    return {"all_pass":all(x["pass"] for x in tests),"cases":tests,"current_usage_audit":current,
            "protected_files_unchanged":unchanged,"protected_count":len(protected_static),
            "old_global_progress_hash_scope":"historical_snapshot_only; not a permanent immutability assertion",
            "new_six_pending":6,"first_four_approved":4,"model_forward_calls":0,"optimizer_steps":0,
            "legacy_smoke_full_gate_blocked":full["blocked"],"helper_source_sha256":sha(Path(__file__))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    result=self_test() if args.self_test else audit_selection(read(USAGE)["items"])
    save(OUT/("lighting_policy_checks_v1.json" if args.self_test else "lighting_policy_current_audit_v1.json"),result)
    print(json.dumps({"all_pass":result.get("all_pass"),"blocked":result.get("blocked"),
                      "case_count":len(result.get("cases",[])),"model_forward_calls":0},ensure_ascii=False))
    raise SystemExit(0 if result.get("all_pass",not result.get("blocked",True)) else 2)

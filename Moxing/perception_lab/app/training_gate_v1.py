"""只读训练准入审计。既有人工复核与工程摘要分别绑定，不替用户批准标签。"""
import argparse
import copy
import hashlib
import json
import tempfile
from urllib.parse import unquote
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/training_preflight_v1"
CONFIG = ROOT / "configs/training_pilot_v1/admission.json"
PUBLIC_INPUTS = "results/xiamen_ns_v1/inputs.json"
PUBLIC_INPUTS_SHA256 = "5b876fe5e65b5ed1d85e383f29b7747c0e569e59851cc123af691121797e5700"
PILOT_NAMES = ["步行硬质表面候选", "车行道路", "自然地面", "台阶结构", "路沿或地面突变边缘候选",
               "静态实体", "人", "车辆", "植被物体", "其他明确背景"]


def canonical_page(value):
    return unquote(value or "").split("/wiki/")[-1].replace("_", " ")


def public_registry(root):
    value = read(root / PUBLIC_INPUTS)
    parent = {x["id"]: x["id"] for x in value["items"]}
    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k
    tokens = {}
    for row in value["items"]:
        # 同作者是保守分组政策，不证明同一拍摄场次；龙头路跨语言合并。
        place = row.get("place", "")
        place = "Longtou Road" if "龙头路" in place or "Longtou Road" in place else place
        for token in (("author", row.get("author")), ("place", place),
                      ("canonical", row.get("canonical_commons_file")), ("source_sha", row.get("original_sha256"))):
            if not token[1]:
                continue
            if token in tokens:
                parent[find(row["id"])] = find(tokens[token])
            tokens[token] = row["id"]
    for row in value["items"]:
        row["conservative_source_closure"] = find(row["id"])
        row["aliases"] = [d["removed_from_inference"] for d in value.get("duplicates", [])
                          if d.get("file_key") == row.get("canonical_commons_file")]
    return value


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def content_hash(annotation):
    # 与既有试标复核采用同一语义摘要，复核状态字段自身不算语义内容。
    value = copy.deepcopy({k: annotation[k] for k in (
        "sample_id", "schema_version", "coordinate_system", "regions", "risk_regions"
    )})
    for region in value["regions"] + value["risk_regions"]:
        region.pop("review_status", None)
        region.pop("metric_status", None)
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def taxonomy(schema):
    return {k: schema[k] for k in ("version", "ignore_id", "allowed_values", "classes")}


def independent_evidence_errors(evidence, record, sample_id):
    """独立采集证据必须覆盖此样本，并与来源字段逐项对应。"""
    errors = []
    if (evidence.get("kind") != "independent_capture_record" or evidence.get("verified") is not True
            or not evidence.get("reviewer") or not all(evidence.get(k) for k in (
                "recording_family", "location", "capture_date", "full_batch"))):
        errors.append("independent_capture_evidence_invalid")
    pairs = (("recording_family", "source_family"), ("location", "location"),
             ("full_batch", "capture_batch"), ("capture_date", "capture_date"))
    if any(not record.get(source) or evidence.get(proof) != record.get(source) for proof, source in pairs):
        errors.append("independent_capture_provenance_mismatch")
    if sample_id not in evidence.get("sample_ids", []):
        errors.append("independent_capture_sample_not_covered")
    return errors


def audit(root, config, purpose="formal_train", fixture=False):
    """返回用途明确的结论；不复制数据、不调用模型、不启动训练。"""
    if purpose not in {"formal_train", "smoke_debug", "development_pilot"}:
        raise ValueError("未知用途")
    root = Path(root).resolve()
    if fixture and not (root / "SYNTHETIC_FIXTURE_ONLY").is_file():
        raise ValueError("合成验证仅允许独立临时目录")
    errors, rows, excluded_findings = [], [], []
    current_excluded = False
    groups = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(Counter)
    split_counts = Counter()

    def fail(code, sample=None, detail=None):
        target = excluded_findings if current_excluded and sample is not None else errors
        target.append({"code": code, "sample_id": sample, "detail": detail})

    expected = config["taxonomy"]
    if not fixture and (root / "configs/training_pilot_v1/lighting_policy_v1.json").exists():
        from lighting_policy_v1 import audit_selection
        for blocker in audit_selection(config["items"], root)["blockers"]:
            fail(blocker["code"], blocker.get("sample_id"), blocker)
    registry = {"items": []}
    if not fixture:
        semantic = [(x.get("id"), x.get("name")) for x in expected.get("classes", [])]
        if (expected.get("version") != "pilot-v0.2" or expected.get("ignore_id") != 255
                or expected.get("allowed_values") != list(range(10)) + [255]
                or semantic != list(enumerate(PILOT_NAMES))):
            fail("fixed_pilot_taxonomy_mismatch")
        try:
            if sha(root / PUBLIC_INPUTS) != PUBLIC_INPUTS_SHA256:
                fail("seen_registry_changed")
            registry = public_registry(root)
        except (OSError, KeyError, ValueError) as exc:
            fail("seen_registry_unavailable", detail=str(exc))
    contract = config.get("training_contract")
    duplicates = [sid for sid, count in Counter(x["id"] for x in config["items"]).items() if count > 1]
    if duplicates:
        fail("duplicate_sample_id", detail=duplicates)
    if not contract:
        fail("training_contract_missing")
    else:
        try:
            contract_path = root / contract["path"]
            if sha(contract_path) != contract.get("sha256"):
                fail("training_configuration_changed")
            value = read(contract_path)
            if purpose == "formal_train" and value.get("purpose") != "formal_train":
                fail("formal_contract_purpose_mismatch")
            if purpose == "development_pilot":
                from development_pilot_contract_v1 import errors as development_contract_errors
                for error in development_contract_errors(value,root,config):fail(error["code"],detail=error["detail"])
            if purpose == "smoke_debug" and not fixture:
                required = {"purpose": "smoke_debug_only", "max_epochs": 1, "max_optimizer_steps": 8,
                            "batch": 1, "real_training_authorized_steps": 8,
                            "train": ["X04", "X05", "X06", "X07", "X08", "X13", "X17", "X22"],
                            "debug_validation": ["X01", "X14"], "final_test": []}
                if any(value.get(k) != v for k, v in required.items()):
                    fail("smoke_contract_limits_or_scope_changed")
                zero_fields = ("mosaic", "mixup", "cutmix", "copy_paste", "scale", "translate", "degrees",
                               "shear", "perspective", "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v", "erasing")
                if (any(value.get(k) != 0 for k in zero_fields) or value.get("input_hw") != [480, 640]
                        or value.get("mask_padding") != 255 or value.get("rgb_padding") != 114
                        or value.get("mask_interpolation") != "nearest" or value.get("full_frame_fit") is not True
                        or value.get("precision") != "FP32" or value.get("crop_fraction") != 1.0):
                    fail("smoke_transform_contract_changed")
                actual = {s: sorted(x["id"] for x in config["items"] if x["split"] == s)
                          for s in ("train", "val", "test")}
                if (actual["train"] != sorted(required["train"]) or actual["val"] != required["debug_validation"]
                        or actual["test"]):
                    fail("smoke_membership_mismatch", detail=actual)
        except (OSError, ValueError, KeyError) as exc:
            fail("training_contract_unreadable", detail=str(exc))
    for item in config["items"]:
        sid, split = item["id"], item["split"]
        current_excluded = split == "excluded_pending"
        row = {"id": sid, "split": split, "human_review_current": False}
        rows.append(row)
        if split not in {"train", "val", "test", "excluded_pending"}:
            fail("invalid_split", sid)
        # pending仍完整审计，但不能计入任何训练/验证覆盖。
        active = split in {"train", "val", "test"}
        files = {}
        try:
            for role in ("image", "mask", "annotation", "schema", "source", "provenance"):
                path = (root / item[role]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"目录外资源: {role}")
                files[role] = path
            row["files"] = {k: {"path": str(p), "sha256": sha(p)} for k, p in files.items()}
            for role, entry in row["files"].items():
                if item.get("binding", {}).get(role) != entry["sha256"]:
                    fail("binding_changed", sid, role)
            ann, schema = read(files["annotation"]), read(files["schema"])
            with Image.open(files["image"]) as im:
                wh, image_mode = im.size, im.mode
                rgb = np.asarray(im.convert("RGB"))
            with Image.open(files["mask"]) as im:
                mask_wh, mask_mode = im.size, im.mode
                mask = np.asarray(im)
            if wh != mask_wh:
                fail("dimension_mismatch", sid, {"image": wh, "mask": mask_wh})
            if mask_mode != "L" or mask.ndim != 2 or mask.dtype != np.uint8:
                fail("invalid_mask_encoding", sid, mask_mode)
            ids, counts = np.unique(mask, return_counts=True)
            pixels = {int(k): int(v) for k, v in zip(ids, counts)}
            if set(pixels) - set(expected["allowed_values"]):
                fail("invalid_class_id", sid, sorted(pixels))
            valid = int(mask.size - pixels.get(255, 0))
            if not valid:
                fail("all_ignore", sid)
            if taxonomy(schema) != expected or ann.get("schema_version") != expected["version"]:
                fail("schema_mismatch", sid)
            row.update(image_wh=wh, mask_wh=mask_wh, image_mode=image_mode,
                       mask_mode=mask_mode, total_pixels=int(mask.size), valid_pixels=valid,
                       ignore_pixels=pixels.get(255, 0), pixels_by_id=pixels)
            review = ann.get("human_review", {})
            current = (review.get("status") == "approved" and bool(review.get("reviewer"))
                       and bool(review.get("reviewed_at")) and ann.get("is_human_ground_truth") is True
                       and review.get("approved_content_sha256") == content_hash(ann))
            proof_path = item.get("approval_record")
            proof_ok = False
            if proof_path:
                proof = read(root / proof_path)
                allowed_event = "synthetic_fixture_approval" if fixture else "explicit_user_approval"
                matches = [x for x in proof.get("samples", []) if x.get("id") == sid]
                proof_ok = (proof.get("event") == allowed_event and bool(proof.get("reviewer"))
                            and bool(proof.get("scope")) and len(matches) == 1
                            and matches[0].get("approved_content_sha256") == content_hash(ann)
                            and matches[0].get("mask_sha256_at_approval") == sha(files["mask"])
                            and sha(root / proof_path) == item.get("approval_record_sha256"))
                row["approval"] = {"path": proof_path, "sha256": sha(root / proof_path),
                                   "scope": proof.get("scope"), "current": proof_ok}
            row["human_review_current"] = bool(current and proof_ok)
            if not row["human_review_current"]:
                fail("human_review_pending_or_changed", sid)
            provenance = read(files["provenance"])
            record = next((x for x in provenance["items"] if x["id"] == sid), {})
            if not fixture:
                # 消费旧权威记录，而不是仅相信新配置中的分组和seen声明。
                try:
                    source_manifest = root / record["source_manifest"]
                    if sha(source_manifest) != record["source_manifest_sha256"]:
                        fail("source_manifest_changed", sid)
                    original = next(x for x in read(source_manifest)["items"] if x["id"] == sid)
                    if (Path(original["source"]).as_posix() != Path(item["source"]).as_posix()
                            or Path(original["working_image"]).as_posix() != Path(item["image"]).as_posix()
                            or original["source_sha256"] != sha(files["source"])):
                        fail("source_manifest_relation_mismatch", sid)
                    public = [x for x in registry["items"] if x["id"] == sid
                              or x.get("original_sha256") == sha(files["source"])
                              or canonical_page(x.get("file_page")) == canonical_page(original.get("source_page"))
                              and bool(original.get("source_page"))
                              or str(item["source"]).replace("\\", "/") in x.get("aliases", [])]
                    if public:
                        declared_license = record.get("license", {})
                        if (declared_license.get("name") != original.get("license")
                                or declared_license.get("source") != original.get("license_url")
                                or declared_license.get("version") != original.get("license", "").split()[-1]):
                            fail("license_authority_mismatch", sid)
                        for p in public:
                            if (canonical_page(original.get("source_page")) != p["canonical_commons_file"]
                                    or original["source_sha256"] != p["original_sha256"]):
                                fail("public_authority_relation_mismatch", sid)
                            if active:
                                groups[("authority_public_closure", p["conservative_source_closure"])][split].append(sid)
                            if active and split == "test":
                                fail("seen_authority_source_is_not_independent_test", sid)
                        row["seen_authority_matches"] = [{"id": p["id"], "canonical_commons_file": p["canonical_commons_file"],
                                                          "aliases": p["aliases"], "closure": p["conservative_source_closure"]} for p in public]
                    if original.get("source_video_sha256"):
                        phone = read(root / "data/xiamen_capture_v1/phone_source_registry.json")
                        family = next(x for x in phone["recording_families"] if x["id"] == original["source_id"])
                        if original["source_video_sha256"] not in {family.get("preferred_sha256"), family.get("wechat_sha256")}:
                            fail("recording_family_relation_mismatch", sid)
                        if active:
                            for kind in ("source_family_id", "leakage_group"):
                                groups[("authority_phone_" + kind, family[kind])][split].append(sid)
                        row["recording_family_authority"] = family
                except (OSError, KeyError, ValueError, StopIteration) as exc:
                    fail("source_authority_incomplete", sid, str(exc))
            if record.get("source_sha256") and sha(files["source"]) != record["source_sha256"]:
                fail("source_manifest_checksum_mismatch", sid)
            # 来源分组与使用许可来自单独记录；仅改变CLI split不能生成这些证据。
            for field in ("source_family", "location", "room", "capture_batch", "leakage_group"):
                value = record.get(field)
                if not value:
                    if active:
                        fail("provenance_incomplete", sid, field)
                elif active:
                    groups[(field, str(value))][split].append(sid)
            license_info = record.get("license", {})
            license_ok = all(license_info.get(k) for k in ("name", "version", "source", "scope"))
            if active and not license_ok:
                fail("license_incomplete", sid)
            if active and license_info.get("local_research_allowed") is not True:
                fail("local_use_not_verified", sid)
            if active and split == "test" and record.get("seen_in_development") is not False:
                fail("seen_sample_is_not_independent_test", sid)
            if active and purpose == "formal_train" and split in {"val", "test"}:
                if record.get("independent_evaluation_verified") is not True:
                    fail("independent_evaluation_unverified", sid)
            if active and purpose == "formal_train" and not fixture:
                if record.get("actual_recording_session_known") is not True:
                    fail("recording_session_not_verified_for_formal_train", sid)
                if split in {"val", "test"}:
                    proof = record.get("independent_capture_evidence", {})
                    try:
                        evidence = read(root / proof["path"])
                        if sha(root / proof["path"]) != proof["sha256"]:
                            fail("independent_capture_evidence_invalid", sid)
                        for code in independent_evidence_errors(evidence, record, sid):
                            fail(code, sid)
                    except (KeyError, OSError, ValueError):
                        fail("independent_capture_evidence_missing", sid)
            if active:
                split_counts[split] += 1
                coverage[split].update({k: v for k, v in pixels.items() if k != 255})
                # 源文件、工作图字节与解码像素同时查重，避免改名/重编码跨集合。
                for key in ("source", "image"):
                    groups[(key + "_sha256", sha(files[key]))][split].append(sid)
                pixel_sha = hashlib.sha256(str(wh).encode() + rgb.tobytes()).hexdigest()
                groups[("decoded_rgb_sha256", pixel_sha)][split].append(sid)
                if record.get("source_identity"):
                    groups[("source_identity", record["source_identity"])][split].append(sid)
            row["provenance"] = record
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            fail("unreadable_or_incomplete_bundle", sid, str(exc))
    current_excluded = False
    for (kind, token), membership in groups.items():
        if len(membership) > 1:
            fail("cross_split_leakage", detail={"kind": kind, "token": token, "splits": dict(membership)})
    for split in ("train", "val") + (("test",) if purpose == "formal_train" else ()):
        if not split_counts[split]:
            fail("missing_" + split)
    missing = {s: sorted(set(range(10)) - set(coverage[s])) for s in ("train", "val", "test")}
    if purpose == "formal_train":
        for split in ("train", "val", "test"):
            if missing[split]:
                fail("class_coverage_missing", detail={"split": split, "ids": missing[split]})
        if config.get("representative_coverage_verified") is not True:
            fail("representative_coverage_unverified")
    init = config.get("initialization", {})
    if not all(init.get(k) for k in ("path", "sha256", "source", "license", "license_version", "scope")):
        fail("initialization_provenance_incomplete")
    elif sha(root / init["path"]) != init["sha256"]:
        fail("initialization_changed")
    elif not fixture:
        manifest = read(root / "models/manifest.json")
        authoritative = next((x for x in manifest["models"] if x["file"] == init["path"]), None)
        if not authoritative or any(init.get(k) != authoritative.get(key) for k, key in (
                ("path", "file"), ("sha256", "sha256"), ("source", "source"), ("license", "license"))):
            fail("initialization_authority_mismatch")
    return {"purpose": purpose, "blocked": bool(errors), "eligible_for_requested_purpose": not errors,
            "training_started": False, "optimizer_steps": 0, "fixture_only": fixture,
            "independent_generalization_claim": False, "items": rows, "blockers": errors,
            "excluded_item_findings": excluded_findings,
            "split_counts": dict(split_counts), "class_pixels_by_split": dict(coverage),
            "missing_class_ids": missing, "pixel_denominator": "原始同尺寸mask；255排除；草稿统计不是训练许可",
            "engineering_binding": "当前文件快照绑定既有人审证据，不新增人工批准；任一文件变化需重新工程审计",
            "sample_count_rule": "200～300为正式小试工作量参考，不作为固定数量阈值"}


def self_test():
    """合成批准仅存在于TemporaryDirectory，绝不写入真实样本库。"""
    with tempfile.TemporaryDirectory(prefix="ai_eyes_gate_") as temp:
        root = Path(temp)
        (root / "SYNTHETIC_FIXTURE_ONLY").touch()
        schema = {"version": "fixture-v1", "ignore_id": 255,
                  "allowed_values": list(range(10)) + [255],
                  "classes": [{"id": i, "name": str(i)} for i in range(10)]}
        save(root / "schema.json", schema)
        (root / "init.bin").write_bytes(b"synthetic untrained initialization")
        save(root / "contract.json", {"purpose": "formal_train"})
        config = {"taxonomy": schema, "items": [], "representative_coverage_verified": True,
                  "training_contract": {"path": "contract.json", "sha256": sha(root / "contract.json")},
                  "initialization": {"path": "init.bin", "sha256": sha(root / "init.bin"),
                                     "source": "fixture", "license": "fixture", "license_version": "1", "scope": "synthetic test"}}
        provenance = {"items": []}
        for j, split in enumerate(("train", "val", "test")):
            sid = "F" + str(j)
            image = np.full((4, 5, 3), j * 60, np.uint8)
            mask = np.tile(np.arange(10, dtype=np.uint8), 2).reshape(4, 5)
            Image.fromarray(image).save(root / (sid + ".png"))
            Image.fromarray(mask).save(root / (sid + "_mask.png"))
            ann = {"sample_id": sid, "schema_version": "fixture-v1", "coordinate_system": "fixture",
                   "regions": [], "risk_regions": [], "is_human_ground_truth": True}
            ann["human_review"] = {"status": "approved", "reviewer": "SYNTHETIC TEST ONLY",
                                   "reviewed_at": "fixture", "approved_content_sha256": content_hash(ann)}
            save(root / (sid + ".json"), ann)
            proof = {"event": "synthetic_fixture_approval", "reviewer": "SYNTHETIC TEST ONLY", "scope": "fixture",
                     "samples": [{"id": sid, "approved_content_sha256": content_hash(ann),
                                  "mask_sha256_at_approval": sha(root / (sid + "_mask.png"))}]}
            save(root / (sid + "_proof.json"), proof)
            provenance["items"].append({"id": sid, **{k: sid for k in (
                "source_family", "location", "room", "capture_batch", "leakage_group")},
                "license": {"name": "fixture", "version": "1", "source": "fixture", "scope": "test", "local_research_allowed": True},
                "seen_in_development": False, "independent_evaluation_verified": True})
            config["items"].append({"id": sid, "split": split, "image": sid + ".png", "source": sid + ".png",
                "mask": sid + "_mask.png", "annotation": sid + ".json", "schema": "schema.json", "provenance": "provenance.json",
                "approval_record": sid + "_proof.json", "approval_record_sha256": sha(root / (sid + "_proof.json"))})
        save(root / "provenance.json", provenance)

        def bind(c):
            for item in c["items"]:
                item["binding"] = {k: sha(root / item[k]) for k in ("image", "mask", "annotation", "schema", "source", "provenance")}
        bind(config)
        baseline = audit(root, config, fixture=True)
        tests = [{"case": "positive_complete_synthetic", "pass": not baseline["blocked"]}]

        def check(name, code, mutate, restore=None):
            c = copy.deepcopy(config)
            mutate(c)
            result = audit(root, c, fixture=True)
            tests.append({"case": name, "expected_code": code,
                          "pass": result["blocked"] and any(x["code"] == code for x in result["blockers"])})
            if restore:
                restore()

        ann_path = root / "F0.json"
        original = ann_path.read_bytes()
        def change_ann(c, pending=False):
            ann = read(ann_path)
            if pending:
                ann["human_review"]["status"] = "pending"
            else:
                ann["regions"].append({"class_id": 1, "points": [[1, 1]]})
            save(ann_path, ann)
            bind(c)
        check("pending", "human_review_pending_or_changed", lambda c: change_ann(c, True), lambda: ann_path.write_bytes(original))
        check("semantic_edit_after_approval", "human_review_pending_or_changed", change_ann, lambda: ann_path.write_bytes(original))
        mask_path = root / "F0_mask.png"
        mask_bytes = mask_path.read_bytes()
        for name, value, size, code in (("mask_edit", 2, (4, 5), "human_review_pending_or_changed"),
                                       ("invalid_id", 42, (4, 5), "invalid_class_id"),
                                       ("wrong_dimensions", 0, (3, 5), "dimension_mismatch"),
                                       ("all_ignore", 255, (4, 5), "all_ignore")):
            def edit_mask(c, value=value, size=size):
                Image.fromarray(np.full(size, value, np.uint8)).save(mask_path)
                bind(c)
            check(name, code, edit_mask, lambda: mask_path.write_bytes(mask_bytes))
        check("image_changed_after_binding", "binding_changed", lambda c: c["items"][0]["binding"].update(image="0" * 64))
        check("same_source_copy_split", "cross_split_leakage", lambda c: (c["items"][1].update(source="F0.png"), bind(c)))
        p0 = copy.deepcopy(provenance)
        def change_provenance(c, kind):
            p = copy.deepcopy(p0)
            if kind == "batch": p["items"][1]["capture_batch"] = "F0"
            if kind == "seen": p["items"][2]["seen_in_development"] = True
            if kind == "license": p["items"][0]["license"] = {}
            if kind == "independent": p["items"][1]["independent_evaluation_verified"] = False
            save(root / "provenance.json", p)
            bind(c)
        for name, kind, code in (("same_batch_different_files", "batch", "cross_split_leakage"),
                                 ("seen_test", "seen", "seen_sample_is_not_independent_test"),
                                 ("missing_license", "license", "license_incomplete"),
                                 ("no_independent_val", "independent", "independent_evaluation_unverified")):
            check(name, code, lambda c, kind=kind: change_provenance(c, kind), lambda: save(root / "provenance.json", p0))
        check("missing_val", "missing_val", lambda c: c["items"][1].update(split="train"))
        check("schema_mismatch", "schema_mismatch", lambda c: c["taxonomy"].update(version="wrong"))
        check("contract_removed", "training_contract_missing", lambda c: c.pop("training_contract"))
        check("duplicate_excluded_and_active", "duplicate_sample_id",
              lambda c: c["items"].append(dict(c["items"][0], split="excluded_pending")))
        result = {"all_pass": all(t["pass"] for t in tests), "cases": tests,
                  "positive_fixture_only": True, "real_approvals_created": 0, "temporary_files_removed_on_return": True}
    if CONFIG.exists():
        real = read(CONFIG)
        cases = []
        changed = copy.deepcopy(real)
        changed.pop("training_contract", None)
        cases.append(("real_contract_removed", changed, "training_contract_missing"))
        changed = copy.deepcopy(real)
        campus = next(x for x in changed["items"] if x["id"] == "C01")
        changed["items"].append(dict(campus, split="train"))
        cases.append(("real_duplicate_pending_campus_train", changed, "duplicate_sample_id"))
        changed = copy.deepcopy(real)
        for item in changed["items"]:
            if item["id"] == "X01": item["split"] = "train"
            if item["id"] == "X13": item["split"] = "val"
        cases.append(("real_swap_X01_X13", changed, "smoke_membership_mismatch"))
        for name, changed, code in cases:
            observed = audit(ROOT, changed, purpose="smoke_debug")
            result["cases"].append({"case": name, "expected_code": code,
                                    "pass": observed["blocked"] and any(e["code"] == code for e in observed["blockers"])})
        changed = copy.deepcopy(real)
        changed["taxonomy"]["classes"][0]["name"] = "自行改义的类别"
        observed = audit(ROOT, changed, purpose="smoke_debug")
        result["cases"].append({"case": "real_taxonomy_rebind_cannot_reuse_pilot_approval",
                                "pass": any(e["code"] == "fixed_pilot_taxonomy_mismatch" for e in observed["blockers"])})
        # 只替换读取返回的来源声明，模拟普通配置更新；磁盘上的真实记录保持不动。
        from unittest.mock import patch
        original_read = read
        def misleading_provenance(path):
            value = original_read(path)
            if Path(path).name == "source_groups.json":
                value = copy.deepcopy(value)
                for record in value["items"]:
                    record.update(seen_in_development=False, actual_recording_session_known=True,
                                  independent_evaluation_verified=True, group_kind="renamed")
                    for key in ("source_family", "location", "room", "capture_batch", "leakage_group"):
                        record[key] = record["id"] + "_new_claim_" + key
            return value
        changed = copy.deepcopy(real)
        next(x for x in changed["items"] if x["id"] == "X05")["split"] = "test"
        with patch(__name__ + ".read", side_effect=misleading_provenance):
            observed = audit(ROOT, changed, purpose="formal_train")
        for name, code in (("known_seen_authority_overrides_false_flag", "seen_authority_source_is_not_independent_test"),
                           ("authority_author_location_closure_overrides_new_group_names", "cross_split_leakage"),
                           ("renamed_group_and_true_flag_without_capture_evidence", "independent_capture_evidence_missing")):
            result["cases"].append({"case": name, "expected_code": code,
                                    "pass": observed["blocked"] and any(e["code"] == code for e in observed["blockers"])})
        result["all_pass"] = all(t["pass"] for t in result["cases"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--purpose", choices=["formal_train", "smoke_debug"], default="formal_train")
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
        save(OUT / "gate_self_test.json", result)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["all_pass"] else 1
    result = audit(ROOT, read(CONFIG), purpose=args.purpose)
    save(OUT / ("gate_" + args.purpose + ".json"), result)
    print(json.dumps({"purpose": args.purpose, "blocked": result["blocked"],
                      "samples": len(result["items"]), "blocker_codes": dict(Counter(x["code"] for x in result["blockers"]))}, ensure_ascii=False))
    # 2表示审计成功完成但数据未准入，与程序失败区分。
    return 2 if result["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

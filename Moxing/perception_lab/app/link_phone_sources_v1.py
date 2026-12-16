"""登记经画面对照确认的版本关系，并从手机原片重建未标注候选。"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from review_capture_intake_v1 import ROOT, DATA, digest, panel, sheet, write

OUT = ROOT / "results/phone_sources_v1"


def main():
    review_path = OUT / "source_review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_items = {x["id"]: x for x in manifest["items"] if x["kind"] == "video"}
    families = []
    for pair in review["pairs"]:
        pair["assistant_visual_review"] = "confirmed_same_recording_family_from_duration_and_four_paired_views"
        pair["review_method"] = "助手实际查看4处并列画面，记录压缩/微小时间差；不是真人标签复核或严格同步标定"
        pair["cross_version_label_transfer_performed"] = False
        family = "C01_" + pair["old_id"]
        old = old_items[pair["old_id"]]
        old.update(source_family_id=family, preferred_source_path=pair["phone_path"],
                   preferred_source_sha256=pair["phone_sha256"], preferred_source_kind="phone_original")
        families.append({"id": pair["old_id"], "source_family_id": family,
                         "preferred_path": pair["phone_path"], "preferred_sha256": pair["phone_sha256"],
                         "wechat_path": pair["wechat_path"], "wechat_sha256": pair["wechat_sha256"],
                         "leakage_group": old["leakage_group"], "split": old["split"],
                         "description": old["content_description"], "scene_attributes": old["scene_attributes"],
                         "version_relation_status": "assistant_content_review_confirmed"})
    for item in review["new_items"]:
        families.append({"id": item["id"], "source_family_id": "PHONE_" + item["id"],
                         "preferred_path": item["phone_path"], "preferred_sha256": item["phone_sha256"],
                         "leakage_group": "evening_capture_group_pending", "split": "intake_review_only_unassigned",
                         "description": "待场地补充后记录用途", "version_relation_status": "new_recording_no_wechat_copy_registered"})
    write(review_path, review)
    registry_path = DATA / "phone_source_registry.json"
    registry = {"version": "phone-sources-v1", "recording_families": families,
                "video_file_versions": 16, "recording_family_count": 10,
                "note": "前6组各有原片/微信2版本，新4组仅原片；10段录制不等于10个独立场地或采集批次",
                "independent_test_selected": False}
    write(registry_path, registry)
    previous_path = ROOT / manifest["candidate_frames_manifest"]
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    destination = DATA / "annotation_candidates/campus_C_same_day_01_originals_v1"
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "frames_manifest.json").exists():
        raise FileExistsError("原片候选已存在，不覆盖可能已有的标注")
    write(destination / "selection_plan.json", {"source_group": "campus_C_same_day_01", "group_role_before_extraction": "train_development_candidate",
          "previous_candidates_manifest": previous_path.relative_to(ROOT).as_posix(),
          "count": len(previous["items"]), "method": "按前候选实际解码时间在原片重新定位，生成新帧号；不直接套旧帧号或标签"})
    paired = {p["old_id"]: p for p in review["pairs"]}
    rows, cards = [], []
    for old in previous["items"]:
        pair = paired[old["source_id"]]
        source = ROOT / pair["phone_path"]
        if digest(source) != pair["phone_sha256"]:
            raise ValueError("手机原片摘要变化")
        capture = cv2.VideoCapture(str(source))
        try:
            t = old["decoded_timestamp_s"]
            capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, bgr = capture.read()
            if not ok or list(bgr.shape[:2]) != [1920, 1080]:
                raise ValueError("原片解码或旋转后尺寸不符")
            pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            index = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) - 1
            ident = f"C01O_{old['source_id']}_f{index:06}"
            path = destination / f"{ident}.png"
            cv2.imencode(".png", bgr)[1].tofile(str(path))
            if not np.array_equal(bgr, cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)):
                raise ValueError("写入后像素不一致")
            rows.append({"id": ident, "source_id": old["source_id"], "source_family_id": "C01_" + old["source_id"],
                         "source_path": pair["phone_path"], "source_sha256": pair["phone_sha256"],
                         "requested_time_s": t, "decoded_timestamp_s": pts, "decoded_frame_index_zero_based": index,
                         "wh": [1080, 1920], "orientation_policy": "OpenCV decoded with rotation metadata applied; dimensions and paired previews inspected",
                         "path": path.relative_to(ROOT).as_posix(), "sha256": digest(path), "png_pixel_roundtrip_pass": True,
                         "supersedes_unlabeled_candidate_id": old["id"], "temporal_offset_to_previous_s": pts - t,
                         "leakage_group": old["leakage_group"], "split": old["split"], "review_priority": old["review_priority"],
                         "label_status": "unlabeled", "training_allowed": False})
            cards.append(panel(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), f"{old['source_id']} · {pts:.2f}s",
                               "手机原片1080×1920；无标签候选", (330, 280)))
        finally:
            capture.release()
    new_manifest_path = destination / "frames_manifest.json"
    write(new_manifest_path, {"items": rows, "candidate_frames": len(rows), "human_semantic_labels": 0,
                              "training_started": False, "source_version": "phone_original",
                              "previous_manifest_preserved": previous_path.relative_to(ROOT).as_posix()})
    sheet(cards, 6, OUT / "original_candidates_contact.jpg")
    manifest.update(phone_source_registry=registry_path.relative_to(ROOT).as_posix(),
                    previous_wechat_candidates_manifest=previous_path.relative_to(ROOT).as_posix(),
                    candidate_frames_manifest=new_manifest_path.relative_to(ROOT).as_posix(),
                    annotation_candidate_count=len(rows), candidate_source_version="phone_original")
    write(manifest_path, manifest)
    print(json.dumps({"same_recording_families_confirmed": 6, "new_clips_pending_grouping": 4,
                      "original_candidates": len(rows), "all_candidates_1080x1920": True,
                      "max_time_offset_s": max(abs(r["temporal_offset_to_previous_s"]) for r in rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

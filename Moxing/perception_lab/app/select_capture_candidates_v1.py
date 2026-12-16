"""先固定场地组用途，再从已检查视频选择少量无标签候选帧。"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from review_capture_intake_v1 import ROOT, DATA, OUT, digest, panel, sheet, write

# 时间点来自本轮接收质检；不按每帧或固定高频率凑200～300张。
TIMES = {
    "V001": [0.2, 29.4, 44.0, 58.6, 73.2, 87.8, 102.4, 117.0],
    "V002": [0.2, 17.8, 35.4, 44.2, 53.0, 61.8],
    "V003": [0.2, 24.5, 32.7, 48.9, 65.2],
    "V004": [0.2, 25.3, 35.3, 40.3],
    "V005": [0.2, 7.5, 14.9, 22.2, 36.9, 58.9],
    "V006": [0.2, 36.7, 45.9, 55.0, 64.2],
}


def main():
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = {x["id"]: x for x in manifest["items"] if x["kind"] == "video"}
    if any(v["leakage_group"] != "campus_C_same_day_01" or v["split"] != "train_development_candidate" for v in videos.values()):
        raise ValueError("必须先确认完整C栋场地组仅作训练/开发候选，不跨验证与测试")
    destination = DATA / "annotation_candidates/campus_C_same_day_01"
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "frames_manifest.json").exists():
        raise FileExistsError("已有候选清单，不覆盖后续标注")
    plan = {"source_group": "campus_C_same_day_01", "group_role_assigned_before_extraction": "train_development_candidate",
            "validation_groups": [], "independent_test_groups": [], "requested_times_s": TIMES,
            "note": "同一C栋同一天6段整体不拆分；后续需补独立场地。候选帧没有语义标签，不可直接开训。"}
    write(destination / "selection_plan.json", plan)
    rows, cards = [], []
    for ident, times in TIMES.items():
        source = ROOT / videos[ident]["current_path"]
        if digest(source) != videos[ident]["sha256"]:
            raise ValueError("原视频摘要变更")
        capture = cv2.VideoCapture(str(source))
        try:
            for index, t in enumerate(times):
                capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"候选无法解码：{ident}@{t}")
                pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                frame_index = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) - 1
                frame_id = f"C01_{ident}_f{frame_index:06}"
                path = destination / f"{frame_id}.png"
                if path.exists():
                    raise FileExistsError(path)
                cv2.imencode(".png", frame)[1].tofile(str(path))
                restored = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if not np.array_equal(frame, restored):
                    raise ValueError("PNG写入后像素不一致")
                motion_case = (ident == "V005" and index == 2) or (ident == "V006" and index == 2)
                rows.append({"id": frame_id, "source_id": ident, "source_path": videos[ident]["current_path"],
                             "source_sha256": videos[ident]["sha256"], "requested_time_s": t,
                             "decoded_timestamp_s": pts, "decoded_frame_index_zero_based": frame_index,
                             "path": path.relative_to(ROOT).as_posix(), "wh": [frame.shape[1], frame.shape[0]],
                             "sha256": digest(path), "decoded_bgr_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                             "png_pixel_roundtrip_pass": True, "label_status": "unlabeled",
                             "leakage_group": "campus_C_same_day_01", "split": "train_development_candidate",
                             "review_priority": "motion_challenge_review" if motion_case else "semantic_annotation_review",
                             "training_allowed": False})
                rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cards.append(panel(rgb, f"{ident} · {pts:.2f}s", "运动模糊对照，待确认可标范围" if motion_case else "无标签候选；不计为独立场次", (330, 280)))
        finally:
            capture.release()
    write(destination / "frames_manifest.json", {"selection_plan": "selection_plan.json", "items": rows,
                                                "candidate_frames": len(rows), "training_started": False,
                                                "human_semantic_labels": 0})
    sheet(cards, 6, OUT / "candidate_frames_contact.jpg")
    manifest["training_frames_extracted"] = False
    manifest["annotation_candidate_frames_extracted"] = True
    manifest["annotation_candidate_count"] = len(rows)
    manifest["candidate_frames_manifest"] = (destination / "frames_manifest.json").relative_to(ROOT).as_posix()
    write(manifest_path, manifest)
    print(json.dumps({"candidate_frames": len(rows), "motion_challenge_candidates": sum(r["review_priority"] == "motion_challenge_review" for r in rows),
                      "all_png_pixels_match_decoded_source": True, "labels": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""从N06V01原片固定帧号提取无损PC参考，不调用视觉模型。"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/nx_consistency_resume_20261110/regression_refs"
FROZEN = OUT / "frozen_selection.json"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def bound_file(relative, expected):
    path = ROOT / relative
    actual = sha256(path.read_bytes())
    if actual != expected:
        raise RuntimeError(f"固定输入SHA不符：{path}")
    return path


def main():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    video_path = bound_file(frozen["source_video"], frozen["source_video_sha256"])
    rows_path = bound_file(frozen["cached_observations"], frozen["cached_observations_sha256"])
    timeline_path = bound_file(frozen["source_timeline"], frozen["source_timeline_sha256"])
    if (OUT / "artifact_manifest.json").exists() or any(OUT.glob("*.png")):
        raise RuntimeError("参考已生成，拒绝覆盖或重选")

    lines = rows_path.read_text(encoding="utf-8").splitlines()
    rows = {row["tick"]: (row, line) for line in lines if (row := json.loads(line))}
    timeline = {row["tick"]: row for row in json.loads(timeline_path.read_text(encoding="utf-8"))}
    selected = frozen["selected"]
    if len(selected) != 4 or len({row["tick"] for row in selected}) != 4:
        raise RuntimeError("固定参考应恰为四种状态")
    for spec in selected:
        cached, _ = rows[spec["tick"]]
        source = timeline[spec["tick"]]
        for row in (cached, source):
            if row["source_frame"] != spec["source_frame"] or abs(row["pts"] - spec["pts_s"]) > 1e-9:
                raise RuntimeError(f"既有缓存与冻结帧号/PTS不符：{spec['id']}")
        if cached["state"] != spec["cached_state"]:
            raise RuntimeError(f"既有状态不符：{spec['id']}")
        if "cached_detection_count" in spec and len(cached["detections"]) != spec["cached_detection_count"]:
            raise RuntimeError(f"既有候选数量不符：{spec['id']}")
        if "cached_xyxy_norm" in spec:
            chosen = cached["chosen"]
            det = cached["detections"][chosen]
            if det["xyxy_norm"] != spec["cached_xyxy_norm"] or det["confidence"] != spec["cached_chair_confidence"]:
                raise RuntimeError(f"既有候选框/分数不符：{spec['id']}")

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise RuntimeError("原片不能用OpenCV解码")
    index = -1
    manifest_rows = []
    try:
        for spec in sorted(selected, key=lambda row: row["source_frame"]):
            while index < spec["source_frame"]:
                ok, frame = video.read()
                if not ok:
                    raise RuntimeError(f"原片提前结束：{spec['id']}")
                index += 1
            pts_s = video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if abs(pts_s - spec["pts_s"]) > 0.003:
                raise RuntimeError(f"解码PTS与冻结缓存不符：{spec['id']} {pts_s}")
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise RuntimeError(f"原片像素格式不符：{spec['id']}")
            bgr = np.ascontiguousarray(frame)
            bgr_sha = sha256(bgr.tobytes(order="C"))
            png = OUT / f"{spec['id']}.png"
            if not cv2.imwrite(str(png), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise RuntimeError(f"PNG写出失败：{png}")
            decoded = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
            if decoded is None or not np.array_equal(decoded, bgr):
                raise RuntimeError(f"PNG回读像素不一致：{png}")

            cached, source_line = rows[spec["tick"]]
            height, width = bgr.shape[:2]
            detections = []
            for det in cached["detections"]:
                detections.append({"class_id": det["class_id"], "confidence": det["confidence"],
                                   "xyxy_norm": det["xyxy_norm"],
                                   "xyxy_original_float": [det["xyxy_norm"][0] * width,
                                                           det["xyxy_norm"][1] * height,
                                                           det["xyxy_norm"][2] * width,
                                                           det["xyxy_norm"][3] * height]})
            manifest_rows.append({
                "id": spec["id"], "tick": spec["tick"], "source_frame": index,
                "requested_pts_s": spec["pts_s"], "decoded_pts_s": pts_s,
                "image_hw": [height, width], "dtype": str(bgr.dtype), "color_order": "BGR",
                "bgr_contiguous_sha256": bgr_sha,
                "png": str(png.relative_to(ROOT)).replace("\\", "/"),
                "png_sha256": sha256(png.read_bytes()), "png_readback_bgr_equal": True,
                "cached_row_sha256_utf8_without_newline": sha256(source_line.encode("utf-8")),
                "cached_state": cached["state"], "cached_chosen_index": cached["chosen"],
                "cached_detections": detections,
                "cached_binary_masks_available": False,
                "cached_contours_available": False,
                "reference_meaning": spec["expected_interpretation"],
            })
    finally:
        video.release()

    manifest = {
        "task": frozen["task"], "frozen_selection_sha256": sha256(FROZEN.read_bytes()),
        "source_video_sha256": frozen["source_video_sha256"],
        "cached_observations_sha256": frozen["cached_observations_sha256"],
        "source_timeline_sha256": frozen["source_timeline_sha256"],
        "decode": {"library": "OpenCV", "version": cv2.__version__,
                   "method": "sequential VideoCapture.read() from first source frame"},
        "new_model_forwards": 0, "NX_or_camera_actions": 0,
        "mask_boundary": frozen["cache_geometry_boundary"],
        "frames": manifest_rows,
    }
    path = OUT / "artifact_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(path), "frames": [{"id": row["id"],
                 "source_frame": row["source_frame"], "pts_s": row["decoded_pts_s"],
                 "state": row["cached_state"], "detections": len(row["cached_detections"])}
                for row in manifest_rows]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

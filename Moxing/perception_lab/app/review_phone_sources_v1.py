"""原片与微信版本的时间/画面对照及新片接收预览，不运行感知模型。"""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from review_capture_intake_v1 import ROOT, DATA, digest, panel, sheet, write

OUT = ROOT / "results/phone_sources_v1"
SOURCE = ROOT / "data/xiamen_capture_incoming/phone_originals_20261101"


def frame_at(path, seconds):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(path)
        capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"无法解码{path.name}@{seconds}")
        return image, capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    finally:
        capture.release()


def dhash(bgr):
    gray = cv2.cvtColor(cv2.resize(bgr, (9, 8)), cv2.COLOR_BGR2GRAY)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "previews").mkdir(exist_ok=True)
    transfer = json.loads((ROOT / "results/phone_import_20261101/transfer_manifest.json").read_text(encoding="utf-8"))
    old_manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    old = sorted([x for x in old_manifest["items"] if x["kind"] == "video"], key=lambda x: x["id"])
    old_index = json.loads((ROOT / "results/capture_intake_v1/preview_index.json").read_text(encoding="utf-8"))["items"]
    old_durations = {x["id"]: x["estimated_duration_s"] for x in old_index if "estimated_duration_s" in x}
    originals = sorted(transfer["records"], key=lambda x: x["name"])
    existing_candidates = originals[:6]
    # 用全局最小差建立待审配对，再用多处时间点的真实画面核查，不能仅凭时长宣布同源。
    best = min(itertools.permutations(existing_candidates), key=lambda candidates: sum(abs(old_durations[item["id"]] - float(record["container_metadata"]["format"]["duration"])) for item, record in zip(old, candidates)))
    pairs = []
    for item, record in zip(old, best):
        raw_path, old_path = ROOT / record["destination"], ROOT / item["current_path"]
        if digest(raw_path) != record["sha256"] or digest(old_path) != item["sha256"]:
            raise ValueError("已登记原件摘要不一致")
        duration = min(old_durations[item["id"]], float(record["container_metadata"]["format"]["duration"]))
        cards, comparisons = [], []
        for fraction in (0.1, 0.35, 0.65, 0.9):
            seconds = duration * fraction
            old_frame, old_pts = frame_at(old_path, seconds)
            raw_frame, raw_pts = frame_at(raw_path, seconds)
            a = cv2.cvtColor(cv2.resize(old_frame, (180, 320)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            b = cv2.cvtColor(cv2.resize(raw_frame, (180, 320)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            corr = float(np.corrcoef(a.flatten(), b.flatten())[0, 1])
            differences = int(np.count_nonzero(dhash(old_frame) != dhash(raw_frame)))
            comparisons.append({"requested_s": seconds, "wechat_pts_s": old_pts, "original_pts_s": raw_pts,
                                "gray_correlation": corr, "dhash_hamming_64": differences,
                                "evidence_scope": "相近时刻内容相似性，不是逐像素相等或时间同步标定"})
            cards.append(panel(Image.fromarray(cv2.cvtColor(old_frame, cv2.COLOR_BGR2RGB)), f"{item['id']} 微信版 {old_pts:.2f}s", f"{old_frame.shape[1]}×{old_frame.shape[0]}"))
            cards.append(panel(Image.fromarray(cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)), f"手机原片 {raw_pts:.2f}s", f"{raw_frame.shape[1]}×{raw_frame.shape[0]}"))
        sheet(cards, 2, OUT / f"{item['id']}_version_comparison.jpg")
        pairs.append({"old_id": item["id"], "wechat_path": item["current_path"], "wechat_sha256": item["sha256"],
                      "phone_path": record["destination"], "phone_sha256": record["sha256"],
                      "duration_delta_s": float(record["container_metadata"]["format"]["duration"]) - old_durations[item["id"]],
                      "evidence": comparisons, "assistant_visual_review": "pending",
                      "leakage_group": item["leakage_group"], "split": "train_development_candidate"})
    new_items = []
    for index, record in enumerate(originals[6:], 7):
        ident = f"V{index:03}"
        raw_path = ROOT / record["destination"]
        if digest(raw_path) != record["sha256"]:
            raise ValueError("原件摘要变更")
        duration = float(record["container_metadata"]["format"]["duration"])
        cards, samples = [], []
        for j, seconds in enumerate(np.linspace(0.2, duration - 0.5, 6)):
            bgr, pts = frame_at(raw_path, float(seconds))
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            preview = rgb.copy()
            preview.thumbnail((1280, 1280))
            path = OUT / "previews" / f"{ident}_{j:02}.jpg"
            preview.save(path, quality=94)
            cards.append(panel(rgb, f"{ident} · {pts:.2f}s", "接收质检预览，未抽标注帧"))
            samples.append({"requested_s": float(seconds), "decoded_timestamp_s": pts,
                            "preview": path.relative_to(OUT).as_posix(), "decoded_wh": [bgr.shape[1], bgr.shape[0]]})
        sheet(cards, 3, OUT / f"{ident}_contact.jpg")
        new_items.append({"id": ident, "phone_path": record["destination"], "phone_sha256": record["sha256"],
                          "duration_s": duration, "samples": samples,
                          "group_status": "pending_scene_review", "split": "intake_review_only_unassigned"})
    write(OUT / "source_review.json", {"pairs": pairs, "new_items": new_items,
          "no_independent_test_selected": True, "preview_only": True, "model_predictions_used": False})
    print(json.dumps({"paired_existing": len(pairs), "new_clips": len(new_items),
                      "min_pair_correlation": min(e["gray_correlation"] for p in pairs for e in p["evidence"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()

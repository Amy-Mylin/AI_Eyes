"""现场素材接收质检预览；不抽取训练集、不改变源文件或自动分测试集。"""

import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
INCOMING = ROOT / "data/xiamen_capture_incoming"
DATA = ROOT / "data/xiamen_capture_v1"
OUT = ROOT / "results/capture_intake_v1"
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def panel(image, title, subtitle="", wh=(440, 330)):
    card = Image.new("RGB", wh, "#f7f8fa")
    view = ImageOps.contain(image, (wh[0] - 12, wh[1] - 58))
    card.paste(view, ((wh[0] - view.width) // 2, 54 + (wh[1] - 58 - view.height) // 2))
    draw = ImageDraw.Draw(card)
    draw.text((8, 4), title, font=ImageFont.truetype(FONT_PATH, 19), fill="#1e3040")
    draw.text((8, 29), subtitle, font=ImageFont.truetype(FONT_PATH, 13), fill="#576373")
    return card


def sheet(cards, columns, target):
    w, h = cards[0].size
    canvas = Image.new("RGB", (w * columns, h * ((len(cards) + columns - 1) // columns)), "white")
    for index, card in enumerate(cards):
        canvas.paste(card, ((index % columns) * w, (index // columns) * h))
    canvas.save(target, quality=93)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "previews").mkdir(exist_ok=True)
    manifest_path = DATA / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        items = []
        # 先把未知场次的整批素材归入开发接收区，不先随机抽帧后分训练/测试。
        for kind, extensions, prefix in [("video", {".mp4", ".mov"}, "V"), ("photo", {".jpg", ".jpeg", ".png"}, "P")]:
            for index, path in enumerate(sorted(p for p in INCOMING.iterdir() if p.suffix.lower() in extensions), 1):
                items.append({"id": f"{prefix}{index:03}", "kind": kind,
                              "original_path": path.relative_to(ROOT).as_posix(),
                              "current_path": path.relative_to(ROOT).as_posix(),
                              "bytes": path.stat().st_size, "sha256": digest(path),
                              "receipt_group": "received_20261101_01", "capture_session_id": None,
                              "capture_location_verified": False, "capture_device_verified": False,
                              "split": "development_intake_only", "grouping_status": "pending_capture_metadata",
                              "source": "用户声明自行录制并授权在本项目整理检查，未据此推定公开再分发许可"})
        manifest = {"version": "capture-intake-v1", "receipt_date_label": "2026-11-01",
                    "date_note": "接收日期不是已确认拍摄日期", "items": items,
                    "training_frames_extracted": False, "independent_test_selected": False,
                    "review_preview_scope": "仅接收质检；预览不作为训练帧或人工语义标签"}
        write(manifest_path, manifest)
    photo_cards, reviews = [], []
    for item in manifest["items"]:
        path = ROOT / item["current_path"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"源文件发生变化：{path}")
        if item["kind"] == "photo":
            with Image.open(path) as raw:
                rgb = ImageOps.exif_transpose(raw).convert("RGB")
            preview = ImageOps.contain(rgb, (1280, 1280))
            preview.save(OUT / "previews" / f"{item['id']}.jpg", quality=94)
            photo_cards.append(panel(rgb, item["id"], f"{rgb.width}×{rgb.height}；照片接收预览"))
            reviews.append({"id": item["id"], "display_wh": list(rgb.size), "preview": f"previews/{item['id']}.jpg"})
            continue
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"不能打开：{path}")
            fps, count = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = count / fps
            cards, samples = [], []
            for index, t in enumerate(np.linspace(0.2, max(0.2, duration - 0.3), 9)):
                capture.set(cv2.CAP_PROP_POS_MSEC, float(t * 1000))
                ok, bgr = capture.read()
                if not ok:
                    samples.append({"requested_time_s": float(t), "read_ok": False})
                    continue
                pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                preview = ImageOps.contain(rgb, (1280, 1280))
                preview_path = OUT / "previews" / f"{item['id']}_{index:02}.jpg"
                preview.save(preview_path, quality=94)
                gray = cv2.cvtColor(cv2.resize(bgr, (320, round(bgr.shape[0] * 320 / bgr.shape[1]))), cv2.COLOR_BGR2GRAY)
                samples.append({"requested_time_s": float(t), "decoded_timestamp_s": pts,
                                "read_ok": True, "display_wh": [bgr.shape[1], bgr.shape[0]],
                                "mean_luma": float(gray.mean()), "dark_fraction_luma_le16": float((gray <= 16).mean()),
                                "laplacian_variance_at_width320": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                                "preview": preview_path.relative_to(OUT).as_posix()})
                cards.append(panel(rgb, f"{item['id']} · {pts:.2f}s", f"请求位置{t:.2f}s；仅质检预览"))
            if cards:
                sheet(cards, 3, OUT / f"{item['id']}_contact.jpg")
            reviews.append({"id": item["id"], "opencv_reported_fps": fps,
                            "opencv_reported_frames": count, "estimated_duration_s": duration,
                            "samples": samples, "preview": f"{item['id']}_contact.jpg"})
        finally:
            capture.release()
    if photo_cards:
        sheet(photo_cards, 4, OUT / "photos_contact.jpg")
    write(OUT / "preview_index.json", {"scope": manifest["review_preview_scope"],
                                       "metrics_note": "亮度/清晰度数值只作描述，不按单一阈值删除弱光或运动样本", "items": reviews})
    print(json.dumps({"assets": len(manifest["items"]), "videos": sum(x["kind"] == "video" for x in manifest["items"]),
                      "photos": len(photo_cards), "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    prepare()

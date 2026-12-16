"""仅从两条旧原片取低频联系图选窗，不调用模型。"""
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition/source_window_review"
SOURCES = {
    "C18_video_V006": ("data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_170555.mp4", [0.2, 1, 2, 3, 4, 5]),
    "C19_video_V005": ("data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_171015.mp4", [54, 55, 56, 57, 58, 59]),
}


def main():
    if OUT.exists():
        raise RuntimeError("选窗联系图已存在，拒绝覆盖")
    OUT.mkdir(parents=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    records = []
    for label, (relative, seconds) in SOURCES.items():
        cap = cv2.VideoCapture(str(ROOT / relative))
        if not cap.isOpened():
            raise RuntimeError(f"原片无法读取：{relative}")
        sheet = Image.new("RGB", (1440, 590), "#20272c")
        draw = ImageDraw.Draw(sheet)
        for index, second in enumerate(seconds):
            cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"原片缺 {second}s")
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            position = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            source = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            source.thumbnail((480, 540))
            x, y = (index % 3) * 480, (index // 3) * 295
            sheet.paste(source.resize((int(source.width * 270 / source.height), 270)), (x, y + 25))
            draw.text((x + 8, y + 2), f"{label} {pts:.3f}s frame{position}", font=font, fill="white")
            records.append({"label": label, "path": relative, "requested_s": second, "actual_pts_s": pts,
                            "source_frame": position, "decoded_hw": list(frame.shape[:2])})
        cap.release()
        sheet.save(OUT / f"{label}.jpg", quality=93)
    (OUT / "source_samples.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

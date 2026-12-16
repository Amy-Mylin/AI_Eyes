"""从V005原片顺序解码固定5Hz短窗，只生成源图时间轴与目视联络图。"""
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_171015.mp4"
OUT = ROOT / "results/perception_v1_recognition/source_window_review/V005_55_59"
SOURCE_SHA = "3ed15d2cf841ff7bf8f18c28b65acfe6126a22618d251962a82d18fc5d79339b"
TIMES = [55 + k * .2 for k in range(21)]


def main():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise RuntimeError("原片SHA不符")
    if OUT.exists():
        raise RuntimeError("源片审阅目录已存在，拒绝覆盖")
    OUT.mkdir(parents=True)
    cap = cv2.VideoCapture(str(SOURCE))
    if not cap.isOpened():
        raise RuntimeError("无法打开原片")
    source_index = -1
    records = []
    contact = Image.new("RGB", (2240, 1785), "#20272c")
    pen = ImageDraw.Draw(contact)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    try:
        for index, requested in enumerate(TIMES):
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"原片在{requested}s前结束")
                source_index += 1
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if pts >= requested - 1e-9:
                    break
            if pts - requested > .06:
                raise RuntimeError(f"采样PTS偏差过大: {requested}→{pts}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.resize((320, 570)).save(OUT / f"source_{index:02d}.jpg", quality=92)
            x, y = (index % 7) * 320, (index // 7) * 595
            contact.paste(image.resize((320, 570)), (x, y + 25))
            pen.text((x + 8, y + 3), f"{index:02d}  {pts:.3f}s  f{source_index}", font=font, fill="white")
            records.append({"index": index, "requested_s": requested, "pts_s": pts,
                            "source_frame": source_index, "source_image": f"source_{index:02d}.jpg",
                            "decoded_hw": list(frame.shape[:2])})
    finally:
        cap.release()
    contact.save(OUT / "source_contact.jpg", quality=92)
    (OUT / "source_timeline.json").write_text(json.dumps({"source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
                                                         "source_sha256": SOURCE_SHA, "fps": 5,
                                                         "duration_s": 4.0, "frames": records},
                                                        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({"count": len(records), "first": records[0], "last": records[-1]})


if __name__ == "__main__":
    main()

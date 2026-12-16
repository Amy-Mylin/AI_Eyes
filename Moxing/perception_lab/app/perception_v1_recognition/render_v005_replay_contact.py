"""把已编码的21帧消费者短片排成联络图，供逐帧目视复核。"""
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition/V005_multi_chair_replay"


def main():
    cap = cv2.VideoCapture(str(OUT / "three_chair_ObjectFeed_A.mp4"))
    if not cap.isOpened():
        raise RuntimeError("无法读取已生成短片")
    sheet = Image.new("RGB", (2240, 1812), "#20272c")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    for index in range(21):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"短片缺第{index}帧")
        right = frame[60:, 540:]
        thumb = Image.fromarray(cv2.cvtColor(right, cv2.COLOR_BGR2RGB)).resize((320, 569))
        x, y = (index % 7) * 320, (index // 7) * 604
        sheet.paste(thumb, (x, y + 35))
        pen.text((x + 7, y + 6), f"tick {index:02d}", font=font, fill="white")
    cap.release()
    sheet.save(OUT / "ObjectFeed_A_contact.jpg", quality=92)


if __name__ == "__main__":
    main()

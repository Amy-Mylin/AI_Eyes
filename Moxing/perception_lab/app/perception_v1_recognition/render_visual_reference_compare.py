"""并排展示既有PF缓存和本次O01视觉提示结果，不调用模型。"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition/visual_reference_O01_v1"
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)


def main():
    ids = ("N06D01", "N06D02", "N06D06")
    canvas = Image.new("RGB", (1920, 1740), (24, 29, 33))
    pen = ImageDraw.Draw(canvas)
    for n, sid in enumerate(ids):
        top = n * 580
        left = Image.open(ROOT / "results/yoloe_object_frontend_v1/comparison" / sid / "overlay.png").convert("RGB").resize((960, 540))
        right = Image.open(OUT / sid / "overlay.png").convert("RGB").resize((960, 540))
        canvas.paste(left, (0, top + 40))
        canvas.paste(right, (960, top + 40))
        pen.text((12, top + 7), f"{sid}  A：原PF固定类缓存", font=FONT, fill="white")
        pen.text((972, top + 7), "B：O01视觉参考开发试验，未采用", font=FONT, fill="white")
    canvas.save(OUT / "PF_vs_visual_reference.jpg", quality=92)


if __name__ == "__main__":
    main()

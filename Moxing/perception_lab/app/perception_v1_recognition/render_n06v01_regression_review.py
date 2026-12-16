"""仅用封存PNG和旧缓存框做快速复核图，不修改参考像素。"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/nx_consistency_resume_20261110/regression_refs"
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 23)
LABELS = {
    "clear_chair_positive": "清晰椅：旧缓存命中",
    "partial_chair_missed": "局部椅背：旧缓存漏检/撤销",
    "empty_scene_no_candidate": "椅已离画：旧缓存无候选",
    "absent_chair_air_conditioner_false_positive": "椅已离画：空调外机误报",
}


def main():
    manifest = json.loads((OUT / "artifact_manifest.json").read_text(encoding="utf-8"))
    if len(manifest["frames"]) != 4:
        raise RuntimeError("参考帧数不符")
    canvas = Image.new("RGB", (1920, 1180), (23, 29, 35))
    pen = ImageDraw.Draw(canvas)
    for index, item in enumerate(manifest["frames"]):
        bgr = cv2.imread(str(ROOT / item["png"]), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.shape[:2] != tuple(item["image_hw"]):
            raise RuntimeError("参考PNG回读失败")
        view = cv2.resize(bgr, (960, 540))
        for det in item["cached_detections"]:
            x1, y1, x2, y2 = det["xyxy_norm"]
            color = (55, 200, 55) if item["id"] == "clear_chair_positive" else (50, 50, 240)
            cv2.rectangle(view, (round(x1 * 960), round(y1 * 540)),
                          (round(x2 * 960), round(y2 * 540)), color, 2)
            cv2.putText(view, f"cached chair {det['confidence']:.3f}",
                        (round(x1 * 960), max(20, round(y1 * 540) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2, cv2.LINE_AA)
        x, y = (index % 2) * 960, (index // 2) * 590
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(rgb), (x, y + 50))
        pen.text((x + 12, y + 9), f"{LABELS[item['id']]}  tick {item['tick']}  {item['decoded_pts_s']:.3f}s",
                 font=FONT, fill=(245, 245, 245))
    path = OUT / "review_contact.png"
    canvas.save(path)
    print(path)


if __name__ == "__main__":
    main()

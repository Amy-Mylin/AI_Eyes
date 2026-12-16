"""用本地SAM2.1生成轮廓草稿；类别来自人工提示，不能自动变成人工真值。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.prompts.read_text(encoding="utf-8"))
    output = args.out.resolve()
    assert output.is_relative_to(ROOT / "results") and not output.exists()
    source = ROOT / spec["image"]
    assert source.is_file() and source.suffix.lower() in {".png", ".jpg", ".jpeg"}
    objects = spec["objects"]
    assert objects and all(0 <= x["class_id"] <= 12 for x in objects)
    output.mkdir(parents=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import SAM

    weights = ROOT / "models/annotation_tools/sam2.1_t.pt"
    model = SAM(str(weights))
    result = model.predict(str(source), bboxes=[x["bbox"] for x in objects],
                           device=0, imgsz=1024, verbose=False, save=False)[0]
    assert result.masks is not None and len(result.masks.data) == len(objects)
    image = Image.open(source).convert("RGB")
    regions = []
    semantic = Image.new("L", image.size, 255)
    for index, (item, mask) in enumerate(zip(objects, result.masks.data)):
        binary = mask.cpu().numpy().astype(np.uint8)
        assert binary.shape == (image.height, image.width)
        Image.fromarray(binary * 255).save(output / f"raw_object_{index}.png")
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        # 输出可编辑多边形；最终标签以这些多边形重绘，预览与导出保持一致。
        for n, contour in enumerate(contours):
            if hierarchy[0, n, 3] != -1 or len(contour) < 3:
                continue
            points = contour.reshape(-1, 2).tolist()
            holes = []
            child = hierarchy[0, n, 2]
            while child != -1:
                if len(contours[child]) >= 3:
                    holes.append(contours[child].reshape(-1, 2).tolist())
                child = hierarchy[0, child, 0]
            region = {"id": f"{item['id']}_{n}", "class_id": item["class_id"],
                      "shape_type": "polygon", "points": points, "holes": holes,
                      "origin": "SAM2.1_bbox_assisted_draft", "review_status": "pending"}
            regions.append(region)
            object_layer = Image.new("L", image.size, 0)
            draw = ImageDraw.Draw(object_layer)
            draw.polygon([tuple(x) for x in points], fill=1)
            for hole in holes:
                draw.polygon([tuple(x) for x in hole], fill=0)
            array = np.asarray(semantic).copy()
            array[np.asarray(object_layer) == 1] = item["class_id"]
            semantic = Image.fromarray(array)
    semantic.save(output / "draft_mask.png")
    truth = np.asarray(semantic)
    color = np.asarray(image).astype(float)
    valid = truth != 255
    color[valid] = color[valid] * .5 + np.asarray([245, 60, 160]) * .5
    Image.fromarray(color.astype(np.uint8)).save(output / "overlay.png")
    save(output / "annotation.json", {"image": spec["image"], "coordinate_system": "pixel_xy",
         "regions": regions, "overlap_priority": "last_visible_region_wins",
         "human_review": {"status": "pending"}, "training_allowed": False,
         "is_human_ground_truth": False, "scope": "class IDs manually supplied; unmarked255; SAM is only a contour proposal"})
    save(output / "provenance.json", {"source_sha256": digest(source), "weights_sha256": digest(weights),
         "prompts": spec, "mask_sha256": digest(output / "draft_mask.png"),
         "role": "PC annotation assistance only; not deployed semantic model",
         "original_raw_masks_preserved": True, "polygons_and_mask_share_same_rendering": True})
    print({"objects": len(objects), "polygon_regions": len(regions), "training_allowed": False})


if __name__ == "__main__":
    main()

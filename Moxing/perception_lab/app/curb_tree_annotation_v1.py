"""从既有完整视场参考图补少数类局部草稿，保持待真人复核状态。"""

import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from annotation_pilot_v1 import rasterize
from semantic13_smoke_v1 import ROOT, pair

DATA = ROOT / "data/curb_tree_annotation_v1"
OUT = ROOT / "results/curb_tree_annotation_v1"
COLORS = {0: (40, 160, 230), 1: (205, 70, 70), 4: (255, 180, 0),
          5: (30, 200, 210), 12: (40, 200, 70), 255: (145, 145, 145)}

# 下列坐标在既有参考PNG的像素坐标中勾画，不涉及裁切训练或修改已审标签。
DRAFTS = {
    "X02": {
        "regions": [
            (1, "road_core", [(0, 1050), (100, 1060), (210, 1075), (315, 1088),
                              (425, 1105), (480, 1117), (700, 1150), (915, 1170),
                              (915, 1275), (0, 1275)]),
            (0, "sidewalk_core", [(10, 1017), (100, 1022), (220, 1034), (310, 1045),
                                  (400, 1054), (492, 1065), (490, 1073), (400, 1064),
                                  (310, 1053), (218, 1041), (100, 1031), (10, 1023)]),
            (4, "visible_curb_strip", [(5, 1024), (100, 1032), (212, 1042), (313, 1051),
                                      (405, 1065), (483, 1074), (530, 1079), (528, 1092),
                                      (480, 1084), (400, 1078), (310, 1063), (210, 1056),
                                      (100, 1047), (5, 1038)]),
            (12, "main_trunk_core", [(584, 450), (623, 450), (609, 975), (604, 1025),
                                     (610, 1040), (575, 1040), (550, 1052), (557, 1000)]),
        ],
        "questions": "确认黄色路沿实体条带及两侧少量地面/车道；绿色仅树干核心，树根与枝叶复杂轮廓暂未补。",
        "crops": [("curb", (0, 990, 920, 1140)), ("trunk", (500, 420, 660, 1080))],
    },
    "X11": {
        "regions": [
            (0, "sidewalk_core", [(5, 645), (80, 624), (148, 620), (220, 654),
                                  (310, 704), (420, 762), (535, 822), (565, 845), (5, 845)]),
            (1, "road_core", [(530, 650), (810, 680), (810, 820), (680, 820), (600, 770)]),
            (4, "visible_curb_core", [(220, 620), (320, 666), (420, 714), (520, 762),
                                     (620, 810), (620, 819), (520, 770), (420, 722),
                                     (320, 674), (220, 628)]),
            (255, "source_watermark", [(450, 832), (820, 832), (820, 853), (450, 853)]),
        ],
        "questions": "确认人行铺装与车道之间的浅灰实体边条；不把普通砖缝或图中水印标成路沿。细线和远端未补。",
        "crops": [("curb", (170, 580, 680, 854))],
    },
    "X21": {
        "regions": [
            (0, "walkway_core", [(480, 700), (600, 610), (650, 600), (700, 640),
                                 (790, 690), (820, 720), (1015, 780), (1060, 845), (450, 845)]),
            (12, "foreground_trunk_core", [(1116, 527), (1150, 520), (1162, 590), (1179, 657),
                                           (1197, 715), (1216, 733), (1194, 741), (1156, 735),
                                           (1149, 703), (1136, 651), (1125, 598)]),
            (5, "white_pole_core", [(123, 220), (129, 220), (128, 300), (121, 300)]),
        ],
        "questions": "确认右前景树干核心为树木，左侧白色杆件为其他静态实体；没有把树冠孔洞填成树，也未补远端人/车辆。",
        "crops": [("trunk", (1070, 480, 1260, 820)), ("pole", (70, 100, 155, 330))],
    },
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def overlay(image, mask):
    rgb = np.asarray(image).astype(float)
    color = np.full_like(rgb, 145)
    for cid, value in COLORS.items():
        color[mask == cid] = value
    alpha = np.where(mask == 255, 0.17, 0.5)[..., None]
    return Image.fromarray(np.clip(rgb * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8))


def main(revise=False):
    if DATA.exists() or OUT.exists():
        assert revise, "不覆盖现有草稿或复核状态"
        # 仅允许修正尚未交付人工批准的草稿，不覆盖任何已批准标注。
        for path in (DATA / "annotations").glob("*.json"):
            existing = json.loads(path.read_text(encoding="utf-8"))
            assert existing["human_review"]["status"] == "pending" and not existing["training_allowed"]
    for sub in ["working_images", "annotations", "labelme", "masks"]:
        (DATA / sub).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sources = json.loads((ROOT / "results/xiamen_ns_v1/inputs.json").read_text(encoding="utf-8"))["items"]
    names = json.loads((ROOT / "configs/n_mixed_development_v1/contract.json").read_text(encoding="utf-8"))["names"]
    manifest, sections, checks = [], [], []
    for sid, draft in DRAFTS.items():
        source = next(x for x in sources if x["id"] == sid)
        reference = ROOT / source["reference_file"]
        image = Image.open(reference).convert("RGB")
        w, h = image.size
        image.save(DATA / "working_images" / f"{sid}.png")
        regions, labelme = [], []
        for cid, rid, points in draft["regions"]:
            assert all(0 <= x < w and 0 <= y < h for x, y in points)
            regions.append({"id": rid, "class_id": cid, "shape_type": "polygon",
                            "points": [[x / (w - 1) * 1000, y / (h - 1) * 1000] for x, y in points],
                            "review_status": "assistant_draft_pending", "note": "只监督本多边形内可辨认区域，外部保持未标"})
            labelme.append({"label": names.get(str(cid), "ignore"), "points": points, "group_id": None,
                            "description": rid, "shape_type": "polygon", "flags": {}})
        annotation = {"sample_id": sid, "schema_version": "pilot-v0.3-draft1",
                      "status": "assistant_draft_pending_human_review",
                      "annotation_origin": "assistant_manual_polygons_without_model_prediction_guidance",
                      "coordinate_system": "normalized_xy_0_1000_on_oriented_working_image",
                      "human_review": {"status": "pending", "source": None},
                      "is_human_ground_truth": False, "training_allowed": False,
                      "regions": regions, "risk_regions": [], "review_questions": [draft["questions"]],
                      "known_limits": ["局部监督，其余255；未标不是空旷，也不表示不可通行",
                                       "使用现存1280长边完整参考图，未声称其为相机原片",
                                       "树干核心以外未精修，暂不用于完整边界质量评估",
                                       "均为此前看过的开发素材，不是新增独立测试"]}
        if sid == "X21":
            pole = next(x for x in regions if x["id"] == "white_pole_core")
            annotation["risk_regions"] = [{"id": "white_pole_core_risk", "risk_type": "thin_pole",
                "region_ids": [pole["id"]], "expected_class_ids": [5],
                "points": pole["points"], "shape_type": "polygon", "scope": "只评已标杆件核心，不代表完整细杆轮廓"}]
        mask = rasterize(annotation, image.size)
        Image.fromarray(mask).save(DATA / "masks" / f"{sid}.png")
        save(DATA / "annotations" / f"{sid}.json", annotation)
        save(DATA / "labelme" / f"{sid}.json", {"version": "5.6.0", "flags": {"assistant_draft": True},
             "shapes": labelme, "imagePath": f"../working_images/{sid}.png", "imageData": None,
             "imageHeight": h, "imageWidth": w})
        item = {"id": sid, "image": f"data/curb_tree_annotation_v1/working_images/{sid}.png",
                "mask": f"data/curb_tree_annotation_v1/masks/{sid}.png"}
        _, input_mask, tx = pair(item)
        base = cv2.resize(np.asarray(image), (tx["valid_hw"][1], tx["valid_hw"][0]), interpolation=cv2.INTER_LINEAR)
        top, left = tx["pad_top_left"]
        small_mask = input_mask[top:top + tx["valid_hw"][0], left:left + tx["valid_hw"][1]]
        over = overlay(image, mask)
        over.save(OUT / f"{sid}_overlay.png")
        color_mask = np.full((h, w, 3), 145, dtype=np.uint8)
        for cid, color in COLORS.items():
            color_mask[mask == cid] = color
        Image.fromarray(color_mask).save(OUT / f"{sid}_labels.png")
        overlay(Image.fromarray(base), small_mask).save(OUT / f"{sid}_input960.png")
        html_crops = []
        for tag, box in draft["crops"]:
            image.crop(box).save(OUT / f"{sid}_{tag}_original.png")
            over.crop(box).save(OUT / f"{sid}_{tag}_overlay.png")
            html_crops.append(f'<h4>{sid} {tag}局部：原图／草稿</h4><div class="crops"><img src="{sid}_{tag}_original.png"><img src="{sid}_{tag}_overlay.png"></div>')
        counts = {str(cid): int((mask == cid).sum()) for cid in np.unique(mask)}
        checks.append({"id": sid, "working_wh": [w, h], "mask_mode": "L", "dtype": str(mask.dtype),
                       "class_counts_working": counts,
                       "class_counts_input960": {str(cid): int((input_mask == cid).sum()) for cid in np.unique(input_mask)},
                       "coordinates_roundtrip_exact": bool(np.array_equal(mask, rasterize(annotation, image.size))),
                       "transform": tx, "human_review": "pending", "training_allowed": False})
        manifest.append({**item, "source_reference": str(reference.relative_to(ROOT)), "reference_sha256": sha(reference),
                         "source_page": source["file_page"], "author": source["author"], "license": source["license"],
                         "license_url": source.get("license_url"), "original_recorded_sha256": source.get("original_sha256"),
                         "reference_hw": source["reference_hw"], "source_to_working": source["source_to_reference"],
                         "annotation": f"data/curb_tree_annotation_v1/annotations/{sid}.json",
                         "annotation_sha256": sha(DATA / "annotations" / f"{sid}.json"),
                         "mask_sha256": sha(DATA / "masks" / f"{sid}.png"), "split": "development_draft_pending"})
        links = f'<a href="../../data/curb_tree_annotation_v1/annotations/{sid}.json">可编辑JSON</a> · <a href="../../data/curb_tree_annotation_v1/labelme/{sid}.json">Labelme</a> · <a href="../../data/curb_tree_annotation_v1/masks/{sid}.png">单通道掩膜</a>'
        sections.append(f'<section><h2>{sid}</h2><p>{html.escape(draft["questions"])}</p><p>{links}</p><p>原图／叠加草稿／类别图</p><div class="full"><img src="../../data/curb_tree_annotation_v1/working_images/{sid}.png"><img src="{sid}_overlay.png"><img src="{sid}_labels.png"></div>{"".join(html_crops)}<details><summary>计划960输入预览</summary><img class="input" src="{sid}_input960.png"></details><p>有效标注{1 - (mask == 255).mean():.1%}；其余为未标/不确定。状态：助手草稿，待本人复核。</p></section>')
    save(DATA / "manifest.json", {"items": manifest, "human_approved": 0, "training_allowed": False})
    save(OUT / "technical_checks.json", {"passed": all(x["coordinates_roundtrip_exact"] for x in checks), "rows": checks,
         "scope": "文件与坐标检查，不代替真人语义复核", "new_training_or_inference": 0})
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>路沿与树干补标草稿</title><style>body{font:17px system-ui;background:#f2f5f8;color:#182238;margin:24px auto;max-width:1400px}section{background:white;padding:22px;margin:20px 0}img{object-fit:contain;max-width:100%}.full,.crops{display:flex;gap:16px;align-items:flex-start}.full img{width:32%;max-height:670px}.crops img{width:48%;max-height:570px}.input{max-height:700px}h1{font-size:28px}p{line-height:1.65}</style><h1>新增3张局部监督草稿：X02／X11／X21</h1><p>只需复核本页新增区域，原38张无需重审。蓝＝步行地面候选，暗红＝车道，黄＝路沿，绿＝树木，青＝其他静态实体。灰色为未标，不是通行结论。树干只标核心，复杂枝叶与树根轮廓暂不补。</p><p>来源为既有完整参考PNG，许可与作者保存在manifest。均已被看过，只作开发补充。尚未真人复核，未用于训练。</p>' + ''.join(sections) + '</html>'
    (OUT / "review.html").write_text(page, encoding="utf-8")
    print(json.dumps({"draft_images": 3, "human_approved": 0, "review": str(OUT / "review.html"),
                      "input_target_counts": [{"id": x["id"], "counts": x["class_counts_input960"]} for x in checks]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revise-drafts", action="store_true", help="只允许修订尚未人工批准的草稿")
    main(parser.parse_args().revise_drafts)

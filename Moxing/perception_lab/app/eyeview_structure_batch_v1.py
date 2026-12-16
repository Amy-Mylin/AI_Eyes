"""从已保存原片帧和SAM提案生成四张可复核草稿；不自动批准或训练。"""

import copy
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/eyeview_structure_batch_v1"
OUT = ROOT / "results/eyeview_structure_batch_v1"
PALETTE = {0: (235, 190, 55), 3: (240, 100, 35), 5: (45, 160, 210),
           10: (165, 65, 220), 11: (170, 100, 35), 255: (145, 145, 145)}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def polygon(name, cls, points):
    return {"id": name, "class_id": cls, "points": points, "holes": [],
            "origin": "assistant_visual_draft", "review_status": "pending"}


def sam(name):
    return copy.deepcopy(json.loads((ROOT / f"results/sam_structure_{name}_v1/annotation.json")
                                   .read_text(encoding="utf-8"))["regions"])


def render(regions, wh):
    array = np.full((wh[1], wh[0]), 255, np.uint8)
    for region in regions:
        layer = Image.new("L", wh, 0)
        draw = ImageDraw.Draw(layer)
        draw.polygon([tuple(p) for p in region["points"]], fill=1)
        # 孔洞只排除当前物体；下面已有明确地面/台阶时保留下层语义。
        for hole in region.get("holes", []):
            draw.polygon([tuple(p) for p in hole], fill=0)
        array[np.asarray(layer) != 0] = region["class_id"]
    return array


def main():
    OUT.mkdir(exist_ok=True)
    (DATA / "labelme").mkdir(exist_ok=True)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    assert not manifest.get("training_allowed"), "已审版本不能由草稿生成器覆盖"
    regions = {}
    regions["S01"] = [polygon("visible_stair_flight", 3,
        [(78, 0), (1237, 0), (1279, 432), (1279, 719), (0, 719),
         (0, 398), (34, 357), (36, 266), (8, 251), (11, 186), (40, 121), (70, 18)])]
    regions["S02"] = [
        polygon("left_wall_core", 5, [(0, 0), (644, 0), (644, 215), (477, 396), (0, 490)]),
        polygon("back_wall_core", 5, [(650, 125), (1128, 126), (1117, 205), (660, 197)]),
        polygon("lower_landing", 0, [(651, 224), (1115, 248), (983, 446), (485, 393)]),
        polygon("visible_downward_flight", 3, [(0, 493), (476, 402), (986, 454), (982, 719), (0, 719)]),
        polygon("rear_post_uncertain_margin", 255,
                [(998, 270), (1025, 275), (1012, 719), (977, 719)]),
    ] + sam("S02")
    for region in regions["S02"]:
        if region.get("origin") == "SAM2.1_bbox_assisted_draft":
            region["holes"] = []
            region["manual_adjustment"] = "small enclosed paint-loss holes filled; real bar gaps remain outside contours"
    regions["S02"].append(polygon("foreground_solid_post_paint_loss", 5,
        [(1054, 315), (1087, 318), (1030, 719), (990, 719)]))
    regions["S02"].append(polygon("rear_solid_post_visible_core", 5,
        [(1004, 287), (1021, 292), (1001, 719), (981, 719)]))

    regions["O01"] = [
        polygon("walkway_core", 0, [(420, 0), (800, 0), (1219, 719), (40, 719),
                                    (141, 550), (196, 492), (246, 340), (290, 245)]),
        polygon("chair_uncertain_margin", 255, [(310, 138), (688, 138), (688, 641), (310, 641)]),
        polygon("cartons_uncertain_margin", 255, [(133, 220), (347, 220), (347, 563), (133, 563)]),
        polygon("leaning_material_unknown", 255, [(0, 255), (195, 255), (195, 556), (0, 556)]),
        polygon("visible_floor_between_right_legs", 0, [(532, 426), (551, 437), (620, 518), (499, 566)]),
        polygon("visible_floor_between_left_legs", 0, [(381, 428), (436, 440), (463, 466), (449, 517), (353, 517)]),
    ]
    o1 = sam("O01")
    # 此图提案内小孔是椅面/纸箱纹理；真实椅下空隙由外轮廓凹口保留。
    for region in o1:
        region["holes"] = []
        region["manual_adjustment"] = "filled small texture holes after source visual check"
    regions["O01"] += o1

    regions["O02"] = [
        polygon("clear_foreground_floor", 0, [(0, 595), (425, 595), (560, 660), (560, 719), (0, 719)]),
        polygon("clear_right_floor", 0, [(1021, 544), (1164, 569), (1279, 629), (1279, 719), (1040, 719)]),
    ]
    o2 = sam("O02")
    for region in o2:
        if region["class_id"] == 5:
            region["holes"] = []
            region["manual_adjustment"] = "solid console, reflection and keyboard are not physical holes"
    regions["O02"] += o2

    notes = {
        "S01": "近处上行梯段。整片可见踏步/踢面属于台阶3；近端大踏面不标为普通地面。侧边少量杆件和不确定窄边留灰。",
        "S02": "下行梯段、下方平台和前景栏杆。孔洞不能涂成实体；杆上掉漆仍是实体。平台0只指语义硬质表面，不代表可走。",
        "O01": "完整可见椅子和两只纸箱，重点椅脚及椅下空隙。左侧倚靠长条材料、物体周边未确认区域留灰。",
        "O02": "前景控制台可见实体5、可见椅子部件10及两块地面。屏幕反光/键盘不是实体孔洞。上方悬臂、其余桌椅等未标，灰色不作背景。",
    }
    crops = {"S01": (0, 0, 500, 520), "S02": (940, 250, 1280, 720),
             "O01": (300, 270, 700, 660), "O02": (400, 300, 1040, 720)}
    checks, sections = [], []
    for item in manifest["items"]:
        ident = item["id"]
        image_path = ROOT / item["image"]
        original = Image.open(image_path).convert("RGB")
        wh = original.size
        annotation = {"id": ident, "image": item["image"],
            "mask": str((DATA / f"{ident}.png").relative_to(ROOT)),
            "coordinate_system": "pixel_xy_on_reference_png", "image_wh": list(wh),
            "regions": regions[ident], "risk_attributes": [],
            "overlap_priority": "last visible region wins; holes preserve lower layer",
            "human_review": {"status": "pending"}, "training_allowed": False,
            "is_human_ground_truth": False, "scope": notes[ident],
            "provenance": {**item, "tool": "SAM2.1 contour proposal plus assistant visual polygons",
                           "human_review_source": "none; pending user review"}}
        # 风险区域只给评测保留目标，不能推导距离、实际高度或身体可通过性。
        if ident in ("S01", "S02"):
            stair = next(r for r in regions[ident] if r["class_id"] == 3)
            annotation["risk_attributes"].append({"id": f"{ident}_flight", "risk_type": "stair_flight",
                "expected_class_id": 3, "points": stair["points"], "coordinate_system": "pixel_xy"})
        if ident == "S02":
            annotation["risk_attributes"].append({"id": "foreground_railing", "risk_type": "railing",
                "expected_class_id": 5, "points": [[977, 260], [1279, 260], [1279, 719], [977, 719]],
                "coordinate_system": "pixel_xy", "evaluation": "intersect approved visible class pixels"})
        if ident == "O01":
            annotation["risk_attributes"].append({"id": "visible_chair_legs", "risk_type": "thin_support",
                "expected_class_id": 10, "points": [[317, 413], [681, 413], [681, 639], [317, 639]],
                "coordinate_system": "pixel_xy", "evaluation": "intersect approved visible class pixels"})
        save(DATA / f"{ident}.json", annotation)
        mask = render(annotation["regions"], wh)
        Image.fromarray(mask).save(DATA / f"{ident}.png")
        # Labelme没有本工程的分层孔洞语义；导出合并像素行段避免涂掉下层地面。
        shapes, active = [], {}
        for y in range(wh[1] + 1):
            runs = set()
            if y < wh[1]:
                row = mask[y]
                edges = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, wh[0]]
                runs = {(int(row[a]), int(a), int(b-1)) for a, b in zip(edges[:-1], edges[1:])
                        if row[a] != 255}
            for key in list(active):
                if key not in runs:
                    cls, left, right = key
                    shapes.append({"label": str(cls), "points": [[left, active.pop(key)], [right, y-1]],
                                   "group_id": None, "shape_type": "rectangle", "flags": {}})
            for key in runs:
                active.setdefault(key, y)
        save(DATA / "labelme" / f"{ident}.json", {"version": "5.6.1", "flags": {"draft": True},
            "shapes": shapes, "imagePath": f"../working_images/{ident}.png", "imageData": None,
            "imageHeight": wh[1], "imageWidth": wh[0],
            "warning": "pixel-exact rectangle export; edit canonical layered JSON for object contours"})
        labelme_repaint = Image.new("L", wh, 255)
        for shape in shapes:
            ImageDraw.Draw(labelme_repaint).rectangle([tuple(p) for p in shape["points"]],
                                                     fill=int(shape["label"]))
        assert np.array_equal(mask, np.asarray(labelme_repaint))
        color = np.full((*mask.shape, 3), 145, np.uint8)
        for cls, rgb in PALETTE.items():
            color[mask == cls] = rgb
        valid = mask != 255
        overlay = np.asarray(original).copy()
        overlay[valid] = (overlay[valid] * .52 + color[valid] * .48).astype(np.uint8)
        overlay_img = Image.fromarray(overlay)
        overlay_img.save(OUT / f"{ident}_overlay.png")
        Image.fromarray(color).save(OUT / f"{ident}_labels.png")
        side = Image.new("RGB", (wh[0] * 2, wh[1]))
        side.paste(original); side.paste(overlay_img, (wh[0], 0))
        side.save(OUT / f"{ident}_side.png")
        box = crops[ident]
        crop = Image.new("RGB", ((box[2]-box[0])*2, box[3]-box[1]))
        crop.paste(original.crop(box)); crop.paste(overlay_img.crop(box), (box[2]-box[0], 0))
        crop.save(OUT / f"{ident}_detail.png")
        # 完整视场长边960，保持比例，张量补齐到32倍数；类别图用nearest。
        resized = original.resize((960, 540), Image.Resampling.BILINEAR)
        smallmask = Image.fromarray(mask).resize((960, 540), Image.Resampling.NEAREST)
        tensor_view = Image.new("RGB", (960, 544), (114, 114, 114))
        tensor_view.paste(resized, (0, 2))
        small_overlay = overlay_img.resize((960, 540), Image.Resampling.BILINEAR)
        tensor_view.paste(small_overlay, (0, 2))
        tensor_view.save(OUT / f"{ident}_960.png")
        item.update({"annotation": str((DATA / f"{ident}.json").relative_to(ROOT)),
                     "mask": str((DATA / f"{ident}.png").relative_to(ROOT)),
                     "image_sha256": sha(image_path), "mask_sha256": sha(DATA / f"{ident}.png"),
                     "annotation_sha256": sha(DATA / f"{ident}.json")})
        back = np.asarray(Image.open(DATA / f"{ident}.png"))
        assert np.array_equal(back, render(regions[ident], wh))
        assert set(np.unique(back)).issubset(set(range(13)) | {255})
        checks.append({"id": ident, "mask_mode": Image.open(DATA / f"{ident}.png").mode,
                       "dtype": str(back.dtype), "image_mask_wh": list(wh),
                       "coordinate_repaint_exact": True, "labelme_repaint_exact": True,
                       "ids": np.unique(back).tolist(),
                       "valid_pixels": int(valid.sum()), "valid_fraction": float(valid.mean()),
                       "network_view": {"resized_wh": [960, 540], "tensor_wh": [960, 544],
                                        "scale_xy": [.75, .75], "pad_xy": [0, 2]},
                       "network_class_pixels": {str(c): int((np.asarray(smallmask)==c).sum())
                                                for c in np.unique(back) if c != 255},
                       "human_review": "pending", "training_allowed": False})
        sections.append(f'<section><h2>{ident}</h2><p>{html.escape(notes[ident])}</p>'
            f'<p>助手草稿，待本人复核；有效标签 {valid.mean():.1%}。'
            f'<a href="../../data/eyeview_structure_batch_v1/{ident}.json">分层可编辑JSON</a> · '
            f'<a href="../../data/eyeview_structure_batch_v1/labelme/{ident}.json">Labelme</a> · '
            f'<a href="../../data/eyeview_structure_batch_v1/{ident}.png">单通道掩膜</a></p>'
            f'<img src="{ident}_side.png" alt="原图与草稿"><img src="{ident}_labels.png" alt="类别图" style="width:49%">'
            f'<details open><summary>关键部位原图／标注</summary><img src="{ident}_detail.png"></details>'
            f'<details><summary>完整视场960输入预览</summary><img src="{ident}_960.png"></details></section>')
    save(DATA / "manifest.json", manifest)
    save(OUT / "technical_checks.json", {"items": checks, "all_passed": True,
         "human_approval_is_separate": True, "independent_test": False})
    (OUT / "review.html").write_text('<!doctype html><meta charset="utf-8"><title>眼位结构四图草稿复核</title>'
        '<style>body{font-family:system-ui;max-width:1450px;margin:24px auto;background:#f2f5f8;color:#142233}'
        'section{padding:20px;background:white;margin:24px 0}img{max-width:100%;height:auto}a{color:#1654b0}</style>'
        '<h1>眼位结构四图草稿复核</h1><p>仅复核 S01、S02、O01、O02；原49张无需重审。'
        '橙＝台阶3；黄＝硬质表面候选0；蓝＝其他静态实体5；紫＝椅子10；棕＝纸箱11；灰＝255忽略。'
        '本批只补明确区域，灰色不当背景、不表示可走。来自同轮旧原片，不属于独立测试。</p>'
        '<p>可编辑分层JSON及其重绘单通道掩膜为对应依据；工具仅辅助轮廓，仍待真人确认。'
        '画面不能证明高度、距离或通过条件。</p>' + ''.join(sections), encoding="utf-8")
    print(json.dumps({"drafts": len(checks), "training_allowed": False, "checks": checks}, ensure_ascii=False))


if __name__ == "__main__":
    main()

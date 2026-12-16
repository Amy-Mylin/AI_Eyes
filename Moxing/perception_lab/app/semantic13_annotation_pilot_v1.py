"""复用四张已批准轮廓，派生十三类待审草稿；不继承旧人工批准。"""
import copy
import hashlib
import html
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from annotation_pilot_v1 import font, rasterize, region_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/semantic13_annotation_pilot_v1"
OUT = ROOT / "results/semantic13_annotation_pilot_v1"
PARENTS = ROOT / "results/development_pilot_v1/frozen_inputs"
IDS = ["C05", "C06", "C17", "X14"]
VERSION = "pilot-v0.3-draft1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def migrated_id(sid, region):
    rid = region["id"]
    if sid in {"C05", "C06"} and rid.startswith("chair_"):
        return 10
    if sid == "C17" and rid.startswith("small_"):
        return 10
    if sid == "X14" and rid in {"tree_left", "tree_right"}:
        return 12
    return region["class_id"]


def panel(images, titles, path, height=660):
    sheet = Image.new("RGB", (480 * len(images), height + 60), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (image, title) in enumerate(zip(images, titles)):
        draw.text((480 * i + 8, 10), title, font=font(18), fill="black")
        view = ImageOps.contain(image, (464, height))
        sheet.paste(view, (480 * i + (480 - view.width) // 2, 54))
    sheet.save(path)


def main():
    if DATA.exists() or OUT.exists():
        # 仅允许刷新本脚本生成且尚未人工批准的同一批草稿，父版本从不写入。
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("human_review") != "pending" or manifest.get("training_allowed"):
            raise FileExistsError("已有人工复核或训练准入，须另建修订版本")
        for sid in IDS:
            current = json.loads((DATA / "annotations" / f"{sid}.json").read_text(encoding="utf-8"))
            if current["human_review"]["status"] != "pending":
                raise FileExistsError("不可覆盖已复核标注")
    for name in ["annotations", "masks", "working_images", "labelme_exports"]:
        (DATA / name).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    schema = json.loads((PARENTS / "C05/schema.json").read_text(encoding="utf-8"))
    schema.update(version=VERSION, status="assistant_draft_pending_human_review", training_allowed=False,
                  human_ground_truth=False, allowed_values=list(range(13)) + [255])
    schema.pop("review_evidence", None)
    schema["review_scope"] = "本版四张新语义尚未真人复核；旧批准只作父版本来源"
    schema["classes"][5]["name"] = "其他静态实体"
    schema["classes"][8]["name"] = "其他植被物体"
    schema["classes"] += [
        {"id": 10, "name": "椅子", "rgb": [170, 90, 220]},
        {"id": 11, "name": "纸箱", "rgb": [195, 130, 75]},
        {"id": 12, "name": "树木", "rgb": [10, 115, 65]},
    ]
    save(DATA / "label_schema_draft.json", schema)
    lut = np.full((256, 3), 145, np.uint8)
    for row in schema["classes"]:
        lut[row["id"]] = row["rgb"]
    back = np.arange(256, dtype=np.uint8)
    back[10], back[11], back[12] = 5, 5, 8
    records, checks = [], []
    for sid in IDS:
        parent = PARENTS / sid
        files = {key: {"path": str((parent / name).relative_to(ROOT)), "sha256": sha(parent / name)}
                 for key, name in [("image", "image.png"), ("mask", "mask.png"), ("annotation", "annotation.json")]}
        original = json.loads((parent / "annotation.json").read_text(encoding="utf-8"))
        work = Image.open(parent / "image.png").convert("RGB")
        truth = np.asarray(Image.open(parent / "mask.png"))
        assert np.array_equal(rasterize(original, work.size), truth)
        draft = copy.deepcopy(original)
        draft.update(schema_version=VERSION, status="assistant_draft_pending_human_review",
                     annotation_origin="Sol实际查看四张原工作图后复用父轮廓，仅派生类别；不是模型伪标签",
                     human_review={"status": "pending", "reviewer": None},
                     is_human_ground_truth=False, training_allowed=False,
                     ground_truth_scope="十三类助手草稿；未通过新语义人工复核")
        draft["parent_version"] = {"schema_version": original["schema_version"], "files": files,
                                   "parent_review_status": original["human_review"]["status"]}
        changes = []
        for before, region in zip(original["regions"], draft["regions"]):
            region["review_status"] = "pending"
            region["class_id"] = migrated_id(sid, before)
            if region["class_id"] != before["class_id"]:
                changes.append({"region_id": region["id"], "old": before["class_id"], "new": region["class_id"]})
            elif before["class_id"] in {5, 8}:
                region["subclass_exclusion_review"] = "助手已目视：墙/柱/栏杆/花池/垃圾桶/长凳或灌木，非本版椅子/纸箱/树木子类；待用户确认"
            if region["id"] == "bench_back":
                region["seat_type_pending"] = True
            assert region["points"] == before["points"] and region.get("holes", []) == before.get("holes", [])
            if region.get("holes"):
                raise RuntimeError("本版Labelme多边形导出需另外实现孔洞，不丢弃孔洞")
        by_id = {r["id"]: r for r in draft["regions"]}
        for risk in draft["risk_regions"]:
            risk["parent_expected_class_ids"] = risk["expected_class_ids"]
            risk["expected_class_ids"] = sorted({by_id[rid]["class_id"] for rid in risk["region_ids"]
                                                  if by_id[rid]["class_id"] != 255})
            risk["review_status"] = "pending"
        draft["review_questions"] = ["请确认紫色椅子或深绿色树干的新类别；椅下/栏杆孔洞与旧ignore保持，仍需复核新含义"]
        draft["known_limits"] = original.get("known_limits", []) + ["没有新增纸箱正例；旧几何精度限制保留，未补树冠或遮挡部分"]
        mask = rasterize(draft, work.size)
        owner = np.full(mask.shape, -1, np.int32)
        parent_owner = np.full(mask.shape, -1, np.int32)
        for index, (region, old_region) in enumerate(zip(draft["regions"], original["regions"])):
            owner[region_mask(region, work.size)] = index
            parent_owner[region_mask(old_region, work.size)] = index
        assert np.array_equal(owner, parent_owner)
        assert set(np.unique(mask)) <= set(range(13)) | {255}
        assert np.array_equal(back[mask], truth)
        assert np.array_equal(mask == 255, truth == 255)
        save(DATA / "annotations" / f"{sid}.json", draft)
        Image.fromarray(mask).save(DATA / "masks" / f"{sid}.png")
        assert np.array_equal(np.asarray(Image.open(DATA / "masks" / f"{sid}.png")), mask)
        shutil.copyfile(parent / "image.png", DATA / "working_images" / f"{sid}.png")
        w, h = work.size
        shapes = []
        for region in draft["regions"]:
            shapes.append({"label": str(region["class_id"]), "points": [[round(x / 1000 * (w - 1)), round(y / 1000 * (h - 1))] for x, y in region["points"]],
                           "group_id": None, "description": region["id"], "shape_type": "polygon",
                           "flags": {"human_review_pending": True}, "mask": None})
        save(DATA / "labelme_exports" / f"{sid}.json", {"version": "5.5.0", "flags": {"human_review_pending": True},
             "shapes": shapes, "imagePath": f"../working_images/{sid}.png", "imageData": None, "imageHeight": h, "imageWidth": w})
        # 实际回读Labelme整数坐标，核对顺序和栅格，而非仅检查文件能打开。
        lm = json.loads((DATA / "labelme_exports" / f"{sid}.json").read_text(encoding="utf-8"))
        lm_mask = Image.new("L", work.size, 255)
        lm_draw = ImageDraw.Draw(lm_mask)
        for shape in lm["shapes"]:
            lm_draw.polygon([tuple(p) for p in shape["points"]], fill=int(shape["label"]))
        assert np.array_equal(np.asarray(lm_mask), mask)
        rgb = np.asarray(work)
        alpha = np.where(mask == 255, .12, .5)[..., None]
        blend = Image.fromarray((rgb * (1 - alpha) + lut[mask] * alpha).astype(np.uint8))
        blend.save(OUT / f"{sid}_overlay.png")
        panel([work, blend, Image.fromarray(lut[mask])], [sid + "原图", "十三类待审叠图", "整数标签可视化"], OUT / f"{sid}_review.png")
        changed = np.isin(mask, [10, 12])
        ys, xs = np.where(changed)
        crop = (max(0, int(xs.min()) - 30), max(0, int(ys.min()) - 30), min(w, int(xs.max()) + 31), min(h, int(ys.max()) + 31))
        panel([work.crop(crop), blend.crop(crop)], [sid + "新子类区域原图", "新语义待人工复核"], OUT / f"{sid}_detail.png", 520)
        nh, nw = round(h * 960 / max(h, w)), round(w * 960 / max(h, w))
        inp = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        rgb_input = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        overlay_input = Image.fromarray((rgb_input * .5 + lut[inp] * .5).astype(np.uint8))
        panel([Image.fromarray(rgb_input), overlay_input], ["960长边有效输入", "输入缩放后标签"], OUT / f"{sid}_input960.png", 700)
        details = []
        for change in changes:
            reg = by_id[change["region_id"]]
            region_index = next(i for i, r in enumerate(draft["regions"]) if r["id"] == reg["id"])
            owned = (owner == region_index) & (mask == change["new"])
            details.append({**change, "working_pixels": int(owned.sum()), "input960_pixels": int(cv2.resize(owned.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).sum())})
        checks.append({"id": sid, "working_wh": [w, h], "input_valid_wh": [nw, nh], "input_tensor_hw": [(nh + 31) // 32 * 32, (nw + 31) // 32 * 32],
                       "class_IDs": [int(v) for v in np.unique(mask)], "parent_class_roundtrip_exact": True, "geometry_unchanged": True,
                       "ignore_exact": True, "labelme_raster_exact": True, "new_class_pixels": {str(i): int((mask == i).sum()) for i in [10, 11, 12]},
                       "owner_map_exact_to_parent": True, "owner_map_sha256": hashlib.sha256(owner.tobytes()).hexdigest(),
                       "region_pixel_scope": "最终可见owner；同类后写遮挡也排除", "regions": details, "human_review": "pending", "training_allowed": False})
        records.append({"id": sid, "parent": files, "new_annotation_sha256": sha(DATA / "annotations" / f"{sid}.json"),
                        "mask_sha256": sha(DATA / "masks" / f"{sid}.png"), "changes": changes})
        assert all(sha(ROOT / f["path"]) == f["sha256"] for f in files.values())
    save(DATA / "manifest.json", {"schema_version": VERSION, "human_review": "pending", "training_allowed": False,
                                 "paper_box_positive_images": 0, "items": records})
    save(OUT / "technical_checks.json", {"passed": True, "scope": "尺寸/ID/几何/父类回并/ignore/Labelme栅格，不是人工验收", "rows": checks})
    cards = []
    for sid in IDS:
        links = " · ".join(f"<a href='../../data/semantic13_annotation_pilot_v1/{folder}/{sid}.{ext}'>{label}</a>" for folder, ext, label in [
            ("annotations", "json", "可编辑规范JSON"), ("labelme_exports", "json", "Labelme JSON"), ("masks", "png", "单通道掩膜")])
        cards.append(f"<section><h2>{sid}：待复核</h2><p>{links}</p><img src='{sid}_review.png'><details><summary>新类别区域放大与960输入</summary><img src='{sid}_detail.png'><img src='{sid}_input960.png'></details></section>")
    document = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>十三类首批四张复核</title>
<style>body{max-width:1500px;margin:26px auto;padding:0 18px;font:17px/1.7 system-ui;background:#f5f7fa;color:#172033}section{background:white;padding:18px;margin:22px 0}img{max-width:100%;height:auto}a{color:#075bb5}.note{background:#fff2cf;padding:16px}</style>
<h1>十三类首批4张：新语义等待人工复核</h1><p class='note'>紫色=椅子10，深绿色=树木12；浅蓝仍是其他静态实体5。旧几何、孔洞与灰色ignore复用，旧批准不覆盖本次细分类别。本批没有纸箱正例。当前E视频候选仍为十类，不能把这里的草稿当作已训练识别效果。</p>
<p>请集中确认C05/C06/C17的椅背、座面、扶手与细腿是否应归椅子，以及X14两个可见树干/根部是否应归树木；树冠仍忽略、灌木仍其他植被。未实际看过请注明未复核。技术检查通过不等于真人验收。</p>""" + "".join(cards) + "<p><a href='technical_checks.json'>尺寸、ID、坐标和输入可见性检查</a></p></html>"
    (OUT / "review.html").write_text(document, encoding="utf-8")
    save(OUT / "generation.json", {"script": str(Path(__file__).relative_to(ROOT)), "sha256": sha(Path(__file__)), "new_model_forwards": 0, "new_training_steps": 0})
    print(json.dumps({"completed": True, "images": IDS, "review": str(OUT / "review.html"), "human_review": "pending"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

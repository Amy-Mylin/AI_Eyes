"""扩展已有可编辑轮廓的细类监督，保留人工复核关口和父版本证据。"""

import copy
import hashlib
import html
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from annotation_pilot_v1 import font, rasterize, region_mask


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ROOT / "results/development_pilot_v1/frozen_inputs"
APPROVED = ROOT / "data/semantic13_annotation_pilot_v1"
DATA = ROOT / "data/semantic13_expansion_v1"
OUT = ROOT / "results/semantic13_expansion_v1"
VERSION = "pilot-v0.3-draft1"
PRIOR_IDS = {"C05", "C06", "C17", "X14"}
FOCUS = ["C02", "C14", "C18", "C19", "C01", "C13", "X22"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def decision(sid, region):
    """这些是逐图查看后的显式决定，不是用模型预测代替人工标签。"""
    old, rid = region["class_id"], region["id"]
    chair = (
        (sid == "C02" and (rid.startswith("central_") or "chair_" in rid))
        or (sid == "C14" and old == 5)
        or (sid == "C18" and "chair_" in rid)
        or (sid == "C19" and rid.startswith(("left_rear_", "middle_rear_", "right_side_")))
    )
    if chair:
        assert old == 5
        return 10, "可确认座椅的可见部件；不改变孔洞、阴影、遮挡或细腿宽度"
    if (sid, rid) in {
        ("C01", "palm_trunk"), ("C13", "left_trunk"),
        ("C13", "central_trunk"), ("X22", "overhang_branch"),
    }:
        assert old == 8
        return 12, "图像上下文支持树干或树枝；不据此推断距离、净空或碰撞"
    if old == 8:
        confirmed_other = {
            ("C01", "shrubs_left"), ("C01", "banana_plants"),
            ("X13", "pillar_vines"), ("X17", "left_plants_front"),
            ("X17", "right_plants_mid"), ("X17", "right_plants_front"),
            ("X22", "plants_bank_lower"), ("X22", "plants_front_right"),
        }
        if (sid, rid) in confirmed_other:
            return 8, "现有区域可辨为灌木、地表或装饰植物/藤蔓，暂保留其他植被；请复核"
        return 255, "旧粗植被区域混有树冠/灌木或缺少可分边界，不能作为其他植被的确定负例"
    if (sid, rid) == ("C11", "right_cropped_object"):
        return 255, "裁切实体细类依据不足，保留父类记录，细类损失排除"
    if old == 5:
        return 5, "复用墙面、栏杆、立柱、容器或其他可见实体；排除本轮椅子/纸箱细类，待复核"
    return old, "复用原类别和轮廓"


def panel(images, titles, path, height=620):
    sheet = Image.new("RGB", (460 * len(images), height + 50), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (im, title) in enumerate(zip(images, titles)):
        draw.text((460 * i + 8, 9), title, font=font(17), fill="#172033")
        view = ImageOps.contain(im, (444, height))
        sheet.paste(view, (460 * i + (460 - view.width) // 2, 47))
    sheet.save(path, quality=90)


def derive(sid, lut):
    parent = PARENTS / sid
    paths = {k: parent / n for k, n in {
        "image": "image.png", "mask": "mask.png", "annotation": "annotation.json"
    }.items()}
    files = {k: {"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for k, p in paths.items()}
    original = json.loads(paths["annotation"].read_text(encoding="utf-8"))
    assert original["human_review"]["status"] == "approved"
    work = Image.open(paths["image"]).convert("RGB")
    truth = np.asarray(Image.open(paths["mask"]))
    assert np.array_equal(rasterize(original, work.size), truth)
    draft = copy.deepcopy(original)
    draft.update(
        schema_version=VERSION,
        status="assistant_draft_pending_human_review",
        annotation_origin="助手查看源图和既有区域后派生细类；不是模型伪标签；新语义未获真人复核",
        human_review={"status": "pending", "reviewer": None},
        is_human_ground_truth=False, training_allowed=False,
        ground_truth_scope="待人工复核的十三类派生标签，不能计作已审核真值",
        parent_version={"schema_version": original["schema_version"], "files": files,
                        "parent_review_status": "approved"},
    )
    changes = []
    owner = np.full(truth.shape, -1, np.int16)
    for i, (old, reg) in enumerate(zip(original["regions"], draft["regions"])):
        if reg.get("holes"):
            raise ValueError(f"{sid}/{reg['id']}存在孔洞，须实现无损导出后才能继续")
        ident, reason = decision(sid, old)
        reg["class_id"] = ident
        reg["review_status"] = "pending"
        reg["semantic_migration"] = {"parent_class_id": old["class_id"], "reason": reason}
        if old["class_id"] != 255 and ident == 255:
            reg["ignore_reason"] = "subclass_ambiguous_" + reg["id"]
        if ident != old["class_id"]:
            changes.append({"region_id": reg["id"], "old": old["class_id"], "new": ident, "reason": reason})
        assert reg["points"] == old["points"]
        owner[region_mask(reg, work.size)] = i
    by_id = {r["id"]: r for r in draft["regions"]}
    for risk in draft.get("risk_regions", []):
        risk["parent_expected_class_ids"] = risk["expected_class_ids"]
        risk["expected_class_ids"] = sorted({by_id[r]["class_id"] for r in risk["region_ids"] if by_id[r]["class_id"] != 255})
        risk["review_status"] = "pending"
        risk["metric_status"] = "not_scored_pending_human"
    draft["review_questions"] = [
        "紫色椅子10和深绿色树木12是否正确？旧孔洞与细腿轮廓复用，不补全遮挡。",
        "新增灰色排除区是否仍缺细类依据？其他静态实体/其他植被是否混入了椅子、纸箱或树木？",
    ]
    draft["known_limits"] += ["本批纸箱正例0；没有新增独立采集场次；父轮廓粗略边界保留"]
    mask = rasterize(draft, work.size)
    assert set(np.unique(mask)) <= set(range(13)) | {255}
    assert not np.any((truth == 255) & (mask != 255))
    back = np.arange(256, dtype=np.uint8)
    back[10], back[11], back[12] = 5, 5, 8
    kept = mask != 255
    assert np.array_equal(back[mask[kept]], truth[kept])
    save(DATA / "annotations" / f"{sid}.json", draft)
    mask_path = DATA / "masks" / f"{sid}.png"
    Image.fromarray(mask).save(mask_path)
    assert np.array_equal(np.asarray(Image.open(mask_path)), mask)
    w, h = work.size
    lm = {
        "version": "5.5.0", "flags": {"human_review_pending": True},
        "imagePath": Path(os.path.relpath(paths["image"], DATA / "labelme_exports")).as_posix(),
        "imageData": None, "imageHeight": h, "imageWidth": w,
        "shapes": [{"label": str(r["class_id"]),
                    "points": [[round(x / 1000 * (w - 1)), round(y / 1000 * (h - 1))] for x, y in r["points"]],
                    "description": r["id"], "shape_type": "polygon", "group_id": None,
                    "flags": {"human_review_pending": True}}
                   for r in draft["regions"]],
    }
    lm_path = DATA / "labelme_exports" / f"{sid}.json"
    save(lm_path, lm)
    lm = json.loads(lm_path.read_text(encoding="utf-8"))
    reconstructed = Image.new("L", work.size, 255)
    draw = ImageDraw.Draw(reconstructed)
    for shape in lm["shapes"]:
        draw.polygon([tuple(p) for p in shape["points"]], fill=int(shape["label"]))
    assert np.array_equal(mask, np.asarray(reconstructed))
    assert (lm_path.parent / lm["imagePath"]).is_file()
    rgb = np.asarray(work)
    alpha = np.where(mask == 255, .12, .48)[..., None]
    blend = Image.fromarray((rgb * (1 - alpha) + lut[mask] * alpha).astype(np.uint8))
    panel([work, blend, Image.fromarray(lut[mask])], [sid + "原图", "待审十三类叠加", "标签颜色预览"], OUT / f"{sid}_review.jpg")
    blend.save(OUT / f"{sid}_overlay.jpg", quality=92)
    nh, nw = round(h * 960 / max(h, w)), round(w * 960 / max(h, w))
    small = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    small_rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    small_view = Image.fromarray((small_rgb * .55 + lut[small] * .45).astype(np.uint8))
    panel([Image.fromarray(small_rgb), small_view], ["960长边有效输入", "同尺寸最近邻标签"], OUT / f"{sid}_input960.jpg")
    # 统计最终可见区域，后写同类物体遮挡也不能重复计数。
    regions = []
    focus_mask = np.zeros(mask.shape, bool)
    for i, reg in enumerate(draft["regions"]):
        is_subclass_exclusion = reg.get("ignore_reason", "").startswith("subclass_")
        if reg["class_id"] not in [10, 12] and not is_subclass_exclusion:
            continue
        visible = owner == i
        count = int(visible.sum())
        shrunk = cv2.resize(visible.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        regions.append({"region_id": reg["id"], "class_id": reg["class_id"],
                        "working_pixels": count, "input960_pixels": int(shrunk.sum()),
                        "vanished_at_input": bool(count and not shrunk.any())})
        if reg["class_id"] in [10, 12]:
            focus_mask |= visible
    if not focus_mask.any():
        focus_mask = (truth != 255) & (mask == 255)
    if not focus_mask.any():
        focus_mask = kept
    yy, xx = np.where(focus_mask)
    crop = (max(0, int(xx.min()) - 30), max(0, int(yy.min()) - 30),
            min(w, int(xx.max()) + 31), min(h, int(yy.max()) + 31))
    panel([work.crop(crop), blend.crop(crop)], [sid + "关键区域原图", "细类或排除区待审"], OUT / f"{sid}_detail.jpg", 540)
    risks = []
    for risk in draft.get("risk_regions", []):
        roi = region_mask(risk, work.size)
        target = np.zeros(mask.shape, bool)
        for rid in risk["region_ids"]:
            idx = next(i for i, reg in enumerate(draft["regions"]) if reg["id"] == rid)
            target |= owner == idx
        target &= roi & kept
        reduced = cv2.resize(target.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        risks.append({"id": risk["id"], "risk_type": risk.get("risk_type"),
                      "region_ids": risk["region_ids"], "expected_class_ids": risk["expected_class_ids"],
                      "working_pixels": int(target.sum()), "input960_pixels": int(reduced.sum()),
                      "vanished_at_input": bool(target.any() and not reduced.any()),
                      "human_review": "pending", "prediction_evaluation": "not_run"})
    excluded = int(((truth != 255) & (mask == 255)).sum())
    record = {
        "id": sid, "parent": files, "annotation": (DATA / "annotations" / f"{sid}.json").relative_to(ROOT).as_posix(),
        "annotation_sha256": sha(DATA / "annotations" / f"{sid}.json"),
        "mask": mask_path.relative_to(ROOT).as_posix(), "mask_sha256": sha(mask_path),
        "human_review": "pending", "training_allowed": False, "changes": changes,
    }
    check = {
        "id": sid, "working_wh": [w, h], "input_valid_wh": [nw, nh],
        "input_tensor_hw": [(nh + 31) // 32 * 32, (nw + 31) // 32 * 32],
        "class_ids": [int(x) for x in np.unique(mask)], "single_channel_uint8": mask.ndim == 2 and mask.dtype == np.uint8,
        "labelme_roundtrip_exact": True, "original_ignore_preserved": True,
        "kept_pixels_parent_class_roundtrip_exact": True, "geometry_and_order_unchanged": True,
        "parent_valid_pixels": int((truth != 255).sum()), "valid_pixels": int(kept.sum()),
        "additional_ignore_pixels": excluded,
        "additional_ignore_fraction_of_parent_valid": excluded / max(1, int((truth != 255).sum())),
        "class_pixels": {str(i): int((mask == i).sum()) for i in range(13)},
        "changed_region_visibility": regions, "risk_visibility": risks,
        "training_allowed": False, "human_review": "pending",
    }
    assert all(sha(ROOT / f["path"]) == f["sha256"] for f in files.values())
    return record, check


def main():
    if DATA.exists():
        raise FileExistsError("本批派生已存在；不得覆盖待审或已审版本，请另建明确修订")
    for sub in ["annotations", "masks", "labelme_exports"]:
        (DATA / sub).mkdir(parents=True, exist_ok=False)
    OUT.mkdir(exist_ok=True)
    schema = json.loads((APPROVED / "label_schema_draft.json").read_text(encoding="utf-8"))
    schema.update(status="assistant_draft_pending_human_review", training_allowed=False,
                  human_ground_truth=False, reviewed_sample_ids=[],
                  review_scope="只继承类别定义；新增24张语义尚未人工批准")
    schema.pop("review_evidence", None)
    save(DATA / "label_schema_draft.json", schema)
    lut = np.full((256, 3), 145, np.uint8)
    for row in schema["classes"]:
        lut[row["id"]] = row["rgb"]
    records, checks = [], []
    source_ids = sorted(p.name for p in PARENTS.iterdir() if p.is_dir())
    approved_before = {p: sha(p) for p in APPROVED.rglob("*") if p.is_file()}
    for sid in source_ids:
        if sid not in PRIOR_IDS:
            rec, check = derive(sid, lut)
            records.append(rec)
            checks.append(check)
            print(sid, "draft_ready", flush=True)
    assert len(records) == 24
    assert all(sha(p) == digest for p, digest in approved_before.items())
    save(DATA / "manifest.json", {"schema_version": VERSION, "human_review": "pending",
         "training_allowed": False, "paper_box_positive_images": 0, "items": records,
         "prior_approved_ids_not_regenerated": sorted(PRIOR_IDS)})
    save(OUT / "technical_checks.json", {"passed": True, "rows": checks,
         "prior_approved_files_unchanged": True, "scope": "技术检查不是人工标注批准或模型质量验收"})
    rows_by_id = {c["id"]: c for c in checks}
    cards = []
    for sid in FOCUS + [r["id"] for r in records if r["id"] not in FOCUS]:
        c = rows_by_id[sid]
        n10, n12 = c["class_pixels"]["10"], c["class_pixels"]["12"]
        links = " · ".join(f"<a href='../../data/semantic13_expansion_v1/{folder}/{sid}.{ext}'>{label}</a>"
                           for folder, ext, label in [("annotations", "json", "可编辑规范JSON"),
                                                      ("labelme_exports", "json", "Labelme"), ("masks", "png", "单通道掩膜")])
        warnings = "；".join(f"{r['region_id']}缩小后消失" for r in c["changed_region_visibility"] if r["vanished_at_input"])
        cards.append(f"<section id='{sid}'><h2>{sid}：助手草稿，待复核</h2><p>{links}</p>"
                     f"<p>椅子像素 {n10:,}；树木像素 {n12:,}；新增排除 {c['additional_ignore_pixels']:,}像素"
                     f"（父有效区域的{c['additional_ignore_fraction_of_parent_valid']:.1%}）。{html.escape(warnings)}</p>"
                     f"<img loading='lazy' src='{sid}_review.jpg'><details><summary>关键区域放大和960输入</summary>"
                     f"<img loading='lazy' src='{sid}_detail.jpg'><img loading='lazy' src='{sid}_input960.jpg'></details></section>")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>十三类扩展：新增24张集中复核</title>
<style>body{max-width:1450px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;background:#f3f5f8;color:#172033}section{background:white;padding:18px;margin:22px 0}img{max-width:100%;height:auto}a{color:#075bb5}.note{padding:16px;background:#fff0c7}nav{position:sticky;top:0;background:#fff;padding:8px}</style>
<h1>十三类扩展：新增24张待人工复核</h1>
<p class="note">这是训练标签草稿，不是模型识别结果。原四张C05/C06/C17/X14的批准保持，无需重审。紫色=椅子10，深绿色=树木12；灰色=忽略，不能理解为能走或空间未知已经实现。本轮纸箱正例0，未训练。</p>
<p>先看前7张新椅子/树木区域，再看余17张保留类别与新增排除是否合理。轮廓、孔洞、细杆宽度和原ignore复用；树冠混合区域缺乏细类边界时暂排除，不把树木当作其他植被负例。缩小后仍有像素不代表已看清边界或能被模型检出。</p>
<p>请看完后集中回复通过的图号和需要修改的位置；未看过写“未复核”。这次请求仅针对新增24张语义，旧四张不重复批准。没有你的实际复核，不能进入对应训练标签。</p>
<nav>""" + " · ".join(f"<a href='#{r['id']}'>{r['id']}</a>" for r in records) + "</nav>" + "".join(cards) + "<p><a href='technical_checks.json'>技术检查</a> · <a href='readiness.json'>数据覆盖与训练准入</a></p></html>"
    (OUT / "review.html").write_text(page, encoding="utf-8")
    coverage = {str(i): {"positive_images": 0, "pixels": 0} for i in range(13)}
    for sid in source_ids:
        path = (APPROVED if sid in PRIOR_IDS else DATA) / "masks" / f"{sid}.png"
        mask = np.asarray(Image.open(path))
        for i in range(13):
            count = int((mask == i).sum())
            coverage[str(i)]["positive_images"] += int(count > 0)
            coverage[str(i)]["pixels"] += count
    save(OUT / "readiness.json", {
        "purpose": "preparation_only_not_training_authorization", "schema_version": VERSION,
        "development_images": 28, "prior_human_approved": 4, "new_pending": 24,
        "class_coverage_including_unreviewed_drafts": coverage,
        "independent_test_images": 0, "independent_generalization_claim": False,
        "training_allowed": False,
        "blockers": ["新增24张语义尚待真人复核", "纸箱正例0，完整十三类监督未覆盖", "新增独立场景/采集批次未到，不作独立质量验收"],
        "next_training_scope": "复核及相应类别/来源/分组检查后，冻结独立的1至3轮链路检查配置；不由本文件启动",
        "new_model_forwards": 0, "new_optimizer_steps": 0,
    })
    save(OUT / "generation.json", {"script": Path(__file__).relative_to(ROOT).as_posix(),
         "script_sha256": sha(Path(__file__)), "new_drafts": 24, "new_training_steps": 0,
         "source_images_are_existing_development_not_independent_test": True})
    print(json.dumps({"completed": True, "new_drafts": 24, "review": str(OUT / "review.html")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

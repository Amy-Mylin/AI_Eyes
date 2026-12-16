"""首批试标的数据准备、草稿栅格化和检查；不会训练或生成真人验收结论。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/xiamen_annotation_pilot_v1"
RESULTS = ROOT / "results/xiamen_annotation_pilot_v1"
IDS = ("X01", "X08", "X17", "X22")
CLASSES = [
    (0, "步行硬质表面候选", (244, 190, 70)),
    (1, "车行道路", (128, 100, 160)),
    (2, "自然地面", (155, 120, 70)),
    (3, "台阶结构", (240, 100, 50)),
    (4, "路沿或地面突变边缘候选", (250, 220, 20)),
    (5, "静态实体", (50, 155, 215)),
    (6, "人", (225, 65, 90)),
    (7, "车辆", (70, 80, 190)),
    (8, "植被物体", (70, 155, 80)),
    (9, "其他明确背景", (145, 195, 220)),
]
COLORS = {i: c for i, _, c in CLASSES} | {255: (110, 110, 110)}


def annotation_content_hash(annotation):
    """复核绑定到具体几何内容；后续编辑区域会使原批准自动失效。"""
    content = {key: annotation[key] for key in (
        "sample_id", "schema_version", "coordinate_system", "regions", "risk_regions"
    )}
    # 复核状态不是几何内容，避免写入状态本身改变摘要。
    content = json.loads(json.dumps(content))
    for item in content["regions"] + content["risk_regions"]:
        item.pop("review_status", None)
        item.pop("metric_status", None)
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def review_is_current(annotation):
    review = annotation.get("human_review", {})
    return (
        review.get("status") == "approved"
        and bool(review.get("reviewer"))
        and bool(review.get("reviewed_at"))
        and annotation.get("is_human_ground_truth") is True
        and review.get("approved_content_sha256") == annotation_content_hash(annotation)
    )


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def font(size=20):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT / "results/xiamen_ns_v1/inputs.json").read_text(encoding="utf-8"))["items"]
    entries = {e["id"]: e for e in entries}
    manifest_path = DATA / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"items": []}
    manifest = previous["items"]
    for ident in IDS:
        if any(item["id"] == ident for item in manifest):
            continue
        source = ROOT / entries[ident]["path"]
        with Image.open(source) as raw:
            raw_size = list(raw.size)
            orientation = raw.getexif().get(274, 1)
            oriented = ImageOps.exif_transpose(raw).convert("RGB")
        size = oriented.size
        ratio = min(1, 2048 / max(size))
        work_size = (round(size[0] * ratio), round(size[1] * ratio))
        work = oriented.resize(work_size, Image.Resampling.LANCZOS)
        target = DATA / "working_images" / f"{ident}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        work.save(target)
        record = {
            "id": ident, "source": str(source.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_page": entries[ident].get("file_page"),
            "author": entries[ident].get("author"), "license": entries[ident].get("license"),
            "license_url": entries[ident].get("license_url"), "place": entries[ident].get("place"),
            "raw_wh": raw_size, "exif_orientation": orientation, "oriented_wh": list(size),
            "working_wh": list(work_size), "working_image": str(target.relative_to(ROOT)),
            "oriented_to_working": [[work_size[0] / size[0], 0, 0], [0, work_size[1] / size[1], 0], [0, 0, 1]],
            "coordinates": "polygon points normalized to 0..1000 separately in x and y; pixel-center scaling uses (W-1,H-1)",
            "annotation_status": "assistant_draft", "human_review_status": "pending",
        }
        manifest.append(record)
        preview = work.copy()
        preview.thumbnail((900, 900))
        preview.save(RESULTS / f"{ident}_source_preview.jpg", quality=92)
    write_json(manifest_path, {**previous, "items": manifest, "human_ground_truth": False, "split": "pilot_development_only", "review_scope": "查看逐图human_review_status，不以整批字段代替逐图复核"})
    schema_path = DATA / "label_schema_draft.json"
    if schema_path.exists():
        return
    write_json(schema_path, {
        "version": "pilot-v0.2", "classes": [{"id": i, "name": n, "rgb": c} for i, n, c in CLASSES],
        "ignore_id": 255, "allowed_values": list(range(10)) + [255],
        "static_entity_language_limit": "只能描述存在障碍，不可据合并类别补造椅子、纸箱或关闭的门",
        "human_ground_truth": False,
    })


def points(points_norm, size):
    w, h = size
    return [(round(x / 1000 * (w - 1)), round(y / 1000 * (h - 1))) for x, y in points_norm]


def region_mask(region, size):
    result = Image.new("L", size, 0)
    draw = ImageDraw.Draw(result)
    draw.polygon(points(region["points"], size), fill=1)
    for hole in region.get("holes", []):
        draw.polygon(points(hole, size), fill=0)
    return np.asarray(result).astype(bool)


def rasterize(annotation, size):
    # 保守初始化为ignore；仅由明确的可编辑区域覆盖，后写的可见前景覆盖底层。
    mask = np.full((size[1], size[0]), 255, dtype=np.uint8)
    for region in annotation["regions"]:
        mask[region_mask(region, size)] = region["class_id"]
    return mask


def colored(mask):
    lut = np.zeros((256, 3), np.uint8)
    for ident, rgb in COLORS.items():
        lut[ident] = rgb
    return Image.fromarray(lut[mask])


def overlay(work, mask):
    base = np.asarray(work).astype(np.float32)
    color = np.asarray(colored(mask)).astype(np.float32)
    alpha = np.where(mask == 255, 0.13, 0.42)[..., None]
    return Image.fromarray(np.clip(base * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8))


def annotate_panel(im, heading, max_size=(680, 720)):
    preview = ImageOps.contain(im, max_size)
    panel = Image.new("RGB", (max_size[0], max_size[1] + 54), "white")
    panel.paste(preview, ((max_size[0] - preview.width) // 2, 54))
    ImageDraw.Draw(panel).text((10, 10), heading, font=font(20), fill=(20, 20, 20))
    return panel


def render(preserve_existing_masks=False):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    checks, records, risk_records, ignore_records = [], [], [], []
    for e in manifest["items"]:
        ident = e["id"]
        annotation = json.loads((DATA / "annotations" / f"{ident}.json").read_text(encoding="utf-8"))
        approved = review_is_current(annotation)
        review_status = "approved" if approved else "pending"
        review_label = "用户单人复核通过（试标）" if approved else "助手草稿，待人工复核"
        e["annotation_status"] = "human_reviewed_assistant_annotation" if approved else "assistant_draft"
        e["human_review_status"] = review_status
        work = Image.open(ROOT / e["working_image"]).convert("RGB")
        size = work.size
        mask = rasterize(annotation, size)
        owners = np.full(mask.shape, -1, np.int16)
        for index, region in enumerate(annotation["regions"]):
            owners[region_mask(region, size)] = index
        ignore_records.append({"sample_id": ident, "region_id": "unassigned",
                               "pixels": int(((mask == 255) & (owners == -1)).sum()),
                               "reason": "未勾画区域，排除评分；不能宣称全部因图像不可辨认", "human_review_status": review_status})
        for index, region in enumerate(annotation["regions"]):
            if region["class_id"] == 255:
                ignore_records.append({"sample_id": ident, "region_id": region["id"],
                                       "pixels": int(((mask == 255) & (owners == index)).sum()),
                                       "reason": region.get("ignore_reason", region.get("note", "待说明")),
                                       "note": region.get("note", ""), "human_review_status": review_status})
        target = DATA / "masks" / f"{ident}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        if preserve_existing_masks and target.exists():
            with Image.open(target) as current_mask:
                if current_mask.mode != "L" or not np.array_equal(np.asarray(current_mask), mask):
                    raise ValueError(f"保留模式拒绝覆盖不同mask：{ident}")
        else:
            Image.fromarray(mask).save(target)
        mixed = overlay(work, mask)
        panels = [annotate_panel(work, f"{ident} 工作图"), annotate_panel(mixed, review_label), annotate_panel(colored(mask), "类别掩膜；灰色为ignore")]
        sheet = Image.new("RGB", (sum(p.width for p in panels), max(p.height for p in panels)), "white")
        x = 0
        for panel in panels:
            sheet.paste(panel, (x, 0)); x += panel.width
        preview_path = RESULTS / "overlays" / f"{ident}.jpg"
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(preview_path, quality=94)

        scale = 960 / max(size)
        net_size = (round(size[0] * scale), round(size[1] * scale))
        net_rgb = work.resize(net_size, Image.Resampling.BILINEAR)
        net_mask = Image.fromarray(mask).resize(net_size, Image.Resampling.NEAREST)
        net_dir = RESULTS / "network_inputs"
        net_dir.mkdir(parents=True, exist_ok=True)
        net_rgb.save(net_dir / f"{ident}_rgb.png")
        net_mask.save(net_dir / f"{ident}_mask.png")
        pad_wh = [((net_size[0] + 31) // 32) * 32, ((net_size[1] + 31) // 32) * 32]

        for risk in annotation.get("risk_regions", []):
            roi = region_mask(risk, size)
            # 评测对象关联可编辑实体区域，避免把同ROI内的背景墙也计成栏杆。
            selected = np.zeros_like(mask, dtype=bool)
            for region in annotation["regions"]:
                if region["id"] in risk.get("region_ids", []):
                    selected |= region_mask(region, size)
            expected = roi & selected & np.isin(mask, risk["expected_class_ids"])
            resized = np.asarray(Image.fromarray(expected.astype(np.uint8)).resize(net_size, Image.Resampling.NEAREST)) > 0
            widths = []
            for a, b in risk.get("width_probes", []):
                pix = points([a, b], size)
                widths.append(float(np.linalg.norm(np.array(pix[0]) - np.array(pix[1]))) * scale)
            row = {"sample_id": ident, "risk_id": risk["id"], "risk_type": risk["risk_type"],
                   "working_expected_pixels": int(expected.sum()), "network_expected_pixels": int(resized.sum()),
                   "width_probes_network_px": widths,
                   "visibility_flag": "requires_visual_review" if not widths else ("subpixel" if min(widths) < 1 else ("thin_under_3px" if min(widths) < 3 else "review_required")),
                   "visibility_note": "探针来自助手草稿，像素保留不等于RGB可辨认；阈值只是人工复核提示",
                   "human_review_status": review_status, "miss_rate": None,
                   "reason_no_miss_rate": "本步不评分；需兼容10类的预测、明确对象范围和阈值，未复核样本仍排除"}
            risk_records.append(row)
            xs, ys = zip(*points(risk["points"], size))
            box = (max(0, min(xs)-20), max(0, min(ys)-20), min(size[0], max(xs)+21), min(size[1], max(ys)+21))
            net_box = (max(0, int(box[0]*scale)), max(0, int(box[1]*scale)), min(net_size[0], int(box[2]*scale)+1), min(net_size[1], int(box[3]*scale)+1))
            crop_panels = [annotate_panel(work.crop(box), "工作图局部", (520, 420)), annotate_panel(mixed.crop(box), "用户复核试标局部" if approved else "草稿局部", (520, 420)), annotate_panel(net_rgb.crop(net_box), "960输入局部放大（不增加细节）", (520, 420))]
            crop_sheet = Image.new("RGB", (1560, 474), "white")
            for j, p in enumerate(crop_panels): crop_sheet.paste(p, (j*520, 0))
            detail = RESULTS / "details" / f"{ident}_{risk['id']}.jpg"
            detail.parent.mkdir(parents=True, exist_ok=True)
            crop_sheet.save(detail, quality=94)

        unique, counts = np.unique(mask, return_counts=True)
        valid_coords = all(0 <= c <= 1000 for r in annotation["regions"] + annotation.get("risk_regions", []) for point in r["points"] for c in point)
        known = set(unique.tolist()).issubset(set(range(10)) | {255})
        region_ids = [region["id"] for region in annotation["regions"]]
        linked = all(set(risk.get("region_ids", [])).issubset(set(region_ids)) for risk in annotation.get("risk_regions", []))
        check = {"id": ident, "working_wh": size, "mask_wh": Image.open(target).size,
                 "mask_mode": Image.open(target).mode, "dtype": str(mask.dtype), "allowed_ids_pass": known,
                 "normalized_coordinates_pass": valid_coords,
                 "size_match": list(size) == e["working_wh"], "source_unchanged": hashlib.sha256((ROOT/e["source"]).read_bytes()).hexdigest() == e["source_sha256"],
                 "pixels_per_class": dict(zip(map(str, unique.tolist()), counts.tolist())), "ignore_fraction": float((mask == 255).mean()),
                 "network_valid_wh": net_size, "network_padded_wh": pad_wh,
                 "regions": len(annotation["regions"]), "risk_regions": len(annotation.get("risk_regions", [])),
                 "region_ids_unique": len(region_ids) == len(set(region_ids)), "risk_links_valid": linked,
                 "human_review_status": review_status, "is_ground_truth": approved}
        checks.append(check)
        labelme_shapes = []
        for idx, region in enumerate(annotation["regions"]):
            labelme_shapes.append({"label": f"{region['class_id']:02d}", "points": [list(v) for v in points(region["points"], size)],
                                   "group_id": idx, "shape_type": "polygon", "flags": {"assistant_draft": not approved},
                                   "description": region["id"] + " | " + region.get("note", "")})
        write_json(DATA / "labelme_exports" / f"{ident}.json", {
            "version": "5.0.0", "flags": {"assistant_draft": not approved, "human_reviewed": approved}, "shapes": labelme_shapes,
            "imagePath": f"../working_images/{ident}.png", "imageData": None,
            "imageHeight": size[1], "imageWidth": size[0],
            "export_note": "供支持Labelme结构的工具导入；未实际安装/打开Labelme验证。原始规范化区域JSON是当前主文件，编辑后需重新核对风险区域关联。",
        })
        records.append({"id": ident, "review_status": review_status, "reviewer": annotation.get("human_review", {}).get("reviewer") or "", "source": e["source"], "disputes": "；".join(annotation.get("review_questions", []))})

    all_reviewed = all(c["is_ground_truth"] for c in checks)
    manifest["human_ground_truth"] = all_reviewed
    write_json(DATA / "manifest.json", manifest)
    write_json(RESULTS / "checks.json", {"samples": checks, "technical_checks_pass": all(c["allowed_ids_pass"] and c["normalized_coordinates_pass"] and c["size_match"] and c["source_unchanged"] and c["region_ids_unique"] and c["risk_links_valid"] for c in checks), "human_review_pass": all_reviewed, "training_allowed_by_this_result": False})
    write_json(RESULTS / "risk_visibility.json", risk_records)
    write_json(RESULTS / "ignore_regions.json", ignore_records)
    with (RESULTS / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    legend = " · ".join(f'<span style="border-left:12px solid rgb{c};padding-left:4px">{i} {html.escape(n)}</span>' for i, n, c in CLASSES)
    reviewed_count = sum(c["is_ground_truth"] for c in checks)
    parts = [f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>厦门试标复核</title><style>body{{font:16px system-ui;max-width:1200px;margin:24px auto;padding:0 16px;color:#222}}img{{width:100%;height:auto}}section{{margin:40px 0}}a{{color:#175eb1}}.warning{{background:#fff3cd;padding:16px}}.legend{{display:flex;gap:12px;flex-wrap:wrap}}li{{margin:8px 0}}</style><h1>厦门试标复核 · {len(checks)}张</h1><p class="warning">{reviewed_count}张已获用户单人复核，{len(checks)-reviewed_count}张为待人工复核草稿。复核状态以逐图记录为准，不代表专业双人精标或模型通过。灰色为ignore。此页没有模型预测、距离或通行指令。</p><div class="legend">'+legend+'</div>']
    parts += ['<p>跳转：' + ' · '.join(f'<a href="#{r["id"]}">{r["id"]}（{r["review_status"]}）</a>' for r in records) + '</p>']
    for e, rec in zip(manifest["items"], records):
        ident=e["id"]
        data_url = os.path.relpath(DATA, RESULTS).replace("\\", "/")
        parts += [f'<section id="{ident}"><h2>{ident} · {html.escape(e.get("place") or "厦门素材")}</h2><p>复核状态：{rec["review_status"]}；{html.escape(rec["reviewer"])}</p><p>{html.escape(rec["disputes"])}</p><img src="overlays/{ident}.jpg" alt="{ident}标注叠加"><p><a href="{data_url}/annotations/{ident}.json">可编辑区域JSON</a> · <a href="{data_url}/masks/{ident}.png">单通道类别PNG</a></p>']
        for risk in [r for r in risk_records if r["sample_id"]==ident]:
            parts += [f'<details><summary>{html.escape(risk["risk_id"])} · {html.escape(risk["risk_type"])}</summary><img src="details/{ident}_{risk["risk_id"]}.jpg" alt="关键区域局部"></details>']
        parts += [f'<p>来源：<a href="{html.escape(e.get("source_page") or "")}">原始文件页</a>；作者：{html.escape(e.get("author") or "见来源") }；许可：{html.escape(e.get("license") or "见来源") }。预览仅作缩放与标签叠加。</p></section>']
    footer = '本批10张已获用户单人复核，保留既有ignore和粗略边界范围。后续修改区域须重新复核。' if all_reviewed else '请按待复核样图ID和区域说明需要修改的位置；未复核图片不能自动作为真值。'
    parts += ['<p>' + footer + '训练另需真实场景、许可和独立场次划分等检查。</p></html>']
    page = "\n".join(parts)
    (RESULTS / "review.html").write_text(page, encoding="utf-8")
    second_ids = {"X04", "X05", "X06", "X07", "X13", "X14"}
    second_sections = [m.group(0) for m in re.finditer(r'<section id="(X\d+)">.*?</section>', page, re.S)
                       if m.group(1) in second_ids]
    if second_sections:
        intro = page.split("<h1>", 1)[0] + '<h1>第二批6张试标复核</h1>'
        second_reviewed = sum(r["review_status"] == "approved" for r in records if r["id"] in second_ids)
        intro += f'<p class="warning">第二批6张中已有{second_reviewed}张获用户单人复核。批准接受的是已展示的标注和忽略范围；X05玻璃歧义、X07/X14未精修树冠及X14阶底排除范围仍保留。本页不代表完整精标训练集或模型准确率。</p>'
        intro += '<p><a href="review.html">全部10张与首批状态</a> · <a href="试标结果.md">检查报告和复现方法</a></p>'
        intro += '<div class="legend">' + legend + '</div><p>'
        intro += ' · '.join(f'<a href="#{ident}">{ident}</a>' for ident in sorted(second_ids)) + '</p>'
        (RESULTS / "review_batch2.html").write_text(intro + '\n'.join(second_sections) + '</html>', encoding="utf-8")
    print(json.dumps({"samples": len(checks), "technical_checks_pass": all(c["allowed_ids_pass"] and c["normalized_coordinates_pass"] and c["size_match"] for c in checks), "risk_regions": len(risk_records), "human_reviewed": reviewed_count}, ensure_ascii=False))


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "render"])
    parser.add_argument("--ids", nargs="+", default=list(IDS))
    args = parser.parse_args()
    action = args.action
    IDS = tuple(args.ids)
    prepare() if action == "prepare" else render()

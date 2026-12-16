"""只修订T01可辨语义覆盖；SAM仅供轮廓，输出仍待真人复核。"""

import copy
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eyeview_structure_batch_v1 import ROOT, polygon, render, save, sha
from semantic13_smoke_v1 import pair

DATA = ROOT / "data/annotation_coverage_revision_v2"
OUT = ROOT / "results/annotation_coverage_revision_v2"
WORK = OUT / "T01_work"
NAME = "T01_review_v2"
COLORS = {0: (235, 190, 55), 5: (45, 160, 210), 10: (165, 65, 220), 255: (145, 145, 145)}


def poly(ident, cls, points, obj=None, note=None):
    r = polygon(ident, cls, points)
    r["object_id"] = obj or ident
    if note:
        r["visual_note"] = note
    return r


def main():
    parent_path = DATA / "T01.json"
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    original = Image.open(ROOT / parent["image"]).convert("RGB")
    assert original.size == (1280, 720)
    previous_output = DATA / f"{NAME}.json"
    if previous_output.exists():
        previous = json.loads(previous_output.read_text(encoding="utf-8"))
        assert not previous.get("training_allowed") and not previous.get("is_human_ground_truth")
        assert previous.get("human_review", {}).get("status") == "pending", "已复核文件禁止草稿生成器覆盖"
    existing = json.loads((ROOT / "results/sam_T01_coverage_v2/annotation.json").read_text(encoding="utf-8"))["regions"]
    rear = json.loads((WORK / "sam_rear/annotation.json").read_text(encoding="utf-8"))["regions"]
    old = json.loads((ROOT / "data/supervision_complement_v1/T01.json").read_text(encoding="utf-8"))
    regions = [poly("room_fixed_surfaces", 5, [[0, 0], [1279, 0], [1279, 719], [0, 719]],
                    note="墙、天花板、风扇、灯管、幕布、窗/窗帘、固定屏幕及立式设备均为可见室内实体5"),
               poly("visible_floor_base", 0, [[0, 314], [274, 313], [408, 305], [478, 304], [537, 319],
                    [596, 333], [686, 343], [760, 351], [843, 358], [934, 381], [1015, 399],
                    [1184, 427], [1279, 443], [1279, 719], [0, 719]], note="只画可见硬地面；后续物体遮挡覆盖此底层，阴影与接缝仍为地面")]

    # 桌体先画。桌面插座、反光、封闭桌柱的白点不是通向地面的孔洞。
    for source, prefix in ((existing, "old_sam_"), (rear, "rear_sam_")):
        for r0 in source:
            if r0["class_id"] != 5 or r0["id"].startswith("far_center_table"):
                continue
            r = copy.deepcopy(r0)
            r["object_id"] = r0["id"].rsplit("_", 1)[0]
            r["id"] = prefix + r["id"]
            r["holes"] = []
            r["manual_adjustment"] = "目视确认填回桌面/桌柱上的纹理、插座与反光孔；可见椅子后绘制，真实桌下地面保留外轮廓凹口"
            regions.append(r)

    regions += [
        poly("left_table_pedestal", 5, [[132, 422], [233, 421], [231, 473], [179, 493], [137, 483]], "left_table",
             "白色实心桌柱/侧板；椅子可见部件后覆盖，不将桌柱视为地面"),
        poly("middle_table_pedestal_solid", 5, [[657, 396], [747, 398], [746, 487], [733, 507], [718, 505], [677, 489], [665, 472]], "center_table"),
        poly("middle_table_visible_foot", 5, [[652, 476], [723, 490], [797, 490], [798, 496], [735, 499], [653, 482]], "center_table"),
        poly("middle_table_right_support", 5, [[866, 391], [944, 383], [940, 447], [915, 465], [867, 450]], "center_table"),
        poly("middle_table_right_slant_support", 5, [[938, 382], [947, 383], [959, 406], [950, 411]], "center_table"),
        poly("rear_table_left_support", 5, [[466, 336], [525, 335], [525, 403], [491, 409], [471, 396]], "rear_table"),
        poly("far_left_table_visible_support", 5, [[110, 311], [137, 311], [137, 343], [126, 346], [111, 340]], "far_left_table"),
        poly("far_center_table_top_left", 5, [[322, 291], [363, 290], [364, 294], [325, 298], [322, 296]], "far_center_table",
             "拒绝吞入椅背的SAM桌面提案，沿实际亮色桌面薄边手工修订"),
        poly("far_center_table_top_mid", 5, [[365, 301], [430, 300], [430, 308], [386, 309], [366, 306]], "far_center_table"),
        poly("far_center_table_top_right", 5, [[454, 306], [524, 305], [528, 311], [456, 314]], "far_center_table"),
        poly("far_middle_table_visible_strip", 5, [[334, 311], [364, 310], [365, 316], [335, 318]], "far_center_table"),
        poly("foreground_table_visible_post", 5, [[290, 716], [416, 691], [447, 685], [447, 719], [290, 719]], "front_table"),
        poly("front_table_socket", 5, [[0, 595], [77, 587], [86, 590], [86, 625], [94, 624], [95, 634], [0, 646]], "front_table_accessories",
             "桌面电源/插座组件是实体，外轮廓提案漏掉的高光与接头补回5"),
        poly("left_table_socket", 5, [[28, 390], [78, 388], [80, 401], [75, 405], [27, 405]], "left_table_accessories"),
        poly("table_bottle_visible", 5, [[735, 348], [739, 344], [745, 347], [744, 355], [747, 368], [745, 384], [737, 385], [735, 379], [737, 360]], "center_table_accessories",
             "透明瓶仍为实体；不把高光与透明内部标成地面"),
    ]

    # 逐对象检查过的座椅提案；同类遮挡可合并可见片段，不补画背后部分。
    for source, prefix in ((rear, "rear_sam_"), (existing, "old_sam_")):
        for r0 in source:
            if r0["class_id"] != 10:
                continue
            r = copy.deepcopy(r0)
            r["object_id"] = r0["id"].rsplit("_", 1)[0]
            r["id"] = prefix + r["id"]
            # 这些极小封闭点位于椅面实体内部；较大的真实扶手/椅下孔洞保留。
            keep = []
            for hole in r.get("holes", []):
                xs, ys = np.asarray(hole).T
                if (xs.max()-xs.min()+1)*(ys.max()-ys.min()+1) > 24:
                    keep.append(hole)
            r["holes"] = keep
            r["review_status"] = "pending"
            regions.append(r)
    for r0 in old["regions"]:
        if r0["class_id"] == 10:
            r = copy.deepcopy(r0)
            r["object_id"] = r0["id"].split("_chair")[0] + "_chair"
            r["id"] = "original_detail_" + r["id"]
            r["review_status"] = "pending"
            regions.append(r)

    # 后排细腿仍能看清的部分按原始像素宽度补上，不用粗线吞并空隙。
    regions += [
        poly("far_left_chair_leg_left", 10, [[301, 331], [304, 332], [295, 365], [292, 364]], "far_center_left"),
        poly("far_left_chair_leg_right", 10, [[320, 335], [323, 336], [316, 368], [313, 368]], "far_center_left"),
        poly("far_mid_chair_visible_leg", 10, [[347, 339], [350, 340], [340, 371], [337, 370]], "far_center_front"),
        poly("rear_center_chair_left_leg", 10, [[543, 362], [546, 363], [540, 423], [537, 423]], "rear_center_full"),
        poly("rear_center_chair_right_leg", 10, [[577, 391], [581, 392], [584, 431], [580, 431]], "rear_center_full"),
        poly("far_left_table_chair_rear_frame", 10, [[204, 342], [208, 344], [214, 368], [211, 371]], "back_left"),
        poly("left_rear_slanted_chair_back", 10, [[271, 320], [275, 321], [270, 328], [265, 336], [259, 346], [259, 349],
              [269, 349], [269, 353], [260, 355], [251, 353], [242, 348], [243, 341], [249, 331], [256, 324], [263, 321]], "left_rear_slanted_chair",
              "斜向椅背可辨，SAM只取到座面而漏掉椅背，本处手工补齐"),
        poly("left_rear_slanted_chair_diagonal", 10, [[245, 345], [249, 348], [226, 376], [222, 380], [218, 380], [219, 375]], "left_rear_slanted_chair"),
        poly("foreground_right_armrest", 10, [[785, 568], [798, 567], [838, 575], [849, 577], [851, 580], [845, 585],
              [838, 587], [832, 587], [833, 597], [840, 614], [838, 624], [832, 622], [825, 607], [818, 590], [810, 583],
              [790, 578], [784, 576]], "near_bottom",
              "前景右椅扶手是完整可辨实体；补回断裂SAM提案，扶手右侧真实空隙保持地面"),
    ]

    # 小瓶在前景，不能被后方椅背的SAM外轮廓覆盖成10。
    regions.append(poly("table_bottle_foreground_correction", 5,
        [[737, 345], [741, 344], [745, 346], [745, 352], [747, 356], [747, 363], [746, 382],
         [742, 386], [735, 385], [734, 382], [735, 366], [736, 358]], "center_table_accessories"))

    # 只有局部低照交叉边界不能分清是椅架、桌架还是地面；不再整条后排留灰。
    uncertain = [
        poly("rear_support_crossing_uncertain_a", 255, [[354, 332], [361, 332], [365, 347], [359, 350], [355, 342]],
             note="远端暗处细桌架/椅架重叠，无法确定唯一归属，非整只椅子漏标"),
        poly("rear_support_crossing_uncertain_b", 255, [[415, 332], [422, 332], [428, 346], [423, 352], [418, 346]],
             note="远端桌下暗处交叉的细支撑与背景分界不清，邻接可辨椅面/桌面另已标")]
    regions += uncertain

    annotation = {**parent, "mask": str((DATA / f"{NAME}.png").relative_to(ROOT)), "regions": regions,
                  "image_wh": list(original.size), "human_review": {"status": "pending", "source": None,
                      "note": "T01从未获用户批准；初稿被指出需要修改。本轮仅提交覆盖修订草稿。"},
                  "is_human_ground_truth": False, "training_allowed": False,
                  "coverage_status": "visible_semantics_revised_pending_human_review",
                  "scope": "T01整图可辨语义覆盖修订；仅可见表面，不补遮挡；仍是助手草稿，非真人真值",
                  "ignore_reason_register": [{"region": r["id"], "kind": "uncertain", "reason": r["visual_note"]} for r in uncertain],
                  "revision_parent": {"annotation": str(parent_path.relative_to(ROOT)), "sha256": sha(parent_path)},
                  "provenance": {"source_image_sha256": sha(ROOT / parent["image"]),
                      "initial_SAM_annotation_sha256": sha(ROOT / "results/sam_T01_coverage_v2/annotation.json"),
                      "rear_SAM_annotation_sha256": sha(WORK / "sam_rear/annotation.json"),
                      "assistant_visual_review": "原尺寸及分区放大目视修订；SAM不决定语义或批准",
                      "semantic_model_forwards": 0, "training_steps": 0}}
    target_json = DATA / f"{NAME}.json"
    save(target_json, annotation)
    mask = render(regions, original.size)
    Image.fromarray(mask).save(DATA / f"{NAME}.png")
    assert mask.dtype == np.uint8 and mask.shape == (720, 1280)
    assert set(np.unique(mask)) <= {0, 5, 10, 255}
    assert np.array_equal(mask, render(json.loads(target_json.read_text(encoding="utf-8"))["regions"], original.size))
    assert np.array_equal(mask, np.asarray(Image.open(DATA / f"{NAME}.png")))
    color = np.full((*mask.shape, 3), 145, np.uint8)
    for cls, rgb in COLORS.items():
        color[mask == cls] = rgb
    overlay = (np.asarray(original)*.55 + color*.45).astype(np.uint8)
    Image.fromarray(overlay).save(OUT / f"{NAME}_overlay.png")
    Image.fromarray(color).save(OUT / f"{NAME}_labels.png")
    # 原图与叠加成对保留，便于检查远端可辨部分和近处细腿。
    crop_boxes = {"rear": (0, 265, 850, 440), "left": (0, 320, 455, 565),
                  "middle": (520, 315, 970, 535), "right": (880, 355, 1280, 620), "front": (530, 530, 935, 720)}
    for key, box in crop_boxes.items():
        raw = original.crop(box).resize(((box[2]-box[0])*2, (box[3]-box[1])*2))
        over = Image.fromarray(overlay).crop(box).resize(raw.size)
        page = Image.new("RGB", (raw.width, raw.height*2), "white")
        page.paste(raw, (0, 0)); page.paste(over, (0, raw.height))
        page.save(OUT / f"{NAME}_detail_{key}.png")
    array, resized, tx = pair({"image": parent["image"], "mask": annotation["mask"]})
    Image.fromarray(resized).save(OUT / f"{NAME}_960_mask.png")
    Image.fromarray((array[0].transpose(1, 2, 0)*255).round().astype(np.uint8)).save(OUT / f"{NAME}_960_image.png")
    small = np.full((*resized.shape, 3), 145, np.uint8)
    for cls, rgb in COLORS.items():
        small[resized == cls] = rgb
    raw960 = (array[0].transpose(1, 2, 0)*255).round().astype(np.uint8)
    Image.fromarray((raw960*.55+small*.45).astype(np.uint8)).save(OUT / f"{NAME}_960_overlay.png")

    grouped = {}
    for region in regions:
        key = region["object_id"]
        row = grouped.setdefault(key, {"object_id": key, "class_id": region["class_id"], "region_ids": [], "points": []})
        row["region_ids"].append(region["id"]); row["points"] += region["points"]
    names = {
        "room_fixed_surfaces": "室内固定表面（天花板/墙/窗帘/屏幕等，分项见下表）", "visible_floor_base": "可见硬地面与真实椅下空隙",
        "front_table": "前景大桌面、桌沿及画内桌柱", "left_table": "左中圆桌桌面/桌柱", "center_table": "中央圆桌桌面/桌柱/可见脚架",
        "right_table": "右边裁切圆桌桌面/侧板/底脚", "rear_table": "后排中央圆桌及桌柱", "far_left_table": "最远左侧桌面及可见支撑",
        "left_middle_table": "左后排桌面及可见支撑", "far_center_table": "远端中部桌面薄边（拒绝吞入椅子的提案）",
        "front_table_accessories": "前景桌面插座/接头", "left_table_accessories": "左桌插座", "center_table_accessories": "中桌透明小瓶等可见附件",
        "far_wall_chair": "后墙前局部椅背", "far_left_edge_chair": "远端左边缘裁切椅背", "far_left_front_chair": "远端左侧正向椅背",
        "far_left_side_chair": "远端左侧侧向椅子画内部分", "far_center_left": "远端中左椅子及可见细腿", "far_center_top": "远端中部上方椅背",
        "far_center_front": "远端中前椅子及画内支架", "far_center_right": "远端中右椅背及可见支架", "far_center_right_top": "远端中右上方椅背",
        "far_screen_left": "后排中央屏幕左侧小椅背", "rear_center_full": "后排中央正向椅背及可见细腿",
        "behind_center_table": "中桌后方左椅背/侧框", "behind_center_small": "中桌后方中央局部椅背", "behind_center_right": "中桌后方右侧局部椅背",
        "near_bottom": "画面底部前景两把重叠椅子的可见椅背/扶手/座面", "near_left_a": "左前第一把椅子画内部分",
        "near_left_b": "左前重叠两把椅子的可见部件", "back_left": "左后排座椅与斜椅座面（部件与补画椅背相接）",
        "back_mid": "后排中部椅子细节（与同区域主体重复校正）", "middle_dark_a": "中部左侧椅子画内部分",
        "middle_dark_b": "中部前侧椅背/座面/椅腿", "right_a": "右侧靠中桌椅子", "right_b": "右侧前方椅子及可见椅腿",
        "right_back": "右侧后方椅背及画内细腿", "central_chair": "原始近中椅子细节校正（与主体为同一物体）",
        "left_mid_chair": "原始左中椅子细节校正（与主体为同一物体）", "left_rear_slanted_chair": "左后斜向椅背及侧框补画",
        "rear_support_crossing_uncertain_a": "远端暗处交叉支撑局部A", "rear_support_crossing_uncertain_b": "远端暗处交叉支撑局部B",
    }
    coverage = []
    for value in grouped.values():
        points = np.asarray(value.pop("points"))
        value["bbox_xyxy"] = [int(points[:, 0].min()), int(points[:, 1].min()), int(points[:, 0].max()), int(points[:, 1].max())]
        value["status"] = "uncertain_local_boundary" if value["class_id"] == 255 else "visible_parts_annotated_pending_human_review"
        value["display_name"] = names[value["object_id"]]
        coverage.append(value)
    fixed = [
        {"name": "天花板、吊灯/风扇及悬挂固定设施", "bbox_xyxy": [0, 0, 850, 170]},
        {"name": "后墙、墙面张贴物与墙面可见部分", "bbox_xyxy": [0, 145, 449, 317]},
        {"name": "窗帘、窗框/玻璃及可见固定窗面", "bbox_xyxy": [447, 0, 1279, 443]},
        {"name": "左侧立式屏幕/固定设备", "bbox_xyxy": [444, 214, 548, 315]},
        {"name": "中部立式屏幕/固定设备", "bbox_xyxy": [604, 230, 693, 331]},
        {"name": "右侧立式屏幕及机体", "bbox_xyxy": [840, 230, 1007, 385]},
        {"name": "右中立式空调/柜体", "bbox_xyxy": [780, 211, 835, 347]},
    ]
    for item in fixed:
        item.update(class_id=5, region_id="room_fixed_surfaces", status="visible_parts_annotated_pending_human_review",
                    note="共享5类底层；仅指未被前景地面/椅子覆盖的实际可见表面，bbox不是填充外接矩形")
    save(OUT / f"{NAME}_coverage.json", {"image_id": "T01", "objects_or_visible_groups": coverage,
         "fixed_surface_details": fixed,
         "instance_note": "同类椅子遮挡处可合并可见片段；不把SAM提示数当成精确物体实例数。清单对应所有已画对象组，人工仍需逐区复核。",
         "remaining_255": annotation["ignore_reason_register"], "unreviewed": True})
    save(OUT / f"{NAME}_checks.json", {"dimensions": [1280, 720], "mode": "L", "IDs": np.unique(mask).tolist(),
         "class_pixels": {str(i): int((mask == i).sum()) for i in (0, 5, 10, 255)}, "repaint_exact": True,
         "PNG_roundtrip_exact": True, "transform_960": tx, "annotation_sha256": sha(target_json),
         "mask_sha256": sha(DATA / f"{NAME}.png"), "training_allowed": False, "human_approved": False,
         "new_annotation_tool_calls": 1, "semantic_quality_forwards": 0, "training_steps": 0})

    rows = ''.join('<tr><td>'+html.escape(r["display_name"])+f'<br><small>{r["object_id"]}</small></td><td>{r["class_id"]}</td><td>'+str(r["bbox_xyxy"])+
                   '</td><td>'+('局部不清，255' if r["class_id"]==255 else '可见部分已补，待复核')+'</td></tr>' for r in coverage)
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>T01覆盖修订 v2：待真人复核</title>
<style>body{font:17px/1.65 system-ui;margin:24px auto;max-width:1400px;background:#eef2f5;color:#15202b}section{padding:20px;background:white;margin:20px 0}img{max-width:100%;height:auto}h1,h2{font-weight:600}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd3db;padding:6px;text-align:left}.scene{position:relative;line-height:0}.scene img{display:block;width:100%}.scene .over{position:absolute;inset:0;opacity:.65}</style>
<h1>T01：整图可辨语义覆盖修订 v2</h1><p>这是待真人复核草稿。T01此前没有获批，用户对初版指出有位置需要修改。本页不自动批准，不训练、不评测质量。</p>
<p>黄0：硬地面候选；蓝5：桌体/桌腿、墙、天花板、窗帘、屏幕及其他明确静态实体；紫10：椅子可见部件；灰255：两小处远端暗部交叉支撑边界未清。不使用9兜底。</p>
<section><h2>全图原图与覆盖切换</h2><p>拖动透明度查看是否漏掉可辨椅子、桌体或把实际空隙填成物体：<input type="range" min="0" max="1" step=".05" value=".65" oninput="document.querySelector('.over').style.opacity=this.value"></p>
<div class="scene"><img src="../allowed_material_visual_audit_v1/classroom_10_5.png"><img class="over" src="T01_review_v2_labels.png"></div></section>
<section><h2>960完整画面下复核</h2><img src="T01_review_v2_960_overlay.png"></section>
'''
    for key in crop_boxes:
        page += f'<section><h2>局部 {key}：上方原图，下方叠加</h2><img src="{NAME}_detail_{key}.png"></section>'
    page += '<section><h2>对象覆盖清单（组名与坐标对应可编辑JSON）</h2><p>所有对象均待复核；同类遮挡组合不等于精确实例数量。远端椅子已逐组补画，不再留一整条灰带。</p><table><tr><th>对象/可见组</th><th>类ID</th><th>原图bbox</th><th>状态</th></tr>'+rows+'</table></section>'
    page += '<section><h2>室内固定表面分项</h2><ul>'+''.join('<li>'+html.escape(r['name'])+'：5，可见部分已覆盖，待复核；坐标'+str(r['bbox_xyxy'])+'</li>' for r in fixed)+'</ul><p>这些同类相邻表面共享5类区域，不需要为了名称把同一像素重复标注。框内若被椅子或地面覆盖，以实际最终类别为准。</p></section>'
    page += '<section><h2>仍为255的原因</h2><ul>'+''.join('<li>'+html.escape(r['reason'])+'</li>' for r in annotation['ignore_reason_register'])+'</ul><p>请具体指出仍漏标/误标的对象或边界；本页没有“已通过”的默认选择。JSON和mask仅当前草稿，训练仍暂停。</p></section></html>'
    (OUT / "review_T01_v2.html").write_text(page, encoding="utf-8")
    print({"T01_draft_regions": len(regions), "remaining_ignore_pixels": int((mask==255).sum()), "human_approved": False})


if __name__ == "__main__":
    main()

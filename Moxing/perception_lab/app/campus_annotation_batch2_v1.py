"""校园新6张草稿薄封装：复用既有栅格/预览，检查最终owner，不运行模型。"""
import argparse
import hashlib
import html
import json
import shutil
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import annotation_pilot_v1 as common
from campus_annotation_pilot_v1 import check_nested_coordinates, polygon_valid, padded_pair
from campus_annotation_review_v1 import EVENT, review_is_current
from semantic10_metrics_v1 import rasterize_owner

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/campus_annotation_batch2_v1"
OUT = ROOT / "results/campus_annotation_batch2_v1"
IDS = ("C05", "C06", "C07", "C08", "C09", "C10")
SELECTION = dict(zip(IDS, ("C01O_V002_f001050", "C01O_V003_f000978", "C01O_V005_f000437",
                          "C01O_V007_cvf000509", "C01O_V008_cvf001344", "C01O_V010_cvf000006")))
CANDIDATES = ROOT / "data/xiamen_capture_v1/annotation_candidates/phone_originals_v1_manifest.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def validate():
    manifest = read(DATA / "manifest.json")
    assert [x["id"] for x in manifest["items"]] == list(IDS)
    frozen = read(CANDIDATES)["items"]
    assert len(frozen) == 46
    annotations = {}
    for item in manifest["items"]:
        sid = item["id"]
        assert item["candidate_id"] == SELECTION[sid]
        original = next(x for x in frozen if x["id"] == item["candidate_id"])
        assert original == item["source_candidate_record"] and sha(CANDIDATES) == item["source_manifest_sha256"]
        assert sha(ROOT / item["source"]) == item["source_sha256"] == original["sha256"]
        assert sha(ROOT / item["working_image"]) == item["working_sha256"] == original["sha256"]
        assert item["decoded_timestamp_s"] == original["decoded_timestamp_s"]
        assert item["source_family_id"] == original["source_family_id"] and item["leakage_group"] == "campus_C_same_day_01"
        ann = read(DATA / "annotations" / (sid + ".json"))
        assert ann["sample_id"] == sid and ann["schema_version"] == "pilot-v0.2"
        if ann["human_review"]["status"] == "approved" or ann["is_human_ground_truth"] is True:
            if not review_is_current(ann):raise ValueError("已声明批准但事件/内容/mask绑定无效:"+sid)
        elif ann["human_review"]["status"] != "pending" or ann["is_human_ground_truth"] is not False:
            raise ValueError("本批复核状态不明确:"+sid)
        assert ann["training_allowed"] is False
        check_nested_coordinates(ann)
        ids = [r["id"] for r in ann["regions"]]
        assert len(ids) == len(set(ids))
        for region in ann["regions"]:
            assert type(region["class_id"]) is int and region["class_id"] in list(range(10)) + [255]
            polygon_valid(region["points"], sid + "/" + region["id"])
            for hole in region.get("holes", []):
                polygon_valid(hole, sid + "/hole")
            if region["class_id"] == 255:
                assert region.get("ignore_reason") and region.get("note")
        risk_ids = [r["id"] for r in ann["risk_regions"]]
        assert len(risk_ids) == len(set(risk_ids))
        for risk in ann["risk_regions"]:
            polygon_valid(risk["points"], sid + "/" + risk["id"])
            assert risk["region_ids"] and set(risk["region_ids"]).issubset(ids)
            assert risk["expected_class_ids"] and set(risk["expected_class_ids"]).issubset(range(10))
        annotations[sid] = ann
    return manifest, annotations


def protected_first_four():
    event = read(EVENT)
    paths = [EVENT, ROOT / "results/semantic10_smoke_v1/run.json", ROOT / "results/semantic10_smoke_v1/admission_at_start.json"]
    for item in event["samples"]:
        sid = item["id"]
        paths += [ROOT / "data/campus_annotation_pilot_v1/annotations" / (sid + ".json"),
                  ROOT / "data/campus_annotation_pilot_v1/masks" / (sid + ".png")]
        assert review_is_current(read(paths[-2]))
        assert sha(paths[-1]) == item["mask_sha256_at_approval"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def update_progress(manifest):
    target = ROOT / "data/xiamen_capture_v1/annotation_progress.json"
    progress = read(target)
    assert progress["candidate_frames"] == 46 and progress["human_reviewed_campus_frames"] == 4
    if not (OUT / "annotation_progress_before_batch2.json").exists():
        shutil.copyfile(target, OUT / "annotation_progress_before_batch2.json")
    progress.update(
                    training_started=False, training_scope="校园未训练；既有公开8步debug历史不变",
                    second_batch_manifest=str((DATA / "manifest.json").relative_to(ROOT)),
                    second_batch_review_page=str((OUT / "review.html").relative_to(ROOT)))
    original = {x["sample_id"]:x for x in progress["items"]}
    for item in manifest["items"]:
        sid = item["id"]
        original[sid] = {"sample_id":sid,"candidate_id":item["candidate_id"],
            "annotation_path":str((DATA / "annotations" / (sid + ".json")).relative_to(ROOT)),
            "annotation_sha256":sha(DATA / "annotations" / (sid + ".json")), "status":"assistant_draft",
            "human_review":"pending","is_human_ground_truth":False,"training_allowed":False,
            "leakage_group":"campus_C_same_day_01","split":"pilot_development_only"}
    progress["items"] = [original[k] for k in sorted(original)]
    approved=sum(x["human_review"]=="approved" for x in progress["items"])
    pending=sum(x["human_review"]=="pending" for x in progress["items"])
    total=len(progress["items"])
    progress.update(assistant_drafts=pending,pending_assistant_drafts=pending,total_annotations_created=total,
        assistant_authored_annotations=total,human_reviewed_campus_frames=approved,remaining_without_draft=46-total,
        status_counts={"human_reviewed":approved,"assistant_draft_pending":pending,"without_draft":46-total},
        assistant_drafts_note="assistant_drafts只统计当前pending；total_annotations_created包含已批准与待批")
    write(target, progress)


def render():
    # 人审后只构建当前核验/状态图，不覆盖原批次技术快照或已批准mask。
    existing_manifest,existing_annotations=validate()
    if any(review_is_current(a) for a in existing_annotations.values()):
        from build_campus_review_v1 import main as current_review
        current_review()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    protected = protected_first_four()
    manifest, annotations = validate()
    before = {sid:sha(DATA / "annotations" / (sid + ".json")) for sid in IDS}
    old = common.DATA, common.RESULTS
    try:
        common.DATA, common.RESULTS = DATA, OUT
        common.render()
    finally:
        common.DATA, common.RESULTS = old
    rows, visibility = [], []
    for item in manifest["items"]:
        sid = item["id"]
        ann = annotations[sid]
        with Image.open(ROOT / item["working_image"]) as image:
            work = image.convert("RGB")
            assert work.size == (1080,1920)
        with Image.open(DATA / "masks" / (sid + ".png")) as image:
            mask = np.asarray(image).copy()
            assert image.mode == "L" and image.size == work.size and mask.dtype == np.uint8
        truth, owners, region_ids = rasterize_owner(ann, work.size)
        assert np.array_equal(truth, mask)
        ignored = []
        for index, region in enumerate(ann["regions"]):
            if region["class_id"] == 255:
                ignored.append({"region_id":region["id"],"final_ignore_pixels":int(((owners == index) & (mask == 255)).sum()),
                                "reason":region["ignore_reason"],"note":region["note"]})
        input_checks = {}
        for name, valid, canvas in (("long960",(540,960),(544,960)),("fixed640x480",(270,480),(640,480))):
            rgb, label, pad = padded_pair(work, mask, valid, canvas)
            directory = OUT / "input_visibility" / name
            directory.mkdir(parents=True, exist_ok=True)
            rgb.save(directory / (sid + "_rgb.png"))
            label.save(directory / (sid + "_mask.png"))
            panel = Image.new("RGB",(1280,694),"white")
            for k, image in enumerate((rgb, common.overlay(rgb, np.asarray(label)))):
                panel.paste(common.annotate_panel(image, "RGB预览（非模型输入实测）" if k == 0 else "待人审标签可见性", (640,640)), (k*640,0))
            panel.save(directory / (sid + "_preview.png"))
            values = np.asarray(label)
            core = values[pad[1]:pad[1]+valid[1],pad[0]:pad[0]+valid[0]]
            padding = np.ones(values.shape,bool)
            padding[pad[1]:pad[1]+valid[1],pad[0]:pad[0]+valid[0]] = False
            assert np.array_equal(core,np.asarray(Image.fromarray(mask).resize(valid,Image.Resampling.NEAREST)))
            assert np.all(values[padding] == 255)
            input_checks[name] = {"valid_wh":valid,"canvas_wh":canvas,"pad_left_top":pad,
                "rgb_resampling":"Pillow bilinear; visibility only", "mask_resampling":"nearest", "mask_padding":255,
                "source_to_input":[[valid[0]/1080,0,pad[0]],[0,valid[1]/1920,pad[1]],[0,0,1]],"nearest_core_exact":True,"padding_255_pass":True}
            for risk in ann["risk_regions"]:
                select = np.isin(owners, [region_ids.index(k) for k in risk["region_ids"]])
                roi = common.region_mask(risk, work.size)
                target = roi & select & np.isin(mask,risk["expected_class_ids"]) & (mask != 255)
                count = int(target.sum())
                resized = np.asarray(Image.fromarray(target.astype(np.uint8)).resize(valid,Image.Resampling.NEAREST))
                if count == 0:
                    raise ValueError(sid + "/" + risk["id"] + "最终owner目标为空")
                visibility.append({"sample_id":sid,"id":risk["id"],"input":name,"working_target_pixels":count,
                    "input_target_pixels":int(resized.sum()),"roi_ignore_pixels":int((roi & (mask == 255)).sum()),
                    "target_definition":"final owner in region_ids AND ROI AND GT expected class AND valid",
                    "human_review_status":"pending","instance_count":None,"miss_rate":None,
                    "note":"草稿几何非真值；像素非空不等于RGB可辨认或模型检出"})
        exported = read(DATA / "labelme_exports" / (sid + ".json"))
        native = Image.new("L",work.size,255)
        draw = ImageDraw.Draw(native)
        for shape in exported["shapes"]:
            assert shape["flags"]["assistant_draft"] is True
            draw.polygon([tuple(p) for p in shape["points"]],fill=int(shape["label"]))
        assert not any(r.get("holes") for r in ann["regions"]) and np.array_equal(np.asarray(native),mask)
        assert sha(DATA / "annotations" / (sid + ".json")) == before[sid]
        rows.append({"id":sid,"candidate_id":item["candidate_id"],"source_sha256":item["source_sha256"],
            "working_sha256":sha(ROOT / item["working_image"]),"annotation_sha256":before[sid],"mask_sha256":sha(DATA / "masks" / (sid + ".png")),
            "mask_wh":[1080,1920],"mask_mode":"L","mask_dtype":"uint8","regions":len(ann["regions"]),"risk_rois":len(ann["risk_regions"]),
            "valid_pixels":int((mask != 255).sum()),"ignore_pixels":int((mask == 255).sum()),"total_pixels":int(mask.size),
            "ignore_fraction":float((mask == 255).mean()),"ignore_reasons":ignored,"nested_points_checked":check_nested_coordinates(ann),
            "canonical_raster_exact":True,"labelme_raster_exact":True,"input_checks":input_checks,
            "human_review_status":"pending","is_human_ground_truth":False,"training_allowed":False})
    assert all(sha(ROOT / path) == value for path,value in protected.items())
    write(OUT / "risk_visibility_owner_checked.json",visibility)
    write_review(manifest,annotations,rows)
    update_progress(manifest)
    checks = {"technical_checks_pass":True,"samples":rows,"risk_visibility":visibility,
        "first_four_and_smoke_protected_files":protected,"first_four_approval_and_masks_unchanged":True,
        "human_review_pass":False,"human_reviewed":0,"pending":6,"training_allowed":False,"training_started":False,
        "model_forward_calls":0,"source_video_redecoded":False,"independent_scene_count_added":0,
        "leakage_group":"campus_C_same_day_01","all_canonical_annotations_unchanged_during_render":True,
        "total_campus_state":read(ROOT/"data/xiamen_capture_v1/annotation_progress.json")["status_counts"]}
    write(OUT / "technical_checks.json", checks)
    report(rows,visibility)
    sources=[]
    for path in (Path(__file__).resolve(),ROOT/"app/seed_campus_annotation_batch2_v1.py",ROOT/"app/annotation_pilot_v1.py"):
        target=OUT/"sources"/(path.stem+"_"+sha(path)[:16]+".py")
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,target)
        sources.append({"path":str(path.relative_to(ROOT)),"sha256":sha(path),"snapshot":str(target.relative_to(ROOT))})
    write(OUT/"source_manifest.json",{"sources":sources,"candidate_manifest_sha256":sha(CANDIDATES),
        "source_viewing":"本聊天逐图view_image查看6张未增强原PNG，再查看540x960网格；未读模型预测或跨帧补标"})
    checks["visual_qa"] = {"assistant_only":True,"source_originals_viewed":list(IDS),
        "grids_viewed":list(IDS),"overlays_or_chair_details_viewed":list(IDS),
        "is_human_approval":False,"note":"仅助手检查叠加可读性和已绘轮廓；最终标签仍需用户复核"}
    write(OUT / "technical_checks.json", checks)
    parser = ReferenceParser()
    parser.feed((OUT / "review.html").read_text(encoding="utf-8"))
    assert all((OUT / path).resolve().exists() for path in parser.refs)
    write(OUT / "page_reference_checks.json", {"all_exist":True,"count":len(parser.refs),"paths":parser.refs})
    write(OUT / "artifact_manifest.json",[{"path":str(path.relative_to(ROOT)),"sha256":sha(path),"bytes":path.stat().st_size}
        for path in list(OUT.rglob("*"))+list(DATA.rglob("*")) if path.is_file() and path.name!="artifact_manifest.json"])
    print(json.dumps({"technical_checks_pass":True,"drafts":len(IDS),"human_reviewed_new_batch":0,"first_four_approved":4,
                      "remaining_without_draft":read(ROOT/"data/xiamen_capture_v1/annotation_progress.json")["remaining_without_draft"],"training_allowed":False},ensure_ascii=False))


def write_review(manifest,annotations,rows):
    progress=read(ROOT/"data/xiamen_capture_v1/annotation_progress.json")
    policy_path = ROOT / "configs/training_pilot_v1/lighting_policy_v1.json"
    policy = None
    if policy_path.exists():
        from lighting_policy_v1 import load_policy
        policy = load_policy(ROOT)
    parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>校园第二批6张待复核</title><style>body{font:16px system-ui;max-width:1280px;margin:24px auto;padding:0 16px}img{max-width:100%}p,li{line-height:1.7}.warning{background:#fff3cd;padding:16px}section{margin:36px 0}</style>',
        f'<h1>校园第二批6张助手草稿 · 待人工复核</h1><p class="warning">新6张0/6人审、全部pending。首4张已批准，但不延伸至本批。当前校园46候选：{progress["human_reviewed_campus_frames"]}已人审、{progress["pending_assistant_drafts"]}待审草稿、{progress["remaining_without_draft"]}未起草。无正式训练准入、模型预测或通行结论。</p>',
        '<p>原/工作图1080×1920字节相同，不裁视场。V005为真实转头模糊；V007/V008暗处没有按V010亮图补画，未证明同机位/方向/逐像素对齐。255是标签ignore，不是模型未知类别。</p>',
        '<p class="warning"><strong>灰色255仅表示标签忽略，不表示“不能走”或“有障碍”。</strong>它可能包括未精描或不确定的像素；现场地面性质的补充确认与本帧RGB可可靠勾画的边界分别记录，ignore比例不是不可见比例或自动剔除阈值。</p>',
        '<p><a href="../campus_annotation_pilot_v1/review.html">首4当前批准状态</a> · <a href="技术检查报告.md">本批技术报告</a></p>']
    if policy is not None:
        parts += ['<p class="warning"><strong>光照分层用途策略已获用户确认（user_confirmed），范围仅首轮主训。</strong>清晰及仍能可靠辨认的真实弱光作为候选，仍需人审、许可、划分和配置准入；当前新6张仍为pending。' +
                  '仅C08/C09这两帧暂不进入首轮主训，保留定性困难观察和未来开发失败回归候选；不排除整个V007/V008视频或其他未看候选。' +
                  '<a href="lighting_policy_user_confirmation_20261102.json">本次策略确认记录</a> · <a href="../../configs/training_pilot_v1/lighting_policy_v1.json">当前用途配置</a></p>']
    for item,row in zip(manifest["items"],rows):
        sid=item["id"]
        parts += [f'<section id="{sid}"><h2>{sid} · {html.escape(item["purpose"])}</h2><p>{item["candidate_id"]}；{item["decoded_timestamp_s"]:.6f}s；pending，ignore={row["ignore_fraction"]*100:.2f}%。</p>',
            f'<details><summary>未叠加源预览</summary><img src="drafting/{sid}_source.png"></details><img src="overlays/{sid}.jpg">',
            f'<p><a href="../../data/campus_annotation_batch2_v1/annotations/{sid}.json">可编辑canonical</a> · <a href="../../data/campus_annotation_batch2_v1/masks/{sid}.png">单通道mask</a> · <a href="../../data/campus_annotation_batch2_v1/labelme_exports/{sid}.json">Labelme导出</a></p>',
            '<h3>集中复核点</h3><ul>'+''.join('<li>'+html.escape(v)+'</li>' for v in annotations[sid]["review_questions"])+'</ul>',
            f'<details><summary>960长边预览：非模型实测</summary><img src="input_visibility/long960/{sid}_preview.png"></details>',
            f'<details><summary>固定640×480全画幅预览：非模型实测</summary><img src="input_visibility/fixed640x480/{sid}_preview.png"></details>']
        feedback_path = DATA / "onsite_facts" / (sid + "_user_feedback_20261102.json")
        if feedback_path.exists():
            feedback = read(feedback_path)
            bindings = feedback["bindings"]
            if (sha(ROOT / bindings["canonical_annotation"]["path"]) != bindings["canonical_annotation"]["sha256"]
                    or sha(ROOT / bindings["mask"]["path"]) != bindings["mask"]["sha256"]):
                raise ValueError(sid + "现场反馈绑定的是旧标注版本，需明确版本后再显示")
            parts += ['<p class="warning"><strong>C09现场反馈已收到，仍为pending。</strong><br>用户原话：“' +
                      html.escape(feedback["statement_verbatim"]) + '”。<br>用户确认那边区域实际可走，但未指定逐像素范围；不把全图或全部灰区改成地面，也不由此得出实时可通行算法结论。' +
                      '<a href="../../data/campus_annotation_batch2_v1/onsite_facts/C09_user_feedback_20261102.json">现场反馈及当前图像/标注绑定</a></p>']
            if policy is not None:
                parts += ['<p>当前光照用途策略已确认，不代表新6张标注通过或立即训练。C04单独按可见性判断；没有按ignore比例自动剔除，也未更改冻结8＋2名单、移动素材或取消产品夜间功能。</p>',
                          '<p>当前C08/C09没有有效人工GT，只作定性观察；以后标签批准后可做明确标记的开发失败回归，不必为每项开发数字另采独立场次。只有新的独立泛化/最终验收才要求与训练隔离的来源组，同日C栋开发组不冒充独立test。255不会教模型自动拒绝或识别未知；自动低照失效判断未实现/未验收，没有固定灰度、lux或ignore比例阈值。</p>',
                          '<details><summary>原讨论历史（当时assistant_proposal / not_decided，现已有单独确认）</summary><p><a href="../../data/campus_annotation_batch2_v1/onsite_facts/C09_user_feedback_20261102.json">保留当时原话、未决定状态和原标注绑定</a>；当前策略以本次确认事件及lighting_policy_v1.json为准。</p></details>']
            else:
                parts += ['<details><summary>光照训练策略建议：尚未决定</summary><p>原建议仍为讨论，不自动更改标注或训练名单。当前没有人工GT时只作定性观察；低照失效判断未实现，不设固定亮度/ignore阈值。</p></details>']
        for risk in annotations[sid]["risk_regions"]:
            parts.append(f'<details><summary>{html.escape(risk["id"])}重点局部</summary><img src="details/{sid}_{risk["id"]}.jpg"></details>')
        parts.append('</section>')
    parts.append('</html>')
    (OUT/"review.html").write_text("\n".join(parts),encoding="utf-8")


class ReferenceParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs=[]

    def handle_starttag(self,tag,attrs):
        self.refs += [value for key,value in attrs if key in {"src","href"} and value
                      and not value.startswith(("#","http:","https:"))]


def report(rows,visibility):
    table="\n".join(f'| {x["id"]} | {x["regions"]} | {x["risk_rois"]} | {x["valid_pixels"]} | {x["ignore_fraction"]*100:.3f}% |' for x in rows)
    empty=[{"id":x["sample_id"],"risk":x["id"],"input":x["input"]} for x in visibility if x["input_target_pixels"]==0]
    text=f"""# 校园第二批6张助手草稿技术检查

范围：C05–C10，来自冻结46候选中明确选定6帧；未重抽视频、未运行模型，未按其他帧迁移或补画。6张全部pending、0/6人审，不继承首4批准。原/工作PNG均1080×1920字节相同，无裁切。校园当前总数46＝4人审＋6待审草稿＋36未起草，总已产出10；同属campus_C_same_day_01开发组，没有新增独立场次。

| 样本 | 区域 | 风险ROI | 有效草稿像素 | ignore比例 |
| --- | --- | --- | --- | --- |
{table}

每张总像素2073600，valid=mask!=255。这里是助手草稿覆盖率，不是真值或模型精度。未标注与暗/模糊不可确认按最终owner分别记录ignore原因，未为凑覆盖率填黑暗区域。

坐标/嵌套points/probes、类ID、尺寸、源图/工作图/annotation/mask摘要、canonical重栅格、Labelme原生polygon顺序重栅格一致。当前无holes字段；椅下孔洞由底层地面及分离部件轮廓保留，不用椅子包围框填实体。首4批准事件/canonical/mask及公开8步run/admission字节保持，证据见technical_checks.json。

风险目标使用final owner∈region_ids ∩ ROI ∩ mask expected class ∩ valid；不将后写同类遮挡物算回原对象。全部工作图正例目标非空；两档nearest后空目标记录={empty}。像素保留不证明RGB可辨认或模型检出，instance_count/miss_rate均null，没有模型评分。

两档：960长边有效540×960、画布544×960、左右2；固定640×480竖幅有效270×480、左右185。RGB为Pillow bilinear可见性预览，mask nearest+255 padding，core/补边回读一致；不是实际模型输入或推理逐字节验证。变换逐图存technical_checks.json。

集中复核点：C05/C06椅背/座/扶手与细腿交叠，椅下地面、阴影和栏杆孔洞；C07真实运动模糊及远端ignore，砖缝不作4；C08/C09仅本帧可见地面/亮框，末端暗轮廓不猜人或物；C10高光/砖缝及右侧细栏杆。V007/V008和V010未证同机位、方向或逐像素对齐，不称对齐亮暗对。未测距离、净宽、摩擦或可通过性。

交付：review.html集中复核页；data/campus_annotation_batch2_v1/annotations为editable canonical，masks为L/uint8，labelme_exports为导出；overlays/details/input_visibility为叠加/重点crop/两档预览；逐图hash/coverage/ignore原因和最终owner目标在technical_checks.json/risk_visibility_owner_checked.json。

复现：`.venv/Scripts/python.exe app/campus_annotation_batch2_v1.py render`。seed脚本只做初次手工坐标录入，已存在canonical时拒绝覆盖。没有自动批准、自动训练或模型前向；待用户集中复核。
"""
    (OUT/"技术检查报告.md").write_text(text,encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["render"])
    args=parser.parse_args()
    render()

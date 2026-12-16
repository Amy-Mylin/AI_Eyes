"""校园首4草稿准备/渲染；不标注、不读预测、不自动授予真值或训练准入。"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from PIL import Image, ImageDraw
import annotation_pilot_v1 as common
from campus_annotation_review_v1 import EVENT, CURRENT, SIDECAR, review_is_current, review_details

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/campus_annotation_pilot_v1"
RESULTS = ROOT/"results/campus_annotation_pilot_v1"
QUEUE = ROOT/"data/xiamen_capture_v1/annotation_candidates/campus_first_four_queue.json"
CANDIDATES = ROOT/"data/xiamen_capture_v1/annotation_candidates/phone_originals_v1_manifest.json"
IDS = ("C01", "C02", "C03", "C04")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare():
    if EVENT.exists():
        raise ValueError("已有校园人工批准，prepare不能重置元数据；请使用render读取当前状态")
    queue = read(QUEUE)
    candidates = read(CANDIDATES)["items"]
    assert len(queue["items"]) == 4 and len(candidates) == 46
    by_id = {item["id"]:item for item in candidates}
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DATA/"annotations").mkdir(exist_ok=True)
    records = []
    for identifier, entry in zip(IDS, queue["items"]):
        candidate = by_id[entry["candidate_id"]]
        assert entry["path"] == candidate["path"] and entry["source_id"] == candidate["source_id"]
        assert candidate["leakage_group"] == "campus_C_same_day_01"
        source = ROOT/candidate["path"]
        source_hash = digest(source)
        assert source_hash == candidate["sha256"]
        target = DATA/"working_images"/(identifier+".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert digest(target) == source_hash, "拒绝覆盖不同工作图"
        else:
            shutil.copyfile(source, target)
        with Image.open(target) as image:
            image.load()
            assert image.size == (1080,1920)
            preview = image.convert("RGB").resize((540,960), Image.Resampling.BILINEAR)
            preview.save(RESULTS/(identifier+"_source_preview.png"))
            mode = image.mode
        record = {
            "id":identifier, "candidate_id":candidate["id"], "purpose":entry["purpose"],
            "source":candidate["path"], "source_sha256":source_hash,
            "source_video":candidate["source_path"], "source_video_sha256":candidate["source_sha256"],
            "video_hash_scope":"沿用46候选清单中的原片摘要，本次不重复读取视频或抽帧",
            "source_id":candidate["source_id"], "requested_time_s":candidate["requested_time_s"],
            "decoded_timestamp_s":candidate["decoded_timestamp_s"],
            "source_candidate_record":candidate, "source_manifest":str(CANDIDATES.relative_to(ROOT)),
            "source_manifest_sha256":digest(CANDIDATES),
            "raw_wh":[1080,1920], "oriented_wh":[1080,1920], "working_wh":[1080,1920],
            "working_image":str(target.relative_to(ROOT)), "working_sha256":digest(target),
            "working_mode":mode, "oriented_to_working":[[1,0,0],[0,1,0],[0,0,1]],
            "coordinates":"polygon points normalized to0..1000; pixel centers scale by W-1,H-1",
            "leakage_group":"campus_C_same_day_01", "split":"pilot_development_only",
            "annotation_status":"pending_draft", "human_review_status":"pending",
            "is_human_ground_truth":False, "training_allowed":False,
            "place":"校园教学楼C栋（用户确认场地组）", "author":"用户提供自采素材",
            "license":"当前授权为本地开发候选试标，不声明对外发布许可"
        }
        records.append(record)
    old_schema = ROOT/"data/xiamen_annotation_pilot_v1/label_schema_draft.json"
    source_schema = read(old_schema)
    schema = {key:source_schema[key] for key in ["version","classes","ignore_id","allowed_values","static_entity_language_limit"]}
    schema.update(status="campus_draft_pending", human_ground_truth=False, training_allowed=False,
                  source_schema=str(old_schema.relative_to(ROOT)), source_schema_sha256=digest(old_schema),
                  lineage_note="仅复用10类字典，旧公开样本的复核批准不继承到本批",
                  ignore_note="255是标注ignore/排除评分，不是模型未知类；低光不可见区域保留ignore")
    schema_path = DATA/"label_schema_draft.json"
    if schema_path.exists():
        assert read(schema_path)["classes"] == schema["classes"]
    else:
        write(schema_path,schema)
    write(DATA/"manifest.json", {"items":records,"schema":schema["version"],"queue":str(QUEUE.relative_to(ROOT)),
                                 "queue_sha256":digest(QUEUE),"human_ground_truth":False,
                                 "training_allowed":False,"split":"pilot_development_only",
                                 "leakage_group":"campus_C_same_day_01"})
    write(RESULTS/"preparation_checks.json", {"samples":4,"candidate_manifest_items":46,
        "source_png_hashes_pass":True,"working_byte_identical":True,"all_working_wh":[1080,1920],
        "preview_wh":[540,960],"annotations_written_by_prepare":0,"status":"pending_controller_drafts",
        "annotation_files_present":[p.name for p in (DATA/"annotations").glob("*.json")],
        "human_ground_truth":False,"training_allowed":False})
    print("C01–C04 prepared; original-sized byte-identical working PNGs; no annotations created")


def polygon_valid(points, name):
    if not isinstance(points,list) or len(points)<3:
        raise ValueError(name+"需要至少3个归一化点")
    if any(not isinstance(p,(list,tuple)) or len(p)!=2 or
           any(type(c) not in (int,float) or not math.isfinite(c) or not 0<=c<=1000 for c in p) for p in points):
        raise ValueError(name+"存在越界/非有限坐标")
    area = sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(points,points[1:]+points[:1]))
    if not area:
        raise ValueError(name+"多边形面积为零")


def check_nested_coordinates(node, path="annotation"):
    """检查所有嵌套点、孔洞、宽度探针及边缘线，不只检查外轮廓。"""
    count=0
    if isinstance(node,dict):
        for key,value in node.items():
            name=path+"/"+key
            if key=="points":
                assert isinstance(value,list) and len(value)>=2,name
                for point in value:
                    assert isinstance(point,list) and len(point)==2,name
                    assert all(type(c) in (int,float) and math.isfinite(c) and 0<=c<=1000 for c in point),name
                    count+=1
            elif key in {"holes","width_probes","edge_lines"}:
                assert isinstance(value,list),name
                for index,chain in enumerate(value):
                    if isinstance(chain,dict):
                        count+=check_nested_coordinates(chain,name+"/"+str(index))
                        continue
                    assert isinstance(chain,list) and len(chain)>=(3 if key=="holes" else 2),name
                    if key=="width_probes":
                        assert len(chain)==2,name
                    for point in chain:
                        assert isinstance(point,list) and len(point)==2,name
                        assert all(type(c) in (int,float) and math.isfinite(c) and 0<=c<=1000 for c in point),name
                        count+=1
            else:
                count+=check_nested_coordinates(value,name)
    elif isinstance(node,list):
        for index,value in enumerate(node):
            count+=check_nested_coordinates(value,path+"/"+str(index))
    return count


def validate_drafts(manifest):
    """兼容pending草稿；已声明批准的样本必须通过内容和mask绑定验证。"""
    annotations = {}
    allowed = set(range(10))|{255}
    for entry in manifest["items"]:
        identifier = entry["id"]
        path = DATA/"annotations"/(identifier+".json")
        if not path.exists():
            raise ValueError("四份草稿须齐备后再render，缺少"+str(path))
        ann = read(path)
        check_nested_coordinates(ann)
        assert ann["sample_id"] == identifier and ann["schema_version"] == manifest["schema"]
        assert "1000" in json.dumps(ann["coordinate_system"])
        claimed_approved = ann.get("is_human_ground_truth") is True or ann.get("human_review", {}).get("status") == "approved"
        if claimed_approved and not review_is_current(ann):
            raise ValueError(identifier + "原批准已过期：" + review_details(ann)["reason"])
        if not claimed_approved and ann.get("human_review", {}).get("status") != "pending":
            raise ValueError(identifier + "复核状态不明确")
        ids = [r["id"] for r in ann["regions"]]
        assert ids and len(ids)==len(set(ids))
        for region in ann["regions"]:
            assert type(region["class_id"]) is int and region["class_id"] in allowed
            polygon_valid(region["points"],identifier+"/"+region["id"])
            for hole in region.get("holes",[]):
                polygon_valid(hole,identifier+"/hole")
            if region["class_id"] == 255 and not str(region.get("ignore_reason") or region.get("note") or "").strip():
                raise ValueError("显式ignore区域必须说明原因")
        risk_ids = [risk["id"] for risk in ann.get("risk_regions",[])]
        assert len(risk_ids)==len(set(risk_ids))
        for risk in ann.get("risk_regions",[]):
            polygon_valid(risk["points"],identifier+"/"+risk["id"])
            assert risk.get("region_ids") and set(risk["region_ids"]).issubset(set(ids))
            assert risk.get("expected_class_ids") and all(type(c) is int and c in range(10) for c in risk["expected_class_ids"])
            assert risk.get("risk_type")
            for probe in risk.get("width_probes",[]):
                assert len(probe)==2 and all(len(p)==2 and all(isinstance(c,(int,float)) and math.isfinite(c) and 0<=c<=1000 for c in p) for p in probe)
        if identifier=="C04" and not any(r["class_id"]==255 for r in ann["regions"]):
            raise ValueError("C04低光需明确不可见ignore区域及原因，不自动补画")
        assert digest(ROOT/entry["source"])==entry["source_sha256"]
        assert digest(ROOT/entry["working_image"])==entry["working_sha256"]
        annotations[identifier]=ann
    return annotations


def padded_pair(work, mask, valid_wh, canvas_wh):
    left,top = (canvas_wh[0]-valid_wh[0])//2,(canvas_wh[1]-valid_wh[1])//2
    rgb = Image.new("RGB",canvas_wh,(114,114,114))
    label = Image.new("L",canvas_wh,255)
    rgb.paste(work.resize(valid_wh,Image.Resampling.BILINEAR),(left,top))
    label.paste(Image.fromarray(mask).resize(valid_wh,Image.Resampling.NEAREST),(left,top))
    return rgb,label,[left,top]


def render():
    manifest = read(DATA/"manifest.json")
    annotation_hashes={identifier:digest(DATA/"annotations"/(identifier+".json")) for identifier in IDS}
    mask_hashes={identifier:digest(DATA/"masks"/(identifier+".png")) for identifier in IDS if (DATA/"masks"/(identifier+".png")).exists()}
    annotations = validate_drafts(manifest)
    output = CURRENT if EVENT.exists() else RESULTS
    output.mkdir(parents=True, exist_ok=True)
    approved_count = sum(review_is_current(ann) for ann in annotations.values())
    # 当前批准派生物写新目录，保留首次pending技术检查；退出后恢复通用模块状态。
    previous = common.DATA, common.RESULTS, common.review_is_current
    try:
        common.DATA, common.RESULTS, common.review_is_current = DATA, output, review_is_current
        common.render(preserve_existing_masks=EVENT.exists())
    finally:
        common.DATA, common.RESULTS, common.review_is_current = previous
    transforms,visible,extra_checks = [],[],[]
    for entry in manifest["items"]:
        identifier=entry["id"]
        ann=annotations[identifier]
        with Image.open(ROOT/entry["working_image"]) as image:
            work=image.convert("RGB")
        mask=np.asarray(Image.open(DATA/"masks"/(identifier+".png")))
        assert mask.dtype==np.uint8 and mask.shape==(1920,1080)
        assert set(np.unique(mask)).issubset(set(range(10))|{255})
        sample_tx={"id":identifier,"working_wh":[1080,1920],"coordinate_convention":"pixel boundaries"}
        for name,valid,canvas,scale in [("long960",(540,960),(544,960),.5),
                                        ("fixed640x480",(270,480),(640,480),.25)]:
            rgb,label,pad=padded_pair(work,mask,valid,canvas)
            directory=output/"input_visibility"/name
            directory.mkdir(parents=True,exist_ok=True)
            rgb.save(directory/(identifier+"_rgb.png"))
            label.save(directory/(identifier+"_mask.png"))
            overlay=common.overlay(rgb,np.asarray(label))
            panels=[common.annotate_panel(rgb,name+" RGB",(640,640)),
                    common.annotate_panel(overlay,"已复核标签可见性，非模型结果" if review_is_current(ann) else "草稿标签可见性，非模型结果",(640,640))]
            sheet=Image.new("RGB",(1280,694),"white")
            for i,panel in enumerate(panels):
                sheet.paste(panel,(i*640,0))
            sheet.save(directory/(identifier+"_preview.png"))
            sample_tx[name]={"valid_wh":valid,"canvas_wh":canvas,"pad_left_top":pad,
                            "source_to_input":[[scale,0,pad[0]],[0,scale,pad[1]],[0,0,1]],
                            "rgb_resampling":"bilinear","mask_resampling":"nearest","mask_padding":255}
            for risk in ann.get("risk_regions",[]):
                selected=np.zeros(mask.shape,bool)
                for region in ann["regions"]:
                    if region["id"] in risk["region_ids"]:
                        selected |= common.region_mask(region,work.size)
                expected=common.region_mask(risk,work.size)&selected&np.isin(mask,risk["expected_class_ids"])
                pixels=np.asarray(Image.fromarray(expected.astype(np.uint8)).resize(valid,Image.Resampling.NEAREST))
                widths=[float(np.linalg.norm(np.array(common.points([a,b],work.size))[0]-np.array(common.points([a,b],work.size))[1]))*scale
                        for a,b in risk.get("width_probes",[])]
                visible.append({"sample_id":identifier,"risk_id":risk["id"],"input":name,
                                "working_expected_pixels":int(expected.sum()),"input_expected_pixels":int(pixels.sum()),
                                "width_probes_input_px":widths,"human_review_status":"approved" if review_is_current(ann) else "pending",
                                "edge_lines_input_xy":[[[x*scale+pad[0],y*scale+pad[1]] for x,y in common.points(line,work.size)] for line in risk.get("edge_lines",[])],
                                "note":"仅试标几何像素提示，不代表RGB可辨认、模型精度或实例漏检率","miss_rate":None})
                if not expected.any():
                    raise ValueError(identifier+"/"+risk["id"]+"风险链接在ROI内无有效目标像素")
        transforms.append(sample_tx)
        exported=read(DATA/"labelme_exports"/(identifier+".json"))
        has_holes=any(r.get("holes") for r in ann["regions"])
        for shape,region in zip(exported["shapes"],ann["regions"]):
            shape["holes_normalized_extension"]=region.get("holes",[])
            shape["flags"]["has_holes_not_native_labelme"]=bool(region.get("holes"))
        exported["export_note"] += " 若存在holes，标准Labelme外轮廓不表达洞，扩展字段保留原数据；规范JSON为准，不可直接把此外轮廓当完整掩膜。"
        write(DATA/"labelme_exports"/(identifier+".json"),exported)
        extra_checks.append({"id":identifier,"holes_present":has_holes,"labelme_native_hole_equivalence":not has_holes,
                             "all_coordinates_including_holes_probes_pass":True,"ignore_reasons_present":True,
                             "nested_coordinate_points_checked":check_nested_coordinates(ann),
                             "annotation_sha256":digest(DATA/"annotations"/(identifier+".json")),
                             "is_human_ground_truth":review_is_current(ann),"training_allowed":False})
    write(output/"input_transforms.json",transforms)
    write(output/"risk_visibility_all_inputs.json",visible)
    checks=read(output/"checks.json")
    checks.update(campus_annotation_checks=extra_checks,human_review_pass=approved_count==len(IDS),training_allowed_by_this_result=False,
                  is_human_ground_truth=approved_count==len(IDS),checked_count=len(IDS),human_reviewed_count=approved_count)
    checks["canonical_annotation_hashes_before"]=annotation_hashes
    checks["canonical_annotations_unchanged"]=all(digest(DATA/"annotations"/(identifier+".json"))==annotation_hashes[identifier] for identifier in IDS)
    assert checks["canonical_annotations_unchanged"]
    checks["mask_files_unchanged"] = all(digest(DATA/"masks"/(identifier+".png"))==value for identifier,value in mask_hashes.items())
    assert checks["mask_files_unchanged"]
    if any(c["holes_present"] for c in extra_checks):
        checks["labelme_geometry_warning"]="Labelme标准外轮廓不原生表达holes，必须以规范区域JSON/PNG为准"
    write(output/"checks.json",checks)
    write_review_page(RESULTS / "review.html", output, manifest, annotations)
    if output != RESULTS:
        write_review_page(output / "review.html", output, manifest, annotations)
    print(json.dumps({"samples":len(IDS),"human_reviewed":approved_count,"pending":len(IDS)-approved_count,
                      "current_checks":str(output/"checks.json"),"training_allowed":False},ensure_ascii=False))


def write_review_page(destination, output, manifest, annotations):
    reviewed = sum(review_is_current(ann) for ann in annotations.values())
    prefix = os.path.relpath(output, destination.parent).replace("\\", "/")
    prefix = "" if prefix == "." else prefix + "/"
    data_url = os.path.relpath(DATA, destination.parent).replace("\\", "/")
    legend = " · ".join(f"{item['id']} {html.escape(item['name'])}" for item in read(DATA/"label_schema_draft.json")["classes"])
    page = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>校园首4试标复核</title><style>body{font:16px system-ui;max-width:1280px;margin:24px auto;padding:0 16px}img{max-width:100%}section{margin:32px 0}.warning{background:#fff3cd;padding:16px}.approved{background:#e8f5e9;padding:16px}p,li{line-height:1.7}</style>',
            '<h1>校园首4试标 · 当前人工复核状态</h1>',
            f'<p class="approved">本页首4中{reviewed}张用户单人复核通过，{len(annotations)-reviewed}张待审。当前几何与掩膜经批准摘要核验；不代表正式训练准入、模型质量或几何通行验收。本页没有模型预测，其他批次不由本次批准覆盖。</p>',
            '<p>全部属于campus_C_same_day_01同组开发，未进行校园训练；255是标注排除值，不是模型未知类。两档图仅为Pillow可见性预览，mask最近邻并补255，不声称与模型张量逐字节相同。</p>', '<p>'+legend+'；255 ignore</p>']
    if EVENT.exists():
        event_url = os.path.relpath(EVENT, destination.parent).replace("\\", "/")
        page.append(f'<p>用户批准原话：“这四张都通过”。<a href="{event_url}">本次校园专用批准记录</a>；记录时间仅为记账时间，不代表看图耗时。</p>')
    progress_url = os.path.relpath(ROOT / "data/xiamen_capture_v1/annotation_progress.json", destination.parent).replace("\\", "/")
    page.append(f'<p><a href="{progress_url}">统一校园进度</a>：其他候选的最新产出/待审数单独统计，本页只负责首4批准状态。</p>')
    batch2 = ROOT / "results/campus_annotation_batch2_v1/review.html"
    if batch2.exists():
        batch2_url = os.path.relpath(batch2, destination.parent).replace("\\", "/")
        page.append(f'<p><a href="{batch2_url}">第二批6张独立待复核页面</a>；不继承首4批准。</p>')
    for entry in manifest["items"]:
        sid = entry["id"]
        approved = review_is_current(annotations[sid])
        label = "用户单人复核通过" if approved else "助手草稿，待人工复核"
        page += [f'<section id="{sid}"><h2>{sid} · {html.escape(entry["purpose"])}</h2>',
                 f'<p>{html.escape(entry["source_id"])}；原片时间{entry["decoded_timestamp_s"]:.6f}s；{label}；正式训练准入：否。</p>']
        if sid == "C04" and SIDECAR.exists():
            fact = read(SIDECAR)
            fact_url = os.path.relpath(SIDECAR, destination.parent).replace("\\", "/")
            page += ['<p class="warning"><strong>C04现场补充：种类已确认，当前像素保留原批准ignore范围。</strong>',
                     '<br>用户原话：“'+html.escape(fact["statement_verbatim"])+'”。已知为地下线缆金属盖板，略微凸起。高度mm、边缘形态、距离、能否通过均未测；不据此自动赋3/4/5或0。以后改盖面/边缘像素需作为新修订复核。',
                     f'<a href="{fact_url}">现场补充与本次批准摘要绑定</a></p>']
        page += [f'<img src="{prefix}overlays/{sid}.jpg" alt="{sid}当前复核状态叠加">',
                 f'<p><a href="{data_url}/annotations/{sid}.json">canonical JSON</a> · <a href="{data_url}/masks/{sid}.png">原批准mask</a> · <a href="{data_url}/labelme_exports/{sid}.json">Labelme导出</a></p>',
                 f'<details><summary>960长边可见性（非推理）</summary><img src="{prefix}input_visibility/long960/{sid}_preview.png"></details>',
                 f'<details><summary>固定640×480可见性（非推理）</summary><img src="{prefix}input_visibility/fixed640x480/{sid}_preview.png"></details>']
        heading = "原复核问题（本次已通过，历史提问留存）" if approved else "待复核问题"
        page += [f'<details><summary>{heading}</summary><ul>'+''.join('<li>'+html.escape(str(q))+'</li>' for q in annotations[sid].get('review_questions',[]))+'</ul></details>',
                 '<details><summary>原始试标限制（历史措辞留存，批准状态以当前记录为准）</summary><ul>'+''.join('<li>'+html.escape(str(q))+'</li>' for q in annotations[sid].get('known_limits',[]))+'</ul></details>']
        for risk in annotations[sid].get("risk_regions", []):
            page.append(f'<details><summary>{html.escape(risk["id"])}风险局部</summary><img src="{prefix}details/{sid}_{risk["id"]}.jpg"></details>')
        page.append('</section>')
    page.append('<p>工作图1080×1920不裁切；显示缩放和局部放大不增加细节。旧pending技术报告作为历史保留，新检查单独存放。</p></html>')
    destination.write_text("\n".join(page), encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","render"])
    parser.add_argument("--drafts-ready",action="store_true",help="仅主控确认四份JSON齐备后使用")
    args=parser.parse_args()
    if args.action=="prepare":
        prepare()
    else:
        if not args.drafts_ready and not EVENT.exists():
            parser.error("先等主控确认草稿齐备，再传--drafts-ready")
        render()

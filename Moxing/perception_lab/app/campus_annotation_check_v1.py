"""校园试标派生物技术回读与有限锚点复查；不修改规范标注。"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode=True
import numpy as np
from PIL import Image, ImageDraw
import campus_annotation_pilot_v1 as pilot
from campus_annotation_review_v1 import EVENT

if (pilot.ROOT/"results/campus_annotation_review_v1/human_review_primary14_20261102.json").exists():
    from check_campus_approval_current_v1 import main as check_all_current
    check_all_current()
    raise SystemExit(0)

if EVENT.exists():
    # 批准后单独输出current检查；下面保持首次pending技术检查兼容。
    from check_campus_review_current_v1 import check_current
    check_current()
    raise SystemExit(0)

ROOT,DATA,RESULTS=pilot.ROOT,pilot.DATA,pilot.RESULTS
manifest=pilot.read(DATA/"manifest.json")
annotations=pilot.validate_drafts(manifest)
checks=pilot.read(RESULTS/"checks.json")
rows=[]
for entry in manifest["items"]:
    identifier=entry["id"]
    ann=annotations[identifier]
    with Image.open(DATA/"masks"/(identifier+".png")) as image:
        mask=np.asarray(image).copy()
        mode=image.mode
    exported=pilot.read(DATA/"labelme_exports"/(identifier+".json"))
    restored=Image.new("L",(1080,1920),255)
    draw=ImageDraw.Draw(restored)
    for shape in exported["shapes"]:
        assert all(0<=p[0]<1080 and 0<=p[1]<1920 for p in shape["points"])
        assert shape["flags"]["assistant_draft"] is True
        if shape["shape_type"]=="polygon":
            draw.polygon([tuple(p) for p in shape["points"]],fill=int(shape["label"]))
        elif shape["shape_type"]=="rectangle":
            draw.rectangle([tuple(p) for p in shape["points"]],fill=int(shape["label"]))
        else:
            raise ValueError("未验证的Labelme形状")
    same=np.array_equal(np.asarray(restored),mask)
    inputs={}
    for name,valid,canvas,left in [("long960",(540,960),(544,960),2),("fixed640x480",(270,480),(640,480),185)]:
        directory=RESULTS/"input_visibility"/name
        with Image.open(directory/(identifier+"_mask.png")) as image:
            value=np.asarray(image)
            assert image.mode=="L" and image.size==canvas and value.dtype==np.uint8
            assert set(np.unique(value)).issubset(set(range(10))|{255})
        expected=np.asarray(Image.fromarray(mask).resize(valid,Image.Resampling.NEAREST))
        core_match=np.array_equal(value[:,left:left+valid[0]],expected)
        padding=np.ones(value.shape,bool)
        padding[:,left:left+valid[0]]=False
        pad_pass=bool(np.all(value[padding]==255))
        inputs[name]={"valid_wh":valid,"canvas_wh":canvas,"padding_pixels":int(padding.sum()),
                      "nearest_core_exact":core_match,"padding_255_pass":pad_pass}
    row={"id":identifier,"mask_mode":mode,"dtype":str(mask.dtype),"mask_wh":[mask.shape[1],mask.shape[0]],
         "source_hash_pass":pilot.digest(ROOT/entry["source"])==entry["source_sha256"],
         "working_hash_pass":pilot.digest(ROOT/entry["working_image"])==entry["working_sha256"],
         "annotation_hash_pass":pilot.digest(DATA/"annotations"/(identifier+".json"))==checks["canonical_annotation_hashes_before"][identifier],
         "nested_points_checked":pilot.check_nested_coordinates(ann),
         "holes_count":sum(len(r.get("holes",[])) for r in ann["regions"]),
         "width_probes_count":sum(len(r.get("width_probes",[])) for r in ann.get("risk_regions",[])),
         "edge_lines_count":sum(len(r.get("edge_lines",[])) for r in ann.get("risk_regions",[])),
         "labelme_export_raster_exact":same,"labelme_ui_open_tested":False,"inputs":inputs}
    if identifier=="C04":
        region=next(r for r in ann["regions"] if r["id"]=="metal_strip_structure_uncertain")
        strip=pilot.common.region_mask(region,(1080,1920))
        intersections={risk["id"]:int((strip&pilot.common.region_mask(risk,(1080,1920))).sum()) for risk in ann["risk_regions"]}
        row["uncertain_strip"]={"explicit_class":region["class_id"],"pixels":int(strip.sum()),
                                 "all_mask_pixels_255":bool(np.all(mask[strip]==255)),
                                 "stairs_or_edge_pixels":int(np.isin(mask[strip],[3,4]).sum()),"risk_roi_intersections":intersections}
        assert region["class_id"]==255 and row["uncertain_strip"]["all_mask_pixels_255"]
        assert not any(intersections.values())
    assert mode=="L" and mask.dtype==np.uint8 and same
    assert row["source_hash_pass"] and row["working_hash_pass"] and row["annotation_hash_pass"]
    assert all(v["nearest_core_exact"] and v["padding_255_pass"] for v in inputs.values())
    rows.append(row)

# 点在实际源预览上选取，期望值不根据mask修改；匹配也不等于人工批准。
anchors=[
    ("A1","C01",(400,850),[0],"可见走廊地面","visual_spot_check"),
    ("A2","C02",(300,490),[5],"可见黑色椅面实体","visual_spot_check"),
    ("A3","C02",(320,690),[0],"椅脚之间/椅下开放区可见地面","visual_spot_check"),
    ("A4","C03",(300,480),[0],"楼梯前方可见平台","visual_spot_check"),
    ("A5","C03",(350,800),[3],"可见连续石阶结构","visual_spot_check"),
    ("A6","C04",(400,750),[0],"弱光中可见地面","visual_spot_check"),
    ("A7","C04",(350,500),[5],"可见立式实体表面","visual_spot_check"),
    ("A8","C04",(300,845),[255],"金属条结构未知，按主控要求保持ignore","controller_rule_spot_check"),
    ("A9","C04",(30,400),[255],"深暗混合区，具体结构需主控复查","uncertain_requires_controller_review")
]
anchor_rows=[]
for anchor,identifier,(px,py),expected,note,basis in anchors:
    mask=np.asarray(Image.open(DATA/"masks"/(identifier+".png")))
    x,y=2*px,2*py
    actual=int(mask[y,x])
    match=actual in expected
    anchor_rows.append({"anchor":anchor,"sample_id":identifier,"preview_xy":[px,py],"working_xy":[x,y],
                        "expected_ids_from_source_spot_check":expected,"actual_mask_id":actual,
                        "match":match,"basis":basis,"note":note,
                        "status":"requires_controller_review" if not match or basis.startswith("uncertain") else "spot_match_pending_human"})
for identifier in pilot.IDS:
    image=Image.open(RESULTS/(identifier+"_source_preview.png")).convert("RGB")
    draw=ImageDraw.Draw(image)
    for row in anchor_rows:
        if row["sample_id"]!=identifier:
            continue
        x,y=row["preview_xy"]
        color=(0,255,255) if row["match"] else (255,0,0)
        draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=2)
        draw.text((x+8,y-12),row["anchor"],font=pilot.common.font(16),fill=color)
    directory=RESULTS/"anchors"
    directory.mkdir(exist_ok=True)
    image.save(directory/(identifier+"_source_anchors.png"))

visibility=pilot.read(RESULTS/"risk_visibility_all_inputs.json")
ignore=pilot.read(RESULTS/"ignore_regions.json")
assert all(row["working_expected_pixels"]>0 for row in visibility)
assert all(row["input_expected_pixels"]>0 for row in visibility)
assert all(str(row.get("reason","")).strip() and row["reason"]!="待说明" for row in ignore)
audit={"samples":rows,"technical_checks_pass":True,"canonical_annotations_unchanged":True,
       "positive_risk_count":len(visibility)//2,"all_positive_risks_nonempty_working_and_both_inputs":True,
       "all_ignore_rows_have_reason":True,"anchors":anchor_rows,
       "anchor_match_count":sum(r["match"] for r in anchor_rows),"anchor_count":len(anchor_rows),
       "anchors_are_human_ground_truth":False,"human_review_pass":False,"training_allowed":False,
       "resampling_scope":"Pillow bilinear visibility previews; same fit/letterbox geometry, not byte-identical OpenCV tensors or inference"}
pilot.write(RESULTS/"extended_checks.json",audit)

summary=["|样本|区域|风险ROI|ignore%|孔洞字段|探针|edge_lines|嵌套点|","|---|---:|---:|---:|---:|---:|---:|---:|"]
for basic,row in zip(checks["samples"],rows):
    summary.append(f"|{row['id']}|{basic['regions']}|{basic['risk_regions']}|{basic['ignore_fraction']*100:.3f}|{row['holes_count']}|{row['width_probes_count']}|{row['edge_lines_count']}|{row['nested_points_checked']}|")
probe_rows=["|样本/风险|960输入探针px|固定640×480输入探针px|","|---|---:|---:|"]
for item in visibility:
    if item["input"]=="long960" and item["width_probes_input_px"]:
        other=next(v for v in visibility if v["sample_id"]==item["sample_id"] and v["risk_id"]==item["risk_id"] and v["input"]=="fixed640x480")
        probe_rows.append(f"|{item['sample_id']}/{item['risk_id']}|{item['width_probes_input_px']}|{other['width_probes_input_px']}|")
anchor_table=["|点|样本|540预览坐标|期望/实际ID|状态|","|---|---|---|---|---|"]
for row in anchor_rows:
    anchor_table.append(f"|{row['anchor']}|{row['sample_id']}|{row['preview_xy']}|{row['expected_ids_from_source_spot_check']}/{row['actual_mask_id']}|{row['status']}|")
report=f'''# 校园首4试标技术报告

日期：2026年11月1日。按主控最新稳定canonical草稿重建，未改4份annotations、未读模型预测、未训练或连接设备。4份仍为助手草稿pending，真人批准0/4，不是真值或训练准入。

## 当前派生物检查

{chr(10).join(summary)}

共{sum(x['regions'] for x in checks['samples'])}区域、11个正例风险ROI。工作图/类别PNG均1080×1920，mask为单通道L、uint8、只含0..9/255。源PNG/工作图SHA、annotations渲染前后摘要、所有规范化外轮廓/holes/probes/edge_lines坐标及风险链接通过检查。11个正例在工作图与两档nearest输入中均非空；此处非空不等于RGB可辨认、模型漏检率或准确率。当前4份holes字段均空；C02椅脚间地面由底层地面和分离实体轮廓保留，不是复制一个椅子包围框。

4份Labelme格式导出经Pillow按原生polygon顺序重新栅格化，与规范mask逐像素一致；未安装/打开Labelme做UI验证。可编辑canonical JSON始终为主文件，技术通过不等于人工接受边界。

C04采用ignore底层；未知金属条mask全部255、0个台阶/边缘类像素，两个正例风险ROI与条带交叠均0。未依据外观补造台阶/路沿。ignore清单区分显式低光/遮挡/未知原因与“未勾画”，不把未标注统一说成不可见。255是标注排除值，不是模型未知类别。

## 输入可见性

960长边：有效540×960，补边544×960，左右各2像素，源到输入比例0.5。固定640×480：竖幅有效270×480，左右各185像素，源到输入比例0.25。RGB填114，mask使用nearest并填255，回读已核对所有padding与有效mask。变换在input_transforms.json。

两档RGB采用Pillow bilinear，仅供可见性预览；与既有fit/letterbox几何约定对应，未构造或检查真实模型张量、未推理，不声称Pillow与OpenCV逐字节一致。显示局部放大不增加细节。

{chr(10).join(probe_rows)}

C01当前新post_4探针在固定输入仅2.5像素，这是人工草稿几何提示，应由主控结合RGB复核；不据此自动删风险或声称模型漏检。C03另含5条手工边缘线，已核嵌套坐标并记录两档变换，不自动绘成额外语义类。

## 有限可见锚点

先实际查看未叠加的540×960源预览，再选9个少量内部点，未按mask结果改期望值。坐标按预览点×2映射工作图，避开细边；这是辅助定位，不是像素真值。实际匹配{audit['anchor_match_count']}/9，A9深暗结构无独立确认，无论匹配都保留需主控复查。若有不匹配只报告，不修改标签强行通过。

{chr(10).join(anchor_table)}

锚点图在anchors/C01_source_anchors.png至C04_source_anchors.png。主控需继续看叠加与局部，尤其C04金属条现场结构、低光边界及C01窄杆。

## 文件与复现

- review.html逐图显示review_questions和known_limits，包含C04金属条现场问题；无旧公开批次“10张/其余6张”文案。
- overlays/：工作图/草稿叠加/彩色mask；details/：11个风险局部及960输入局部。
- input_visibility/long960与fixed640x480：实际预览RGB、nearest标签、含padding的可见性图；risk_visibility_all_inputs.json：两档像素和探针/边缘线。
- data/campus_annotation_pilot_v1/annotations：主控canonical未改；masks/和labelme_exports/为派生导出。
- checks.json、extended_checks.json、ignore_regions.json、annotation_hashes记录技术和有限锚点检查。旧修订结果只留技术检查快照，不冒充当前版本。

```powershell
.\\.venv\\Scripts\\python.exe app\\campus_annotation_pilot_v1.py render --drafts-ready
.\\.venv\\Scripts\\python.exe app\\campus_annotation_check_v1.py
```

全部属于campus_C_same_day_01开发试标组，不构成4个独立场次或最终测试集。无真人批准，训练准入始终为False。
'''
(RESULTS/"技术检查报告.md").write_text(report,encoding="utf-8")
print(json.dumps({"technical_checks_pass":True,"regions":sum(x['regions'] for x in checks['samples']),
                  "risks":11,"anchors_matched":audit['anchor_match_count'],"anchors":9,
                  "human_review_pass":False,"training_allowed":False},ensure_ascii=False))

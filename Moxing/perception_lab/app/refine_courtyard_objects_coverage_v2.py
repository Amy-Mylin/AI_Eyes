"""仅修N06D06/N06D02的全图可辨语义；保留历史版本，新稿逐图待批准。"""

import copy
import html
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eyeview_structure_batch_v1 import ROOT, polygon, render, save, sha
from semantic13_smoke_v1 import pair

DATA = ROOT / "data/annotation_coverage_revision_v2"
OUT = ROOT / "results/annotation_coverage_revision_v2"
WORK = OUT / "objects_N06D06_N06D02_work"
COLORS = {0: (235,190,55), 2: (135,110,60), 5: (45,160,210), 8: (90,170,65),
          10: (165,65,220), 11: (180,105,35), 12: (20,105,50), 255: (145,145,145)}


def p(ident, cls, points, description):
    r = polygon(ident, cls, points)
    r["object_id"] = ident
    r["description_zh"] = description
    return r


def ground_d06():
    return [
        p("left_building",5,[[0,0],[718,0],[718,140],[654,160],[541,179],[340,198],[0,211]],"左侧红砖墙、门洞内可见固定墙面及白柱"),
        p("right_building",5,[[889,0],[1279,0],[1279,190],[1011,187],[888,176]],"右侧白砖建筑、柱及窗洞可见固定表面"),
        p("portal_distant_vegetation",8,[[718,0],[889,0],[889,128],[718,132]],"门洞后远景混合植被；不能关联到具体树的部分不自动改12"),
        p("portal_distant_grass",2,[[718,103],[889,103],[889,132],[718,133]],"栏杆后可见的草地"),
        p("natural_ground",2,[[0,178],[438,178],[654,157],[889,170],[1012,184],[1279,188],[1279,719],[0,719]],"草地、缺草裸土及植被下可见土；阴影不改变类别"),
        p("rear_open_paving",0,[[647,150],[718,133],[889,133],[889,174],[826,181],[772,199],[688,204],[609,190],[548,181]],"远端连通铺装、门洞前硬地面"),
        p("left_curve_and_foreground",0,[[546,719],[574,610],[591,517],[600,435],[601,389],[592,354],[576,326],[549,291],[529,260],
            [510,231],[495,215],[491,204],[501,191],[525,181],[558,175],[605,168],[656,157],[699,151],
            [735,158],[692,174],[659,190],[652,205],[669,223],[704,249],[737,277],[765,304],[790,322],
            [814,339],[840,365],[860,392],[879,423],[898,457],[920,498],[952,550],[999,621],[1059,719]],"左侧弯道、前景主铺装及鹅卵石装饰边；不凭接缝创造路沿"),
        p("right_cross_paving",0,[[652,196],[673,181],[717,165],[771,154],[819,151],[890,150],[889,174],[831,175],
            [795,185],[771,195],[774,206],[816,222],[865,237],[927,253],[999,270],[1075,290],[1150,310],
            [1224,332],[1279,348],[1279,401],[1233,382],[1178,363],[1120,344],[1057,326],[995,307],
            [931,288],[871,272],[819,257],[762,242],[713,226],[672,214]],"右侧横向/弯曲铺装，与前景通路连接"),
        p("central_stone_crossing",0,[[630,257],[680,252],[740,257],[799,264],[878,280],[971,304],[1020,315],
            [940,318],[865,320],[803,322],[759,320],[718,309],[682,292],[650,274]],"中央浅色石拼铺装及填缝"),
        p("far_stone_crossing",0,[[579,205],[651,206],[686,215],[699,225],[647,225],[588,222]],"远端浅色拼石连接带"),
        p("foreground_stone_paving",0,[[902,466],[983,464],[1088,466],[1180,462],[1279,463],[1279,719],[1055,719],[1003,630],[950,545]],"右前景浅色拼石铺装，接缝仍属铺装"),
        p("grass_island_far",2,[[595,190],[650,192],[689,194],[692,204],[658,207],[578,205]],"远端小草地岛"),
        p("bare_soil_rear_island",2,[[642,166],[699,163],[751,162],[776,163],[757,170],[725,176],
            [687,178],[651,177],[627,174]],"远端稀草/裸土小岛，不能随周围硬铺装标0"),
        p("grass_island_middle",2,[[587,226],[650,226],[706,228],[758,238],[801,252],[830,258],[783,259],
            [726,263],[679,270],[633,267],[608,258]],"中央草地岛"),
        p("grass_island_near",2,[[778,323],[831,316],[908,315],[984,315],[1055,329],[1121,349],[1185,372],
            [1247,394],[1279,404],[1279,460],[1183,464],[1078,466],[979,466],[905,467],[885,428],
            [866,397],[847,372],[826,351],[806,338]],"近端大草地/裸土岛，石拼铺装上方"),
    ]


def ground_d02():
    return [
        p("building_fixed_surfaces",5,[[0,0],[1279,0],[1279,213],[1115,209],[945,195],[778,207],[514,226],[0,238]],"建筑、窗格、空调、固定管线及远端栏杆"),
        p("natural_ground",2,[[0,214],[490,219],[779,204],[941,189],[1129,201],[1279,211],[1279,719],[0,719]],"前景草地、树下裸土与零星枯草"),
        p("building_apron",0,[[176,208],[437,202],[487,210],[474,222],[308,230],[180,228]],"建筑脚下可辨灰色硬铺装"),
        p("left_curve_paving",0,[[352,719],[380,607],[408,518],[447,430],[494,365],[543,315],[598,279],[667,252],
            [752,232],[842,223],[944,217],[1045,214],[1141,212],[1217,208],[1279,208],[1279,226],
            [1209,229],[1120,233],[1022,239],[950,247],[887,267],[839,287],[798,309],[776,330],
            [759,351],[754,377],[776,408],[810,454],[845,524],[871,622],[868,719]],"左弯主铺装与鹅卵石边；椅子遮挡部分以后画可见实体覆盖"),
        p("right_curve_foreground",0,[[1226,226],[1224,240],[1181,248],[1161,259],[1153,280],[1157,304],
            [1168,326],[1189,346],[1214,366],[1247,385],[1279,404],[1279,490],[1240,481],[1221,473],
            [1197,459],[1160,440],[1125,420],[1093,399],[1062,379],[1042,359],[1029,340],[1026,315],
            [1023,291],[1026,280],[1036,256],[1066,243],[1122,235],[1183,228]],"右弯道及鹅卵石边往前景的可见铺装，沿实际曲线逐点修订"),
        p("middle_stone_strip",0,[[785,292],[852,288],[919,290],[984,292],[1028,294],[1037,338],[989,340],
            [930,337],[862,330],[805,326],[761,323]],"中央浅色拼石横带"),
        p("foreground_stone_paving",0,[[854,467],[935,467],[1024,469],[1114,470],[1195,474],[1279,482],[1279,719],[810,719],[839,629]],"右前景浅色拼石铺装与填缝"),
        p("bare_soil_far_island",2,[[884,252],[943,251],[1011,256],[1041,259],[1026,280],[971,284],[916,283],[845,283]],"远端裸土小岛"),
        p("grass_near_island",2,[[761,332],[825,331],[884,334],[945,338],[985,338],[1029,340],[1042,359],
            [1062,379],[1093,399],[1125,420],[1160,440],[1197,459],[1221,473],
            [1110,469],[1021,467],[930,466],[854,465],[817,449],[787,413],[761,382],[753,360]],"近端草地岛，椅背纸箱后方实际可见草地"),
    ]


NAMES = {
    "front_hedge": "左前景大灌木及可见枝干", "purple_hedge": "左后紫叶灌木", "rear_hedge": "建筑前低矮绿篱",
    "right_round_shrub": "右侧球状灌木", "far_right_shrub": "右边缘球状灌木", "foreground_rock": "左前景长石块",
    "left_small_rock": "左后小石块", "right_long_rock": "右侧长石块", "portal_tree_left": "门洞后左侧可确认树干",
    "portal_tree_right": "门洞后右侧可确认树干", "portal_canopy": "门洞内可关联树木的可见枝叶",
    "small_portal_shrub": "门洞右侧小灌木", "left_front_shrub": "左边缘前景圆灌木及枝干", "rear_shrub_left": "大树右侧第一丛灌木",
    "rear_shrub_middle": "后排中左灌木", "rear_shrub_large": "后排中央大灌木", "rear_shrub_right": "后排中右灌木",
    "rear_shrub_right_small": "右侧树干后灌木", "right_middle_shrub": "右侧中景灌木组", "right_edge_shrub": "右边缘近景灌木",
    "large_tree_trunk": "大树可见树干与根部", "upper_tree_canopy": "上方可确认树冠与枝条", "right_tree_trunk": "右侧细树干",
    "right_palm": "右上棕榈可见树干与叶片", "rear_stone": "后排灌木前长石条", "right_stone": "右边缘石块",
}


def assisted_regions(sid):
    spec = json.loads((WORK / f"SAM_{sid}/annotation.json").read_text(encoding="utf-8"))
    values = []
    for source in spec["regions"]:
        r = copy.deepcopy(source)
        key = r["id"].rsplit("_",1)[0]
        r["object_id"], r["description_zh"] = key, NAMES[key]
        r["id"] = "assisted_"+r["id"]
        r["review_status"] = "pending"
        # 实心石块的纹理不是洞；植被枝叶与枝干之间的真实孔洞保持底层语义。
        if r["class_id"] == 5:
            r["holes"] = []
        values.append(r)
    return values


def build(sid, parent_path):
    old = json.loads((ROOT / parent_path).read_text(encoding="utf-8"))
    image_path = ROOT / f"results/development_capture_20261106/frames/{sid}.png"
    source = Image.open(image_path).convert("RGB")
    assert source.size == (1280,720)
    target = DATA / f"{sid}_review_v2.json"
    if target.exists():
        prior = json.loads(target.read_text(encoding="utf-8"))
        assert prior["human_review"]["status"] == "pending" and not prior["training_allowed"] and not prior["is_human_ground_truth"]
    regions = ground_d06() if sid == "N06D06" else ground_d02()
    if sid == "N06D06":
        # 门洞后的细栏杆不能用一整块5吞掉其后可见绿地。
        regions += [p("portal_fence_top",5,[[718,98],[888,99],[888,101],[718,100]],"远景栏杆横杆"),
                    p("portal_fence_bottom",5,[[718,125],[889,125],[889,128],[718,128]],"远景栏杆底部可见横杆")]
        for x in range(720,889,4):
            regions.append(p(f"portal_fence_bar_{x}",5,[[x,100],[x+1,100],[x+1,126],[x,126]],"栏杆可见细竖杆；间隙沿用后方真实背景"))
        regions.append(p("small_fixed_object_rear",5,[[823,137],[828,135],[831,139],[830,144],[824,145],[822,142]],"远端硬地面上可辨小型固定实体，不推断用途"))
        regions.append(p("small_stone_left_grass",5,[[455,278],[478,275],[489,278],[489,283],[477,286],[454,286]],"左侧草地上的小块浅色石材"))
        regions.append(p("small_stone_at_wall",5,[[1067,177],[1099,175],[1107,179],[1107,185],[1068,185]],"右侧建筑脚下的小块可见石材/实体"))
    else:
        regions += [p("visible_wall_pipe_horizontal",5,[[398,200],[433,201],[455,205],[455,207],[433,203],[398,202]],"外墙可见浅色管线，不随脚下铺装改0"),
                    p("visible_wall_pipe_down",5,[[432,188],[435,188],[435,213],[446,215],[453,214],[453,217],[445,218],[432,216]],"外墙向下弯曲的可见管线")]
    assisted = assisted_regions(sid)
    # 先远景树，再画前景灌木和石块；语义类别由原图上下文判定，不靠SAM名字。
    regions += [r for r in assisted if r["class_id"] == 12]
    regions += [r for r in assisted if r["class_id"] == 8]
    regions += [r for r in assisted if r["class_id"] == 5]
    if sid == "N06D02":
        # 草稿里被座面纹理/箱上印刷切出的假孔洞不是地面，真实椅下空隙在外轮廓凹口。
        for original in old["regions"]:
            if original["class_id"] in (10,11):
                r = copy.deepcopy(original); r["id"] = "retained_"+r["id"]; r["object_id"] = "chair" if r["class_id"]==10 else r["id"]
                r["description_zh"] = "椅子可见椅背、座面、扶手、细腿" if r["class_id"]==10 else "画内可见纸箱面，贴纸印刷仍属箱体"
                if r["class_id"]==10:r["holes"] = []
                r["review_status"]="pending";regions.append(r)
    else:
        for original in old["regions"]:
            if original["class_id"] in (10,11):
                r=copy.deepcopy(original);r["id"]="retained_"+r["id"];r["object_id"]="chair"if r["class_id"]==10 else r["id"]
                r["description_zh"]="椅子画内可见部件"if r["class_id"]==10 else"上下纸箱可见表面"
                r["review_status"]="pending";regions.append(r)
    uncertain=[]
    if sid=="N06D02":
        uncertain.append(p("carton_handle_dark_interior",255,[[724,444],[728,441],[733,442],[736,445],[737,450],[735,454],[730,456],[726,454],[723,450]],
                           "纸箱圆形提手孔的黑暗内部无法确认具体可见后表面；不把真实开孔填为纸箱或地面"))
    regions += uncertain
    annotation={**old,"image":str(image_path.relative_to(ROOT)),"mask":str((DATA/f"{sid}_review_v2.png").relative_to(ROOT)),
        "coordinate_system":"pixel_xy_on_reference_png","image_wh":[1280,720],"regions":regions,
        "human_review":{"status":"pending","source":None,"note":"新增全图可辨覆盖草稿，旧局部批准不自动批准新范围"},
        "is_human_ground_truth":False,"training_allowed":False,"coverage_status":"visible_semantics_revised_pending_human_review",
        "scope":"整图可辨语义覆盖修订；保留真实孔洞/遮挡/邻接背景，不是通行或质量通过",
        "revision_parent":{"annotation":parent_path,"sha256":sha(ROOT/parent_path),"mask_sha256":sha(ROOT/old["mask"])},
        "ignore_reason_register":[{"region":r["id"],"kind":"uncertain_visible_interior","reason":r["description_zh"]}for r in uncertain],
        "provenance":{"source_image_sha256":sha(image_path),"SAM_contour_proposal_sha256":sha(WORK/f"SAM_{sid}/annotation.json"),
                      "label_rule_reference":"docs/十三类标签扩展草案-v0.3.md","semantic_quality_forwards":0,"training_steps":0},
        "overlap_priority":"last visible region wins; holes preserve the visible background layer"}
    save(target,annotation)
    mask=render(regions,source.size);Image.fromarray(mask).save(DATA/f"{sid}_review_v2.png")
    assert np.array_equal(mask,render(json.loads(target.read_text(encoding="utf-8"))["regions"],source.size))
    assert len({r["id"]for r in regions})==len(regions)
    assert all(0<=x<1280 and 0<=y<720 for r in regions for x,y in r["points"])
    assert set(np.unique(mask)) <= set(range(13))|{255}
    assert np.array_equal(mask,np.asarray(Image.open(DATA/f"{sid}_review_v2.png")))
    color=np.full((*mask.shape,3),145,np.uint8)
    for cid,rgb in COLORS.items():color[mask==cid]=rgb
    over=(np.asarray(source)*.55+color*.45).astype(np.uint8)
    Image.fromarray(over).save(OUT/f"{sid}_review_v2_overlay.png");Image.fromarray(color).save(OUT/f"{sid}_review_v2_labels.png")
    boxes={"environment_left":(0,0,720,350),"environment_right":(650,0,1280,350),"ground":(0,150,1280,720),
           "curve":(450,145,1280,470)if sid=="N06D06"else(960,210,1280,490),
           "object":(870,145,1020,295)if sid=="N06D06"else(600,335,920,720)}
    for key,box in boxes.items():
        raw=source.crop(box);overlay=Image.fromarray(over).crop(box)
        factor=(4 if sid=="N06D06"else 2)if key=="object"else(2 if key=="curve"and sid=="N06D02"else 1)
        if factor>1:
            raw=raw.resize((raw.width*factor,raw.height*factor),Image.Resampling.NEAREST)
            overlay=overlay.resize(raw.size,Image.Resampling.NEAREST)
        detail=Image.new("RGB",(raw.width*2,raw.height),"white");detail.paste(raw);detail.paste(overlay,(raw.width,0));detail.save(OUT/f"{sid}_review_v2_{key}.png")
    array,small,tx=pair({"image":annotation["image"],"mask":annotation["mask"]})
    smallcolor=np.full((*small.shape,3),145,np.uint8)
    for cid,rgb in COLORS.items():smallcolor[small==cid]=rgb
    raw960=(array[0].transpose(1,2,0)*255).round().astype(np.uint8)
    Image.fromarray(small).save(OUT/f"{sid}_review_v2_960_mask.png")
    Image.fromarray((raw960*.55+smallcolor*.45).astype(np.uint8)).save(OUT/f"{sid}_review_v2_960_overlay.png")
    inventory={}
    for r in regions:
        key="portal_fence_bars"if r["id"].startswith("portal_fence_bar_")else r["object_id"]
        row=inventory.setdefault(key,{"object_id":key,"description_zh":r["description_zh"],"class_id":r["class_id"],"region_ids":[],"status":"pending_human_review","points":[]})
        row["region_ids"].append(r["id"]);row["points"]+=r["points"]
    for row in inventory.values():
        points=np.asarray(row.pop("points"));row["bbox_xyxy"]=[int(points[:,0].min()),int(points[:,1].min()),int(points[:,0].max()),int(points[:,1].max())]
    save(OUT/f"{sid}_review_v2_coverage.json",{"items":list(inventory.values()),"remaining_255":annotation["ignore_reason_register"],
         "boundary_note":"可辨区域已经逐区补画，细小叶缘与背景混合像素仍是待真人复核的草稿边界；255不表示未做工作或默认背景。", "human_approved":False})
    rows=''.join('<tr><td>'+html.escape(r['description_zh'])+'<br><small>'+r['object_id']+'</small></td><td>'+str(r['class_id'])+'</td><td>'+str(r['bbox_xyxy'])+'</td><td>待复核</td></tr>'for r in inventory.values())
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{sid}全图覆盖v2待复核</title>
<style>body{{font:17px/1.6 system-ui;max-width:1550px;margin:24px auto;background:#eef2f5;color:#172033}}section{{padding:20px;background:white;margin:20px 0}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd3db;padding:6px;text-align:left}}.scene{{position:relative;line-height:0}}.scene img{{display:block;width:100%}}.scene .over{{position:absolute;inset:0;opacity:.65}}</style>
<h1>{sid}：可辨语义覆盖修订v2，待真人复核</h1><p>仅这张新草稿；旧局部批准不自动批准新覆盖。未训练、未运行质量模型，颜色不是通行结论。</p>
<p>黄0硬铺装、棕2草地/裸土、蓝5建筑/石块/固定实体、浅绿8灌木、深绿12可确认树干/树冠、紫10椅子、赭11纸箱、灰255确实不清。灌木不批量改成树。</p>
<section><h2>全图：原图与标签透明度</h2><input type="range" min="0" max="1" step=".05" value=".65" oninput="document.querySelector('.over').style.opacity=this.value"><div class="scene"><img src="../development_capture_20261106/frames/{sid}.png"><img class="over" src="{sid}_review_v2_labels.png"></div></section>
<section><h2>完整960输入变换（含padding）</h2><img src="{sid}_review_v2_960_overlay.png"></section>'''
    for key in boxes:page+=f'<section><h2>{key}：左原图／右叠加</h2><img src="{sid}_review_v2_{key}.png"></section>'
    page+='<section><h2>中文覆盖清单</h2><table><tr><th>对象/区域</th><th>ID</th><th>原图bbox</th><th>状态</th></tr>'+rows+'</table></section>'
    page+='<section><h2>255原因</h2><ul>'+(''.join('<li>'+html.escape(r['reason'])+'</li>'for r in annotation['ignore_reason_register'])or'<li>当前没有整块未完成区域留为255；叶缘/孔洞等仍需真人确认。</li>')+'</ul>'
    page+=f'<a href="../../data/annotation_coverage_revision_v2/{sid}_review_v2.json">可编辑JSON</a> · <a href="../../data/annotation_coverage_revision_v2/{sid}_review_v2.png">单通道mask</a></section></html>'
    review=OUT/f"review_{sid}_v2.html";review.write_text(page,encoding="utf-8")
    links=re.findall(r'(?:src|href)="([^"]+)"',page);assert all((OUT/link).resolve().is_file()for link in links)
    save(OUT/f"{sid}_review_v2_validation.json",{"passed":True,"wh":list(source.size),"mode":"L","dtype":str(mask.dtype),
         "IDs":np.unique(mask).tolist(),"class_pixels":{str(c):int((mask==c).sum())for c in np.unique(mask)},"repaint_exact":True,"PNG_roundtrip_exact":True,
         "coordinates_in_bounds":True,"unique_region_ids":True,"links_passed":len(links),"transform_960":tx,
         "annotation_sha256":sha(target),"mask_sha256":sha(DATA/f"{sid}_review_v2.png"),"source_sha256":sha(image_path),
         "human_approved":False,"training_allowed":False,"semantic_quality_forwards":0,"training_steps":0,"SAM_batch_calls":1})
    print({"id":sid,"regions":len(regions),"ignore_pixels":int((mask==255).sum()),"human_approved":False})


def main():
    build("N06D06","data/development_annotation_20261106/N06D06.json")
    build("N06D02","data/development_near_scale_20261106/N06D02.json")


if __name__=="__main__":main()

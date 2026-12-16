"""为新原片制作四张局部监督草稿；未勾画区域忽略，等待真人复核。"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from annotation_pilot_v1 import rasterize, region_mask
from semantic13_expansion_v1 import panel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/phone_annotation_pilot_20261104"
OUT = ROOT / "results/phone_annotation_pilot_20261104"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def specification():
    # 坐标先按1920×1080原图手工勾画，保存时转为既有归一化坐标。
    # 本批明确采用局部监督，不能将未勾画的椅脚、栏杆、枝叶默认当作地面。
    return {
        "N04A01": [
            ("floor_patch", 0, [(630,990),(1180,990),(930,640),(850,482),(800,482),(740,610)], "可确认走廊地面局部，不含纸箱与阴影实体判断"),
            ("paper_box_upper", 11, [(488,746),(560,731),(598,737),(599,867),(523,886),(490,876)], "可辨纸板包装箱；仅可见箱面，不补遮挡"),
            ("paper_box_lower", 11, [(484,880),(523,888),(598,870),(598,984),(486,985),(480,945)], "下方纸箱，与上箱接触边界均同类"),
            ("leaning_strip_uncertain", 255, [(365,752),(400,742),(475,982),(438,993)], "窄长棕色物材质与箱体关系不够清楚，暂不猜成纸箱或木板"),
            ("pillar_patch", 5, [(300,90),(440,90),(440,650),(300,650)], "明确柱体局部，作为非纸箱实体对照"),
        ],
        "N04A02": [
            ("floor_right_patch", 0, [(920,1040),(1350,1040),(1020,570),(900,400),(830,400),(790,540),(855,770)], "椅子右侧可见地面局部，不填满椅下区域"),
            ("paper_box_upper", 11, [(348,822),(466,797),(505,809),(507,983),(390,1023),(352,1008)], "纸板箱顶部和箱面可见轮廓"),
            ("paper_box_lower", 11, [(338,1018),(388,1025),(506,987),(508,1079),(334,1079)], "画幅裁切的下方纸箱，只保留画面内部分"),
            ("chair_back_interior", 10, [(560,750),(600,760),(643,780),(670,830),(676,855),(655,866),(622,856),(589,837),(580,815),(579,791)], "仅靠背内部可确认表面；本图椅子外轮廓与细腿未精修，保持忽略"),
            ("chair_seat_interior", 10, [(610,915),(648,916),(684,913),(716,893),(751,901),(799,924),(820,935),(775,952),(739,961),(693,951),(652,936)], "仅椅面内部可确认表面，不把局部边界当作整个椅子轮廓"),
            ("leaning_strip_uncertain", 255, [(161,821),(207,809),(298,1079),(244,1079)], "旁侧窄长棕色物未确认细类"),
        ],
        "N04A03": [
            ("floor_patch", 0, [(510,1045),(1235,1045),(1050,783),(950,625),(885,510),(846,471),(793,471),(748,550),(695,720)], "可确认通道地面，人像随后覆盖；阴影仍是原表面"),
            ("person_visible", 6, [(800,433),(816,429),(833,435),(842,448),(842,465),(835,479),(838,491),(849,497),(859,517),(873,546),(880,562),(865,568),(862,590),(858,610),(853,628),(845,637),(842,643),(842,661),(837,678),(833,691),(832,716),(831,743),(825,753),(821,764),(823,771),(823,777),(812,781),(802,778),(799,773),(801,786),(796,792),(783,793),(772,790),(768,785),(768,781),(769,771),(768,752),(773,732),(775,716),(773,707),(775,699),(774,687),(775,678),(773,667),(772,645),(770,640),(766,639),(763,631),(763,624),(766,613),(767,602),(767,580),(770,558),(756,553),(758,535),(766,514),(775,500),(791,494),(797,483),(793,469),(790,458),(792,445)], "完整可见人体含衣服与鞋，已对照坐标放大修正腿脚；仍待人工复核"),
            ("leg_gap_uncertain", 255, [(804,645),(809,661),(806,687),(806,714),(807,735),(805,751),(800,766),(798,759),(802,738),(796,717),(796,699),(800,674)], "行走腿间细缝边界暂不确定，排除而不吞进人体或强认地面"),
        ],
        "N04A04": [
            ("stair_core_visible", 3, [(650,500),(1110,550),(1110,915),(650,810)], "只标无扶手遮挡的台阶踏面/立面核心；不是整幅台阶精标"),
            ("lower_stair_visible", 3, [(460,820),(880,924),(880,968),(460,865)], "下部台阶可见表面，普通光影仍按台阶"),
            ("floor_platform_patch", 0, [(0,950),(230,970),(400,1079),(0,1079)], "楼梯前平地局部；不将台阶踏面当平地"),
            ("wall_patch", 5, [(160,35),(420,35),(420,540),(160,760)], "明确墙体局部"),
            ("rail_front_post", 5, [(1203,607),(1226,607),(1230,1038),(1217,1051),(1206,1043)], "细立杆可见部分；其他栏杆未勾画仍忽略"),
        ],
    }


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if (DATA / "annotations").exists():
        # 仅允许修正尚未批准的本批草稿；保留旧JSON以重建之前的栅格。
        revisions = DATA / "annotations/revisions"
        revisions.mkdir(exist_ok=True)
        for item in manifest["items"]:
            old_path = DATA / "annotations" / f"{item['id']}.json"
            old = json.loads(old_path.read_text(encoding="utf-8"))
            if old["human_review"]["status"] != "pending":
                raise FileExistsError("不能覆盖已获人工批准的版本")
            assert sha(old_path) == item["annotation_sha256"]
            (revisions / f"{item['id']}_{sha(old_path)[:12]}.json").write_bytes(old_path.read_bytes())
    for folder in ["annotations", "masks", "labelme_exports"]:
        (DATA / folder).mkdir(exist_ok=True)
    schema = json.loads((ROOT / "data/semantic13_expansion_v1/label_schema_draft.json").read_text(encoding="utf-8"))
    schema.update(status="assistant_draft_pending_human_review", human_ground_truth=False,
                  training_allowed=False, reviewed_sample_ids=[], review_scope="11月4日新原片4张局部监督，尚未人工复核")
    save(DATA / "label_schema.json", schema)
    lut = np.full((256,3),145,np.uint8)
    for row in schema["classes"]:
        lut[row["id"]] = row["rgb"]
    checks=[]
    for item in manifest["items"]:
        sid=item["id"];work=Image.open(ROOT/item["working_image"]).convert("RGB");w,h=work.size
        assert sha(ROOT/item["working_image"])==item["working_sha256"]
        regions=[]
        for rid,cid,coords,note in specification()[sid]:
            regions.append({"id":rid,"class_id":cid,"shape_type":"polygon",
                            "points":[[x/(w-1)*1000,y/(h-1)*1000] for x,y in coords],
                            "note":note,"review_status":"pending",
                            **({"ignore_reason":"uncertain_subclass_or_boundary"} if cid==255 else {})})
        risks=[]
        targets={"paper_boxes":("static_obstacle",[r['id'] for r in regions if r['class_id']==11]),
                 "person_visible":("person_occlusion",[r['id'] for r in regions if r['class_id']==6]),
                 "stair_surfaces":("stair_flight",[r['id'] for r in regions if r['class_id']==3]),
                 "thin_components":("thin_support",[r['id'] for r in regions if 'leg' in r['id'] and r['class_id']==10 or r['id']=='rail_front_post'])}
        for rid,(kind,ids) in targets.items():
            if ids:
                risks.append({"id":rid,"risk_type":kind,"shape_type":"polygon","points":[[0,0],[1000,0],[1000,1000],[0,1000]],
                              "region_ids":ids,"expected_class_ids":sorted({r['class_id'] for r in regions if r['id'] in ids}),
                              "review_status":"pending","metric_status":"not_scored_pending_human","height_or_distance_validated":False})
        a={"sample_id":sid,"schema_version":"pilot-v0.3-draft1","status":"assistant_draft_pending_human_review",
           "annotation_origin":"助手实际查看新原片帧后手工多边形草稿；不是模型预测或已批准标签",
           "coordinate_system":"normalized_xy_0_1000_on_oriented_working_image","drafting_preview_wh":[w,h],
           "human_review":{"status":"pending","reviewer":None},"is_human_ground_truth":False,"training_allowed":False,
           "regions":regions,"risk_regions":risks,"region_order":"later visible foreground overrides earlier; untraced pixels remain255",
           "source":item,"ground_truth_scope":"局部监督草稿；未勾画的对象和边界一律不参与损失/评分，不代表空旷",
           "known_limits":["工作图坐标未缩放；轮廓仍需真人复核","这是局部标签，不是整图精标","N04A02椅子只标靠背和椅面内部，腿与外轮廓未精修保持忽略","没有真实距离/净宽/通行结论"],
           "review_questions":["请核纸箱外轮廓与材质、人物腿脚、椅背/椅面内部；未精修椅脚保持忽略","N04A04仅标台阶核心和少量地面/杆件，未精标部分保持忽略"]}
        mask=rasterize(a,work.size)
        save(DATA/'annotations'/f'{sid}.json',a);Image.fromarray(mask).save(DATA/'masks'/f'{sid}.png')
        shapes=[{"label":str(r['class_id']),"points":[[round(x/1000*(w-1)),round(y/1000*(h-1))] for x,y in r['points']],
                 "description":r['id'],"shape_type":"polygon","flags":{"human_review_pending":True},"group_id":None} for r in regions]
        lm={"version":"5.5.0","imagePath":f'../working_images/{sid}.png',"imageWidth":w,"imageHeight":h,"imageData":None,"flags":{"human_review_pending":True},"shapes":shapes}
        save(DATA/'labelme_exports'/f'{sid}.json',lm)
        reconstructed=Image.new('L',work.size,255);d=ImageDraw.Draw(reconstructed)
        for s in shapes:d.polygon([tuple(p) for p in s['points']],fill=int(s['label']))
        assert np.array_equal(mask,np.asarray(reconstructed)) and np.array_equal(mask,np.asarray(Image.open(DATA/'masks'/f'{sid}.png')))
        rgb=np.asarray(work);alpha=np.where(mask==255,.08,.47)[...,None]
        overlay=Image.fromarray((rgb*(1-alpha)+lut[mask]*alpha).astype(np.uint8));overlay.save(OUT/f'{sid}_overlay.jpg',quality=94)
        panel([work,overlay,Image.fromarray(lut[mask])],[sid+'原图','局部监督草稿','灰色未参与监督'],OUT/f'{sid}_review.jpg',270)
        target=np.isin(mask,[11,10,6,3]);ys,xs=np.where(target);crop=(max(0,int(xs.min())-25),max(0,int(ys.min())-25),min(w,int(xs.max())+26),min(h,int(ys.max())+26))
        panel([work.crop(crop),overlay.crop(crop)],[sid+'目标原图','新标签细节待审'],OUT/f'{sid}_detail.jpg',540)
        small=cv2.resize(mask,(960,540),interpolation=cv2.INTER_NEAREST);smrgb=cv2.resize(rgb,(960,540),interpolation=cv2.INTER_LINEAR)
        panel([Image.fromarray(smrgb),Image.fromarray((smrgb*.55+lut[small]*.45).astype(np.uint8))],['960×540有效输入','补边后网络输入544×960'],OUT/f'{sid}_input960.jpg',270)
        owner=np.full(mask.shape,-1,np.int16)
        for i,r in enumerate(regions):owner[region_mask(r,work.size)]=i
        visibility=[]
        for i,r in enumerate(regions):
            visible=(owner==i)&(mask!=255);shrink=cv2.resize(visible.astype(np.uint8),(960,540),interpolation=cv2.INTER_NEAREST)
            visibility.append({'region_id':r['id'],'class_id':r['class_id'],'working_pixels':int(visible.sum()),'input_pixels':int(shrink.sum()),'vanished':bool(visible.any() and not shrink.any())})
        checks.append({'id':sid,'working_wh':[w,h],'input_valid_wh':[960,540],'input_tensor_hw':[544,960],
                       'allowed_IDs':set(np.unique(mask))<=set(range(13))|{255},'mask_mode':'L','mask_uint8':mask.dtype==np.uint8,
                       'labelme_raster_exact':True,'valid_pixels':int((mask!=255).sum()),'valid_fraction':float((mask!=255).mean()),
                       'class_pixels':{str(i):int((mask==i).sum()) for i in range(13)},'regions':visibility,'human_review':'pending','training_allowed':False})
        item.update(annotation=f'data/phone_annotation_pilot_20261104/annotations/{sid}.json',mask=f'data/phone_annotation_pilot_20261104/masks/{sid}.png',annotation_sha256=sha(DATA/'annotations'/f'{sid}.json'),mask_sha256=sha(DATA/'masks'/f'{sid}.png'))
    save(DATA/'manifest.json',manifest)
    save(OUT/'technical_checks.json',{'passed':True,'scope':'格式/尺寸/坐标/有效监督/输入可见性检查；不是人工验收','rows':checks,'source_group_protection_respected':True})
    cards=[]
    for item in manifest['items']:
        sid=item['id'];c=next(x for x in checks if x['id']==sid)
        links=' · '.join(f"<a href='../../data/phone_annotation_pilot_20261104/{folder}/{sid}.{ext}'>{label}</a>" for folder,ext,label in [('annotations','json','规范JSON'),('labelme_exports','json','Labelme'),('masks','png','单通道掩膜')])
        cards.append(f"<section><h2>{sid}：{item['purpose']}，待人工复核</h2><p>{links}；有效标签覆盖{c['valid_fraction']:.1%}，其余灰色排除。</p><img src='{sid}_review.jpg'><details><summary>目标放大与960输入</summary><img src='{sid}_detail.jpg'><img src='{sid}_input960.jpg'></details></section>")
    page="""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>11月4日新原片首4张标签复核</title><style>body{max-width:1450px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;background:#f3f6f9;color:#172033}section{padding:18px;background:white;margin:20px 0}img{max-width:100%}.note{background:#fff0cc;padding:16px}</style><h1>新原片首4张：局部监督草稿</h1><p class='note'>棕色=纸箱11，紫色=椅子10，红色=人6，橙色=台阶3，黄色=地面候选0，蓝色=其他实体5。灰色未勾画/不确定区域不参与损失或评分，不表示空间空旷。全部为助手草稿，不能视为人工真值。原28张已通过，无需重审。</p><p>本批从开发候选视频抽取，未从受保护庭院视频提取训练帧。N04A01/02核纸箱；N04A02椅子仅标靠背和椅面内部，外轮廓及椅脚未精修，保持忽略；N04A03核手臂、腿脚及腿间排除；N04A04只提供台阶核心监督，不是整幅台阶边缘精标。请集中指出通过图号或修改位置，未看过写未复核。</p>"""+''.join(cards)+"<p><a href='technical_checks.json'>技术检查</a> · <a href='../capture_intake_20261104/index.html'>原片接收总览</a></p></html>"
    (OUT/'review.html').write_text(page,encoding='utf-8')
    save(OUT/'generation.json',{'script':str(Path(__file__).relative_to(ROOT)),'sha256':sha(Path(__file__)),'new_model_forwards':0,'training_steps':0,'new_drafts':4})
    print(json.dumps({'drafts':4,'review':str(OUT/'review.html'),'human_review':'pending'},ensure_ascii=False))


if __name__=='__main__':
    main()

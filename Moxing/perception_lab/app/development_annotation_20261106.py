"""四张新开发标签草稿：复用轮廓工具，保留来源和未审状态，不训练。"""

import copy
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eyeview_structure_batch_v1 import ROOT, polygon, render, save, sha
from semantic13_smoke_v1 import pair

DATA = ROOT / "data/development_annotation_20261106"
OUT = ROOT / "results/development_annotation_20261106"
COLORS = {0:(235,190,55),2:(135,110,60),3:(240,100,35),5:(45,160,210),10:(165,65,220),11:(180,105,35)}


def chair_regions(ident, bounds):
    helper = ROOT / f"results/sam_{ident}_draft"
    proposal = json.loads((helper / "annotation.json").read_text(encoding="utf-8"))
    regions = [copy.deepcopy(r) for r in proposal["regions"] if r["class_id"] == 10]
    for region in regions:
        region["holes"] = [h for h in region.get("holes",[]) if cv2.contourArea(np.asarray(h,np.int32))>=12]
    # 颜色阈值会漏掉纸箱白标签，框提示也误选椅背；改为目视轮廓并恢复遮挡扶手。
    if ident=="N06D01":
        shapes=[("upper_carton",11,[(685,266),(715,266),(740,273),(740,298),(687,294)]),
                ("lower_carton",11,[(687,294),(739,298),(747,326),(704,329),(687,321)]),
                ("crossing_arm_a",10,[(712,297),(717,296),(738,334),(734,336)]),
                ("crossing_arm_b",10,[(714,325),(719,328),(747,296),(744,293)])]
    else:
        shapes=[("upper_carton",11,[(944,168),(975,170),(974,189),(948,192)]),
                ("lower_carton",11,[(928,193),(969,190),(975,213),(941,218),(926,211)]),
                ("crossing_arm_a",10,[(939,213),(942,216),(980,187),(978,184)]),
                ("crossing_arm_b",10,[(939,191),(943,189),(971,226),(967,229)])]
    regions += [polygon(n,c,p) for n,c,p in shapes]
    return regions


def main():
    if DATA.exists():
        old=json.loads((DATA/"draft_manifest.json").read_text(encoding="utf-8"))
        assert old["human_approved"]==0 and not old["training_allowed"], "已审版本不覆盖"
    DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    candidates = json.loads((ROOT / "results/development_capture_20261106/candidate_manifest.json").read_text(encoding="utf-8"))
    chosen = ["N06D01","N06D06","N06D07","N06D11"]
    geometry = {
      "N06D01":[polygon("adjacent_paved_surface",0,[(631,302),(731,306),(795,439),(904,719),(475,719),(574,452),(581,383)]),
                 polygon("natural_ground_core",2,[(5,446),(356,446),(413,577),(397,719),(5,719)])],
      "N06D06":[polygon("paved_surface_at_feet",0,[(885,255),(993,261),(1069,306),(889,308),(835,281)]),
                 polygon("foreground_paved_surface",0,[(661,417),(791,421),(889,641),(632,641)]),
                 polygon("natural_ground_core",2,[(1040,338),(1185,338),(1250,430),(1050,430)])],
      "N06D07":[polygon("visible_entry_steps",3,[(367,289),(916,281),(911,321),(367,336)]),
                 polygon("platform_core",0,[(376,254),(844,247),(884,268),(371,279)]),
                 polygon("foreground_paving",0,[(17,469),(1200,454),(1260,471),(1260,548),(17,555)]),
                 polygon("left_static_pier_core",5,[(333,284),(352,283),(352,332),(333,333)])],
      "N06D11":[polygon("visible_stair_flight",3,[(107,0),(1279,0),(1279,719),(0,719),(0,384)]),
                 polygon("self_left_shoe_unknown",255,[(514,592),(650,592),(671,719),(514,719)]),
                 polygon("self_right_shoe_leg_unknown",255,[(684,719),(735,552),(865,545),(990,719)]),
                 polygon("self_bag_unknown",255,[(55,719),(68,629),(171,629),(215,719)])],
    }
    geometry["N06D01"] += chair_regions("N06D01",(683,263,748,333))
    geometry["N06D06"] += chair_regions("N06D06",(921,162,985,222))
    notes = {
      "N06D01":"正侧向完整可见椅子、上下纸箱、椅脚与邻接铺装。孔洞/扶手遮挡须保留；仅两块地面有标签，其余灰色未标。",
      "N06D06":"反方向椅子及被椅背/扶手遮住的纸箱可见部分，不能补画遮挡部分。目标较小，重点放大检查。",
      "N06D07":"入口整段可见踏面/立面均为台阶3，上方平台和前方硬铺装为0；草地中踏石、本轮未标植被等仍忽略。",
      "N06D11":"近处可见梯段，包含较宽踏面；自身鞋腿/包及不确定边缘255，不充作路人，也不把踏面标平地。",
    }
    crops = {"N06D01":(640,235,785,435),"N06D06":(890,140,1015,290),
             "N06D07":(320,237,945,350),"N06D11":(0,475,1100,720)}
    checks,items,cards = [],[],[]
    for ident in chosen:
        source = next(x for x in candidates["items"] if x["id"]==ident)
        image = Image.open(ROOT/source["image"]).convert("RGB")
        assert sha(ROOT/source["image"]) == source["image_sha256"]
        regions = geometry[ident]
        risk = []
        if ident in ("N06D01","N06D06"):
            pts = [[655,337],[776,337],[776,430],[655,430]] if ident=="N06D01" else [[900,224],[1003,224],[1003,287],[900,287]]
            risk.append({"id":"chair_support","risk_type":"thin_support","expected_class_id":10,"points":pts})
        else:
            risk.append({"id":"stair_flight","risk_type":"stair_flight","expected_class_id":3,"points":regions[0]["points"]})
        annotation = {"id":ident,"image":source["image"],"mask":str((DATA/f"{ident}.png").relative_to(ROOT)),
            "coordinate_system":"pixel_xy_on_reference_png","regions":regions,"risk_attributes":risk,
            "human_review":{"status":"pending","source":None},"is_human_ground_truth":False,"training_allowed":False,
            "role":"new_development_draft","scope":notes[ident],"source":source,
            "overlap_priority":"last visible layer wins; unmarked255; holes preserve lower layer"}
        save(DATA/f"{ident}.json",annotation)
        mask = render(regions,image.size)
        Image.fromarray(mask).save(DATA/f"{ident}.png")
        item = {"id":ident,"image":source["image"],"mask":annotation["mask"],"annotation":str((DATA/f"{ident}.json").relative_to(ROOT)),
                "source_video":source["source_video"],"source_sha256":source["source_sha256"],
                "capture_batch":source["capture_batch"],"complete_capture_group":source["complete_capture_group"],
                "site_relation":"same_site_new_batch","split":"new_development","human_review":"pending","training_allowed":False}
        item["binding"]={k:sha(ROOT/item[k]) for k in ("image","mask","annotation")}
        items.append(item)
        colors=np.full((*mask.shape,3),145,np.uint8)
        for c,color in COLORS.items(): colors[mask==c]=color
        valid=mask!=255
        overlay=np.asarray(image).copy();overlay[valid]=(overlay[valid]*.5+colors[valid]*.5).astype(np.uint8)
        over=Image.fromarray(overlay)
        strip=Image.new("RGB",(image.width*3,image.height))
        for n,img in enumerate((image,over,Image.fromarray(colors))):strip.paste(img,(n*image.width,0))
        strip.save(OUT/f"{ident}_strip.png")
        box=crops[ident]; detail=Image.new("RGB",((box[2]-box[0])*2,box[3]-box[1]))
        detail.paste(image.crop(box));detail.paste(over.crop(box),(box[2]-box[0],0))
        if detail.width<1000:
            detail=detail.resize((detail.width*4,detail.height*4),Image.Resampling.NEAREST)
        detail.save(OUT/f"{ident}_detail.png")
        _,target,tx=pair(item)
        Image.fromarray(target).save(OUT/f"{ident}_960_mask.png")
        view=np.asarray(image.resize((960,540),Image.Resampling.BILINEAR)).copy()
        scaled=cv2.resize(overlay,(960,540),interpolation=cv2.INTER_LINEAR)
        Image.fromarray(scaled).save(OUT/f"{ident}_960_overlay.png")
        assert np.array_equal(np.asarray(Image.open(DATA/f"{ident}.png")),render(regions,image.size))
        assert set(np.unique(mask)) <= set(range(13))|{255}
        checks.append({"id":ident,"image_mask_wh":list(image.size),"mask_mode":"L","dtype":"uint8",
            "canonical_repaint_exact":True,"ids":np.unique(mask).tolist(),"transform":tx,
            "input_class_pixels":{str(c):int((target==c).sum()) for c in np.unique(target)},"valid_pixels":int(valid.sum()),
            "human_review":"pending","training_allowed":False})
        cards.append(f'<section><h2>{ident}</h2><p>{html.escape(notes[ident])}</p><p>助手草稿，待真人复核；'
            f'<a href="../../{item["annotation"]}">可编辑JSON</a> · <a href="../../{item["mask"]}">单通道PNG</a></p>'
            f'<p>原图／标签叠加／类别图：</p><img src="{ident}_strip.png">'
            f'<details open><summary>关键部位原图／标签放大</summary><img src="{ident}_detail.png"></details>'
            f'<details><summary>960完整视场预览（训练/评测张量另上下补2像素）</summary><img src="{ident}_960_overlay.png"></details></section>')
    save(DATA/"draft_manifest.json",{"items":items,"human_approved":0,"training_allowed":False,
        "use":"new_development_only_after_human_approval","note":"素材加入授权不是新标签批准；同组不转训练"})
    save(OUT/"technical_checks.json",{"items":checks,"new_semantic_model_forwards":0,"training_steps":0,
        "annotation_tool_calls":3,"human_approved":0})
    (OUT/"review.html").write_text('<!doctype html><meta charset="utf-8"><title>11月6日新开发首4图标注</title>'
      '<style>body{font:17px/1.6 system-ui;max-width:1500px;margin:24px auto;background:#f2f5f8;color:#172033}section{background:white;padding:20px;margin:20px 0}img{max-width:100%}</style>'
      '<h1>新开发首4图草稿：只复核本页，原53张不重审</h1><p>黄0硬铺装候选；棕2自然地面；橙3台阶；蓝5静态实体；紫10椅子；赭11纸箱；灰255未标。'
      '灰色不当背景或可走，整页不提供距离/通行结论。来源为同场地新批次，批准后只评测，不直接训练。</p>'
      '<p>工具的纸箱框曾误选椅背/扶手，颜色提案也漏掉白标签，已改为目视纸箱轮廓并恢复遮挡扶手，仍需看箱边和交叉部件。'
      '纸箱取可见部件，椅脚取可见轮廓；其余植被/建筑等本轮未标，不称整图真值。</p>' + ''.join(cards),encoding="utf-8")
    print({"drafts":4,"approved":0,"semantic_forwards":0,"training_steps":0})


if __name__=="__main__":main()

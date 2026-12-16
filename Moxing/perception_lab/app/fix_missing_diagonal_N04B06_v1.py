"""补用户箭头指出的第一根细斜杆；仅修订B06并保留旧版与待审状态。"""

import copy
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from annotation_pilot_v1 import rasterize, region_mask
from revise_phone_batch2_feedback_v1 import ROOT, DATA, OUT, region, read, save, sha, refresh
import revise_phone_batch2_feedback_v1 as render_helper
from semantic13_expansion_v1 import panel

REVISION = "r3-missing-first-diagonal-20261104"
REGION_ID = "rail_under_handrail_first_diagonal"

# 按原图可见杆件边缘分段描画；最上端接入既有立柱，不延伸到窗外。
LEFT_EDGE = [
    [109,904],[128,880],[150,850],[180,800],[212,750],[249,700],
    [282,650],[315,600],[348,550],[381,500],[414,450],[446,400],
    [480,350],[515,300],[548,250],[585,200],[617,150],[650,100],
    [680,50],[701,20],
]
RIGHT_EDGE = [
    [713,30],[699,50],[667,100],[636,150],[604,200],[569,250],
    [537,300],[502,350],[469,400],[437,450],[403,500],[368,550],
    [334,600],[301,650],[268,700],[234,750],[202,800],[168,850],
    [148,880],[132,904],[123,920],[110,917],
]

# 这些点由原图独立查看后选定，不从导出的掩膜反推。
SPINE_PROBES = [[689,50],[658,100],[626,150],[595,200],[558,250],[525,300],
                [490,350],[457,400],[425,450],[391,500],[357,550],[324,600],
                [291,650],[258,700],[222,750],[190,800],[158,850],[137,880]]
GAP_PROBES = [[225,700],[290,700],[125,850],[190,850]]
DIAGONAL_INVENTORY = [REGION_ID,"rail_diagonal_bar_1","rail_diagonal_bar_2","rail_diagonal_bar_3"]


def main():
    archive = OUT / "arrow_feedback_20261104"
    if archive.exists():
        raise FileExistsError("本次箭头修订已记录，不自动覆盖")
    manifest = read(DATA / "manifest.json")
    item = next(x for x in manifest["items"] if x["id"] == "N04B06")
    path = ROOT / item["annotation"]
    annotation = read(path)
    assert annotation["human_review"]["status"] == "pending"
    assert sha(path) == item["annotation_sha256"]
    assert sha(ROOT / item["mask"]) == item["mask_sha256"]
    assert REGION_ID not in [x["id"] for x in annotation["regions"]]
    untouched = {x["id"]: {k: sha(ROOT / x[k]) for k in ["annotation","mask"]}
                 for x in manifest["items"] if x["id"] != "N04B06"}
    archive.mkdir()
    screenshot = Path(r"C:/Users/Amy/AppData/Local/Temp/codex-clipboard-619076e6-eb26-43ce-b190-d4f51a286b9b.png")
    shutil.copy2(screenshot, archive / "user_arrow.png")
    assert sha(screenshot) == sha(archive / "user_arrow.png")
    shutil.copy2(path, archive / "N04B06_before.json")
    shutil.copy2(ROOT / item["mask"], archive / "N04B06_before_mask.png")
    shutil.copy2(OUT / "N04B06_overlay.jpg", archive / "N04B06_before_overlay.jpg")
    old_mask = np.asarray(Image.open(ROOT / item["mask"])).copy()
    work = Image.open(ROOT / item["working_image"]).convert("RGB")
    rod = region(REGION_ID, 5, LEFT_EDGE + RIGHT_EDGE, work.size,
                 "用户箭头指出：粗扶手下第一根细斜杆。沿原图分段描边，只补可见杆面，不填相邻孔洞。")
    # 后写的立柱/支撑继续占有交接处；所有可见金属杆件的语义仍为5。
    insertion = next(i for i, x in enumerate(annotation["regions"]) if x["id"] == "rail_near_post")
    annotation["regions"].insert(insertion, rod)
    risk = next(x for x in annotation["risk_regions"] if x["id"] == "left_rail_visible_parts")
    risk["region_ids"].append(REGION_ID)
    annotation["annotation_revision"] = REVISION
    annotation["revision_origin"] = "user_feedback_revision"
    annotation.setdefault("feedback_history", []).append(copy.deepcopy(annotation.get("user_feedback", {})))
    annotation["user_feedback"] = {
        "statement": "红色箭头这部分没有进行标注", "prior_reply": "仍有位置需要修改",
        "addressed_in": REVISION, "requires_rereview": True, "decision": "needs_revision_not_approval",
    }
    annotation["rail_physical_inventory"] = {
        "first_to_fourth_fine_diagonals": DIAGONAL_INVENTORY,
        "first_diagonal_visible_spine_probes_xy": SPINE_PROBES,
        "adjacent_gap_probes_xy": GAP_PROBES,
        "scope": "助手对照原图盘点；非真人标注批准或真实净空验证",
    }
    annotation["review_questions"] = ["请核粗扶手下第一根细斜杆是否完整覆盖且未吞并两侧空隙；本次仅改B06。"]
    annotation["human_review"] = {"status": "pending", "reviewer": None}
    annotation["is_human_ground_truth"] = False
    annotation["training_allowed"] = False
    candidate = rasterize(annotation, work.size)
    # 该杆位于此前忽略区及金属交接处，不允许顺手改动已有有效类别。
    assert np.array_equal(candidate[old_mask != 255], old_mask[old_mask != 255])
    assert all(candidate[y,x] == 5 for x,y in SPINE_PROBES)
    assert all(candidate[y,x] != 5 for x,y in GAP_PROBES)
    schema = read(DATA / "label_schema.json")
    lut = np.full((256,3),145,np.uint8)
    for row in schema["classes"]:
        lut[row["id"]] = row["rgb"]
    render_helper.REV = REVISION
    mask, technical_row = refresh("N04B06", annotation, item, lut)
    assert np.array_equal(candidate, mask)
    save(DATA / "manifest.json", manifest)
    technical = read(OUT / "technical_checks.json")
    technical["rows"] = [technical_row if x["id"] == "N04B06" else x for x in technical["rows"]]
    save(OUT / "technical_checks.json", technical)
    panel([work,Image.open(archive / "N04B06_before_overlay.jpg"),Image.open(OUT / "N04B06_overlay.jpg")],
          ["N04B06原图","箭头反馈前","补齐第一根细斜杆：待审"],OUT / "N04B06_arrow_before_after.jpg",270)
    crop = (70,20,760,960)
    panel([work.crop(crop),Image.open(archive / "N04B06_before_overlay.jpg").crop(crop),
           Image.open(OUT / "N04B06_overlay.jpg").crop(crop)],
          ["第一根细斜杆原图","上版：此杆漏标","本版：补标后"],OUT / "N04B06_missing_bar_detail.jpg",650)
    owner=np.full(mask.shape,-1,np.int16)
    for i,entry in enumerate(annotation["regions"]):
        owner[region_mask(entry,work.size)]=i
    inventory=[]
    for ident in DIAGONAL_INVENTORY:
        index=next(i for i,x in enumerate(annotation["regions"]) if x["id"]==ident)
        visible=((owner==index)&(mask==5)).astype(np.uint8)
        small=cv2.resize(visible,(960,540),interpolation=cv2.INTER_NEAREST)
        assert visible.any() and small.any()
        inventory.append({"id":ident,"working_visible_pixels":int(visible.sum()),"input960_visible_pixels":int(small.sum())})
    for x in manifest["items"]:
        if x["id"] in untouched:
            assert all(sha(ROOT/x[k])==untouched[x["id"]][k] for k in ["annotation","mask"])
    record={"passed":True,"user_statement":"红色箭头这部分没有进行标注","revision":REVISION,
            "changed_ids":["N04B06"],"other5_unchanged":untouched,"new_region_id":REGION_ID,
            "new_static_pixels":int(((old_mask==255)&(mask==5)).sum()),"old_valid_class_pixels_unchanged":True,
            "visible_spine_probes":[{"xy":[x,y],"before":int(old_mask[y,x]),"after":int(mask[y,x])} for x,y in SPINE_PROBES],
            "gap_probes":[{"xy":[x,y],"before":int(old_mask[y,x]),"after":int(mask[y,x])} for x,y in GAP_PROBES],
            "four_fine_diagonals":inventory,"all6_review_status":"pending","training_updates":0,
            "before_annotation_sha256":sha(archive/'N04B06_before.json'),
            "after_annotation_sha256":item['annotation_sha256'],"after_mask_sha256":item['mask_sha256'],
            "script_sha256":sha(Path(__file__))}
    save(archive/'revision_checks.json',record)
    save(archive/'user_feedback.json',{"statement":"红色箭头这部分没有进行标注","prior_reply":"仍有位置需要修改",
         "source":"本聊天直接回复及红箭头截图","status":"needs_revision_not_approval","scope":"N04B06第一根细斜杆"})
    page=OUT/'review_N04B06_r3.html'
    page.write_text("""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>B06第一根细斜杆修订</title><style>body{max-width:1450px;margin:24px auto;padding:0 18px;font:17px/1.7 system-ui;background:#f3f6f9;color:#172033}img{max-width:100%}.note{padding:16px;background:#fff0cc}</style><h1>N04B06：补粗扶手下第一根细斜杆</h1><p class='note'>用户指出的漏标已补为蓝色静态实体5。原图共有四根细斜杆，前版只为下面三根建立标签；现逐根核对。仍是助手修订草稿，本批6张尚未获得批准。其他5张与原32张不要求因本次修订重复修改。</p><img src='N04B06_arrow_before_after.jpg'><h2>原图／上版／本版放大</h2><img src='N04B06_missing_bar_detail.jpg'><details><summary>960输入</summary><img src='N04B06_input960.jpg'></details><p><a href='arrow_feedback_20261104/revision_checks.json'>四杆与空隙检查</a> · <a href='review.html'>返回本批6张</a></p></html>""",encoding='utf-8')
    for name in ['review.html','review_B05_B06_r2.html']:
        p=OUT/name;text=p.read_text(encoding='utf-8')
        text=text.replace('<h1>',"<p class='note'>最新：B06另补箭头指出的第一根细斜杆，仍待复核。<a href='review_N04B06_r3.html'>打开本次杆件修订</a></p><h1>",1)
        p.write_text(text,encoding='utf-8')
    print(json.dumps({"revised":"N04B06","new_static_pixels":record['new_static_pixels'],
                      "four_fine_diagonals":inventory,"other5_unchanged":True,"human_review":"pending"},ensure_ascii=False))


if __name__ == "__main__":
    main()

"""只修C17右两腿与C18/C19可见支撑；保留真实地面孔隙。"""
import copy
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

import campus_annotation_batch3_v1 as core
from campus_annotation_batch4_v1 import SETTINGS
from campus_annotation_local_v1 import refresh

ROOT=core.ROOT;DATA=SETTINGS["DATA"];OUT=SETTINGS["OUT"]
read,write,sha=core.read,core.write,core.sha


def norm(points):return [[round(x/1079*1000,6),round(y/1919*1000,6)] for x,y in points]


def main():
    if (OUT/"C17_C18_C19支撑局部修订.json").exists():raise FileExistsError("本次局部修订已完成")
    originals={}
    for sid in ("C17","C18","C19"):
        revisions=list((DATA/"annotations/revisions").glob(sid+"_before_support_fix_*.json"))
        originals[sid]=read(revisions[0] if revisions else DATA/"annotations"/(sid+".json"))
    protected={}
    for d in [ROOT/"data/campus_annotation_pilot_v1"]+list((ROOT/"data").glob("campus_annotation_batch*_v1")):
        for p in list((d/"annotations").glob("C*.json"))+list((d/"masks").glob("C*.png")):
            if p.stem not in {"C17","C18","C19"}:protected[str(p.relative_to(ROOT))]=sha(p)
    hist=OUT/"revisions/c17_c18_c19_supports";hist.mkdir(parents=True,exist_ok=True)
    for p in (OUT/"technical_checks.json",OUT/"checks.json",OUT/"技术检查报告.md",OUT/"source_manifest.json"):
        if not (hist/p.name).exists():shutil.copyfile(p,hist/p.name)
    for sid in originals:
        path=DATA/"annotations"/(sid+".json");prior=DATA/"annotations/revisions"/(sid+"_before_support_fix_"+sha(path)[:12]+".json")
        prior.parent.mkdir(exist_ok=True)
        if not list(prior.parent.glob(sid+"_before_support_fix_*.json")):shutil.copyfile(path,prior)
        for p in (OUT/"details").glob(sid+"*.jpg"):
            if not (hist/p.name).exists():shutil.copyfile(p,hist/p.name)
    a=copy.deepcopy(originals["C17"])
    for r in a["regions"]:
        if r["id"]=="small_right_front_leg":r.update(points=norm([(773,1130),(779,1130),(778,1245),(774,1247)]),note="本帧右前腿移到实际较左的可见细腿，保留与后腿间地面")
        if r["id"]=="small_right_rear_leg":r.update(points=norm([(784,1075),(790,1075),(790,1208),(784,1210)]),note="本帧右后腿单独轮廓，不与前腿并为粗杆")
    risk=next(r for r in a["risk_regions"] if r["id"]=="small_legs")
    risk["width_probes"].append(norm([(773,1190),(779,1190)]))
    write(DATA/"annotations/C17.json",a)
    a=copy.deepcopy(originals["C18"])
    replacements={"right_chair_leg_1":[(669,1006),(674,1006),(672,1119),(668,1118)],
                  "right_chair_leg_3":[(682,944),(686,944),(684,1080),(680,1084)]}
    for r in a["regions"]:
        if r["id"] in replacements:r.update(points=norm(replacements[r["id"]]),note="按本帧分开右椅前/后支撑，不填两杆间地面")
    additions={
        "left_chair_arm_visible_support":[(430,910),(437,911),(425,958),(417,958)],
        "left_chair_back_seat_support":[(394,901),(401,906),(422,942),(427,960),(420,964),(414,944)],
        "left_chair_left_connection":[(303,927),(311,928),(316,970),(309,975),(304,953)],
        "middle_chair_arm_visible_support":[(632,924),(638,926),(625,967),(619,971),(619,960)],
        "middle_chair_left_connection":[(487,934),(493,934),(507,986),(501,990)],
        "middle_chair_back_seat_support":[(596,906),(603,908),(623,957),(626,974),(618,975),(611,951)],
        "right_chair_front_visible_support":[(669,927),(674,927),(674,1107),(672,1119),(668,1118)],
        "right_chair_rear_visible_support":[(682,925),(686,925),(684,1080),(680,1084)]}
    for key,points in additions.items():a["regions"].append({"id":key,"class_id":5,"shape_type":"polygon","points":norm(points),
        "note":"只补本帧可见黑色支撑；保留真实地面孔隙，不使用整椅框","review_status":"pending"})
    next(r for r in a["risk_regions"] if r["id"]=="three_chairs_layout")["region_ids"]+=list(additions)
    write(DATA/"annotations/C18.json",a)
    a=copy.deepcopy(originals["C19"])
    c19={"left_rear_arm_visible_connector":[(332,869),(339,870),(329,938),(323,941)],
         "middle_rear_arm_visible_connector":[(398,873),(405,871),(419,951),(413,958),(409,928)]}
    for key,points in c19.items():a["regions"].append({"id":key,"class_id":5,"shape_type":"polygon","points":norm(points),
        "note":"依据本帧扶手下方可见连接杆补描，间隙仍为地面，不填扶手bbox","review_status":"pending"})
    next(r for r in a["risk_regions"] if r["id"]=="rear_and_side_views")["region_ids"]+=list(c19)
    write(DATA/"annotations/C19.json",a)
    rows=[]
    for sid in originals:rows.append(refresh(DATA,OUT,sid))
    anchor_map={"C17":[(775,1160),(775,1200),(786,1200)],"C18":[(422,940),(623,950),(672,940),(684,940)],
                "C19":[(334,884),(331,900),(407,900),(408,916)]}
    anchors=[]
    for sid,coords in anchor_map.items():
        mask=np.asarray(Image.open(DATA/"masks"/(sid+".png")))
        for x,y in coords:
            anchors.append({"id":sid,"working_xy":[x,y],"expected_id":5,"actual_id":int(mask[y,x]),"scope":"可见杆件内部定位，不是只改此像素"})
    assert all(x["actual_id"]==5 for x in anchors)
    # 两根右侧腿之间仍保留可见地面，不以加粗/包围框满足锚点。
    mask=np.asarray(Image.open(DATA/"masks/C17.png"));gap=int(mask[1190,783]);assert gap==0
    assert all(sha(ROOT/p)==v for p,v in protected.items())
    progress_path=ROOT/"data/xiamen_capture_v1/annotation_progress.json";p=read(progress_path)
    for sid in originals:next(x for x in p["items"] if x["sample_id"]==sid)["annotation_sha256"]=sha(DATA/"annotations"/(sid+".json"))
    write(progress_path,p)
    checks=read(OUT/"technical_checks.json");manifest=read(DATA/"manifest.json");anns={x["id"]:read(DATA/"annotations"/(x["id"]+".json")) for x in manifest["items"]}
    previous={k:getattr(core,k) for k in SETTINGS}
    try:
        for k,v in SETTINGS.items():setattr(core,k,v)
        core.write_review(manifest,anns,checks["samples"]);core.report(checks["samples"],checks["risk_visibility"])
    finally:
        for k,v in previous.items():setattr(core,k,v)
    changes={}
    for sid in originals:
        old=originals[sid];new=anns[sid];old_by={r["id"]:r for r in old["regions"]}
        changes[sid]={"changed_existing_regions":[r["id"] for r in new["regions"] if r["id"] in old_by and r!=old_by[r["id"]]],
            "added_regions":[r["id"] for r in new["regions"] if r["id"] not in old_by],
            "canonical_sha256":sha(DATA/"annotations"/(sid+".json")),"mask_sha256":sha(DATA/"masks"/(sid+".png"))}
    record={"changes":changes,"anchors":anchors,"C17_gap_783_1190":gap,"other_samples_unchanged":True,"protected":protected,
        "human_review_status":"pending","model_forward_calls":0,"training_steps_added":0,"source_viewing":"实际view各自源PNG局部和20px网格；未跨帧迁移"}
    write(OUT/"C17_C18_C19支撑局部修订.json",record)
    checks["authorized_local_revisions"]={"C13_prior_batch":"见batch3/C13局部修订.json；本批成功重建保护基准在C13修正后读取，首次失败partial检查已留revisions", "C17_C18_C19":"C17_C18_C19支撑局部修订.json"}
    write(OUT/"technical_checks.json",checks)
    for source in (Path(__file__),ROOT/"app/campus_annotation_local_v1.py"):
        target=OUT/"sources"/(source.stem+"_"+sha(source)[:16]+".py");shutil.copyfile(source,target)
    source=read(OUT/"source_manifest.json");source["local_support_revision"]={"record":"C17_C18_C19支撑局部修订.json","source_sha256":sha(Path(__file__))};write(OUT/"source_manifest.json",source)
    write(OUT/"artifact_manifest.json",[{"path":str(x.relative_to(ROOT)),"sha256":sha(x),"bytes":x.stat().st_size} for x in list(OUT.rglob("*"))+list(DATA.rglob("*")) if x.is_file() and x.name!="artifact_manifest.json"])
    print(json.dumps({"corrected":list(originals),"anchors_pass":True,"gap_remains_floor":True,"others_unchanged":True},ensure_ascii=False))


if __name__=="__main__":main()

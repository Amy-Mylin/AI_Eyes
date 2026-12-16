"""C13局部纠错：真实圆管外轮廓和稀疏叶建筑混合区，单样本复用渲染检查。"""
import copy
import json
import shutil
import tempfile
from pathlib import Path

import campus_annotation_batch2_v1 as base
import campus_annotation_batch3_v1 as batch
from seed_campus_annotation_batch2_v1 import norm

ROOT=batch.ROOT
DATA=ROOT/"data/campus_annotation_batch3_v1"
OUT=ROOT/"results/campus_annotation_batch3_v1"
read,write,sha=batch.read,batch.write,batch.sha


def raw_norm(points):
    return [[round(x/1079*1000,6),round(y/1919*1000,6)] for x,y in points]


def band(centers,widths):
    # 采样点经源图/坐标条目视核对；手工给定整条外轮廓，不按颜色阈值生成mask。
    return raw_norm([(x,y-w/2) for (x,y),w in zip(centers,widths)]+[(x,y+w/2) for (x,y),w in reversed(list(zip(centers,widths)))])


def main():
    path=DATA/"annotations/C13.json"
    existing=list((DATA/"annotations/revisions").glob("C13_before_rail_foliage_fix_*.json"))
    if existing:
        if (OUT/"C13局部修订.json").exists():raise FileExistsError("本次局部修订已完成，不重复")
        prior=existing[0];before=read(prior);old_sha=sha(prior)
    else:
        before=read(path);old_sha=sha(path)
        prior=DATA/"annotations/revisions"/("C13_before_rail_foliage_fix_"+old_sha[:12]+".json");prior.parent.mkdir(exist_ok=True);shutil.copyfile(path,prior)
    history=OUT/"revisions"/("c13_rails_and_sparse_foliage_"+old_sha[:12]);history.mkdir(parents=True,exist_ok=True)
    for p in (OUT/"technical_checks.json",OUT/"checks.json",OUT/"risk_visibility.json",OUT/"risk_visibility_owner_checked.json",OUT/"ignore_regions.json",OUT/"技术检查报告.md",OUT/"source_manifest.json",
              OUT/"details/C13_natural_soil_visible.jpg",OUT/"details/C13_grass_visible.jpg",OUT/"overlays/C13.jpg"):
        if not (history/p.name).exists():shutil.copyfile(p,history/p.name)
    protected={}
    for folder in [ROOT/"data/campus_annotation_pilot_v1"]+list((ROOT/"data").glob("campus_annotation_batch*_v1")):
        for p in list((folder/"annotations").glob("C*.json"))+list((folder/"masks").glob("C*.png")):
            if p.stem!="C13":protected[str(p.relative_to(ROOT))]=sha(p)
    ann=copy.deepcopy(before)
    contours={
        "rail_bar_2":raw_norm([(0,916),(200,1000),(400,1081),(700,1211),(800,1254),(900,1297),(1079,1373),
                              (1079,1469),(900,1387),(800,1336),(700,1290),(400,1148),(200,1054),(0,952)]),
        "rail_bar_3":band([(0,976),(200,1086),(400,1202),(700,1366),(800,1425),(900,1478),(1079,1574)],[20,24,26,30,32,34,36]),
        "rail_bar_4":band([(0,1037),(200,1164),(400,1300),(700,1506),(800,1568),(900,1631),(1079,1751)],[22,24,26,32,34,34,38]),
        "rail_bar_5":band([(0,1082),(200,1237),(400,1398),(700,1630),(800,1710),(900,1788),(1066,1919)],[20,22,26,36,36,38,40]),
        "rail_bar_6":band([(0,1130),(200,1310),(400,1493),(700,1762),(800,1848),(878,1919)],[20,22,28,38,40,42]),
    }
    # 图像底边截断外轮廓，不能把规范坐标写到范围外。
    for key,points in contours.items():
        contours[key]=[[min(1000,max(0,x)),min(1000,max(0,y))] for x,y in points]
    new_regions=[]
    for r in ann["regions"]:
        if r["id"] in contours:
            r["points"]=contours[r["id"]];r["note"]="按本帧真实圆管的斜率/变宽外轮廓局部修正，不把旁侧草土标5"
        if r["id"]=="left_tree_dense_patch":
            r.update(class_id=255,ignore_reason="sparse_foliage_architecture_mixture_untraced",
                     note="原整块冠层包含叶间可见建筑孔隙，本次收回ignore；仅后写小片可靠密集叶保留8")
            new_regions += [r,{"id":"left_reliable_dense_leaves","class_id":8,"shape_type":"polygon",
                "points":norm([(0,183),(18,183),(27,194),(26,215),(18,227),(0,229)]),"note":"只取本帧可确认密集叶区，不精修整树冠","review_status":"pending"}]
        else:new_regions.append(r)
    ann["regions"]=new_regions
    assert ann["human_review"]["status"]=="pending" and ann["risk_regions"]==before["risk_regions"]
    write(path,ann)
    manifest=read(DATA/"manifest.json");item=next(x for x in manifest["items"] if x["id"]=="C13")
    with tempfile.TemporaryDirectory(prefix="_c13_local_render_",dir=OUT) as temp:
        temp=Path(temp);td=temp/"data";to=temp/"results";(td/"annotations").mkdir(parents=True);to.mkdir()
        shutil.copyfile(path,td/"annotations/C13.json");shutil.copyfile(DATA/"label_schema_draft.json",td/"label_schema_draft.json")
        write(td/"manifest.json",{**manifest,"items":[item]})
        keys=("DATA","OUT","IDS","SELECTION","protected_first_four","update_progress","write_review","report")
        previous={k:getattr(base,k) for k in keys}
        try:
            base.DATA,base.OUT,base.IDS,base.SELECTION=td,to,("C13",),{"C13":item["candidate_id"]}
            base.protected_first_four=lambda:protected
            base.update_progress=lambda m:None
            base.write_review=lambda m,a,r:(to/"review.html").write_text('<html lang="zh">C13局部检查暂存</html>',encoding="utf-8")
            base.report=lambda rows,visibility:None
            base.render()
        finally:
            for k,v in previous.items():setattr(base,k,v)
        local=read(to/"technical_checks.json");row=local["samples"][0]
        shutil.copyfile(td/"masks/C13.png",DATA/"masks/C13.png");shutil.copyfile(td/"labelme_exports/C13.json",DATA/"labelme_exports/C13.json")
        for folder in ("overlays","details","network_inputs","input_visibility"):
            for p in (to/folder).rglob("C13*"):
                target=OUT/p.relative_to(to);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        checks=read(OUT/"technical_checks.json");checks["samples"]=[row if x["id"]=="C13" else x for x in checks["samples"]]
        checks["risk_visibility"]=[x for x in checks["risk_visibility"] if x["sample_id"]!="C13"]+local["risk_visibility"]
        checks["c13_authorized_local_revision"]={"before_annotation_sha256":old_sha,"after_annotation_sha256":sha(path),"prior":str(prior.relative_to(ROOT))}
        write(OUT/"technical_checks.json",checks)
        for filename,key in (("risk_visibility_owner_checked.json","sample_id"),("risk_visibility.json","sample_id"),("ignore_regions.json","sample_id")):
            old=read(OUT/filename);new=read(to/filename);write(OUT/filename,[x for x in old if x[key]!="C13"]+new)
        basic=read(OUT/"checks.json");new_basic=read(to/"checks.json")["samples"][0];basic["samples"]=[new_basic if x["id"]=="C13" else x for x in basic["samples"]];write(OUT/"checks.json",basic)
    from PIL import Image
    import numpy as np
    mask=np.asarray(Image.open(DATA/"masks/C13.png"))
    anchors=[{"working_xy":[x,y],"expected_id":5,"actual_id":int(mask[y,x]),"note":"源图圆管内部目视定位点，不代替整条外轮廓"} for x,y in ((900,1470),(900,1630),(800,1418),(800,1706))]
    assert all(x["actual_id"]==5 for x in anchors)
    assert all(sha(ROOT/p)==v for p,v in protected.items())
    progress_path=ROOT/"data/xiamen_capture_v1/annotation_progress.json";progress=read(progress_path)
    next(x for x in progress["items"] if x["sample_id"]=="C13")["annotation_sha256"]=sha(path);write(progress_path,progress)
    annotations={x["id"]:read(DATA/"annotations"/(x["id"]+".json")) for x in manifest["items"]}
    batch.write_review(manifest,annotations,checks["samples"]);batch.report(checks["samples"],checks["risk_visibility"])
    patch_record={"sample_id":"C13","before_annotation_sha256":old_sha,"after_annotation_sha256":sha(path),"mask_sha256":sha(DATA/"masks/C13.png"),
        "revision_before":str(prior.relative_to(ROOT)),"changed_regions":[*contours,"left_tree_dense_patch"],"added_region":"left_reliable_dense_leaves",
        "risk_regions_unchanged":True,"source_method":"实际回看源图/50px网格/原色纵条；原PNG颜色采样仅辅助目视定位，未用阈值自动生成mask",
        "source_anchors":anchors,"other_canonical_masks_unchanged":True,"protected":protected,
        "human_review_status":"pending","model_forward_calls":0,"training_steps_added":0,"local_render_checks":row}
    write(OUT/"C13局部修订.json",patch_record)
    report=OUT/"技术检查报告.md";report.write_text(report.read_text(encoding="utf-8")+"\nC13已局部修正rail_bar_2–6整条变宽外轮廓，并将左侧稀疏叶/建筑混合块收回255，仅保留可靠密叶小区8；原JSON/局部保留revisions。4个源图圆管内部定位点均回5，不是仅改定位像素；其他C11/C12/C14不变。详见C13局部修订.json。\n",encoding="utf-8")
    source=OUT/"sources"/(Path(__file__).stem+"_"+sha(Path(__file__))[:16]+".py");shutil.copyfile(Path(__file__),source)
    m=read(OUT/"source_manifest.json");m["C13_local_revision"]={"source":str(source.relative_to(ROOT)),"sha256":sha(source),"prior":str(prior.relative_to(ROOT))};write(OUT/"source_manifest.json",m)
    write(OUT/"artifact_manifest.json",[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size} for p in list(OUT.rglob("*"))+list(DATA.rglob("*")) if p.is_file() and p.name!="artifact_manifest.json"])
    print(json.dumps({"C13_local_revision":True,"anchors":anchors,"other_samples_unchanged":True,"model_forward_calls":0},ensure_ascii=False))


if __name__=="__main__":main()

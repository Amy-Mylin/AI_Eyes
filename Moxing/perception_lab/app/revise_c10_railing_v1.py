"""只修订C10当前栏杆组并局部重建派生物；其他5张与首4批准均只读。"""
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import annotation_pilot_v1 as common
import campus_annotation_batch2_v1 as batch
from campus_annotation_pilot_v1 import padded_pair, check_nested_coordinates
from semantic10_metrics_v1 import rasterize_owner

ROOT, DATA, OUT = batch.ROOT, batch.DATA, batch.OUT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def norm(points):
    # 本次直接按1080×1920未增强源图像素中心重描，不从旧错误线条平移。
    return [[round(float(x)/1079*1000,6),round(float(y)/1919*1000,6)] for x,y in points]


def strip(a,b,width):
    a,b=np.array(a,float),np.array(b,float)
    d=b-a
    off=np.array([-d[1],d[0]])/np.linalg.norm(d)*width/2
    return norm([a+off,b+off,b-off,a-off])


def main():
    manifest, annotations = batch.validate()
    path = DATA/"annotations/C10.json"
    old_hash = sha(path)
    history = OUT/"revisions"/("c10_railing_fix_"+old_hash[:12])
    if history.exists():
        raise FileExistsError("已有局部修订记录，不重复覆盖")
    history.mkdir(parents=True)
    previous = DATA/"annotations/revisions"/("C10_before_railing_fix_"+old_hash[:12]+".json")
    previous.parent.mkdir(exist_ok=True)
    shutil.copyfile(path,previous)
    protected = batch.protected_first_four()
    other_paths=[]
    for sid in batch.IDS[:-1]:
        other_paths += [DATA/"annotations"/(sid+".json"),DATA/"masks"/(sid+".png"),OUT/"overlays"/(sid+".jpg")]
    other_hashes={str(p.relative_to(ROOT)):sha(p) for p in other_paths}
    for source in (OUT/"technical_checks.json",OUT/"checks.json",OUT/"risk_visibility.json",OUT/"risk_visibility_owner_checked.json",
                   OUT/"ignore_regions.json",OUT/"技术检查报告.md",OUT/"review.html",OUT/"details/C10_right_railing.jpg",
                   OUT/"overlays/C10.jpg",ROOT/"data/xiamen_capture_v1/annotation_progress.json"):
        shutil.copyfile(source,history/source.name)
    ann=annotations["C10"]
    before=copy.deepcopy(ann)
    replacements={
        "railing_1":norm([(824,752),(1016,792),(1018,798),(1013,802),(822,760)]),
        "railing_2":norm([(820,782),(1016,841),(1018,846),(1015,850),(818,791)]),
        "railing_3":strip((821,824),(1011,900),4.5),
        "railing_4":strip((822,862),(1010,954),4),
        "railing_5":norm([(855,765),(862,767),(861,1002),(865,1007),(860,1010),(851,1008),(854,1003)]),
        "railing_6":norm([(906,778),(914,780),(912,1050),(917,1054),(912,1058),(899,1056),(904,1051)]),
        "railing_7":norm([(965,791),(974,793),(970,1108),(976,1114),(969,1118),(956,1116),(961,1110)]),
    }
    for region in ann["regions"]:
        if region["id"] in replacements:
            region["points"]=replacements[region["id"]]
            region["note"]="本次按C10源图可见杆件局部重描；不延长到右侧暗背景或不可确认的末端"
    roi=next(r for r in ann["risk_regions"] if r["id"]=="right_railing")
    roi.update(points=norm([(810,746),(1024,746),(1024,1125),(810,1125)]),
               region_ids=["railing_"+str(i) for i in range(1,8)],width_probes=[norm([(902,1020),(913,1020)])],
               note="仅当前7个重描的可见部件；其他未逐根描出的下横杆/黑区保持原ignore，不作完整实例或高度判断")
    changed=[r["id"] for r,old in zip(ann["regions"],before["regions"]) if r!=old]
    assert changed==list(replacements)
    assert all(r==old for r,old in zip(ann["risk_regions"][1:],before["risk_regions"][1:]))
    write(path,ann)
    batch.validate()
    item=next(x for x in manifest["items"] if x["id"]=="C10")
    work=Image.open(ROOT/item["working_image"]).convert("RGB")
    mask,owners,owner_ids=rasterize_owner(ann,work.size)
    assert np.array_equal(mask,common.rasterize(ann,work.size))
    Image.fromarray(mask).save(DATA/"masks/C10.png")
    overlay=common.overlay(work,mask)
    panels=[common.annotate_panel(work,"C10 工作图"),common.annotate_panel(overlay,"助手草稿，待人工复核"),
            common.annotate_panel(common.colored(mask),"类别掩膜；灰色为ignore")]
    sheet=Image.new("RGB",(sum(p.width for p in panels),max(p.height for p in panels)),"white")
    x=0
    for panel in panels:
        sheet.paste(panel,(x,0));x+=panel.width
    sheet.save(OUT/"overlays/C10.jpg",quality=94)
    net=work.resize((540,960),Image.Resampling.BILINEAR)
    net_mask=Image.fromarray(mask).resize((540,960),Image.Resampling.NEAREST)
    net_mask.save(OUT/"network_inputs/C10_mask.png")
    # 只重建变化的right_railing crop；其他2个地面ROI的局部不重做。
    xs,ys=zip(*common.points(roi["points"],work.size))
    box=(max(0,min(xs)-20),max(0,min(ys)-20),min(1080,max(xs)+21),min(1920,max(ys)+21))
    small_box=(int(box[0]*.5),int(box[1]*.5),int(box[2]*.5)+1,int(box[3]*.5)+1)
    panels=[common.annotate_panel(work.crop(box),"C10源图局部",(520,420)),
            common.annotate_panel(overlay.crop(box),"局部修订草稿，仍待人审",(520,420)),
            common.annotate_panel(net.crop(small_box),"960输入局部放大（不增加细节）",(520,420))]
    sheet=Image.new("RGB",(1560,474),"white")
    for k,panel in enumerate(panels):sheet.paste(panel,(k*520,0))
    sheet.save(OUT/"details/C10_right_railing.jpg",quality=94)
    exported=read(DATA/"labelme_exports/C10.json")
    assert len(exported["shapes"])==len(ann["regions"])
    for shape,region in zip(exported["shapes"],ann["regions"]):
        shape["points"]=[list(p) for p in common.points(region["points"],work.size)]
        shape["description"]=region["id"]+" | "+region.get("note","")
    write(DATA/"labelme_exports/C10.json",exported)
    restored=Image.new("L",work.size,255);draw=ImageDraw.Draw(restored)
    for shape in exported["shapes"]:draw.polygon([tuple(p) for p in shape["points"]],fill=int(shape["label"]))
    assert np.array_equal(np.asarray(restored),mask)
    visibility=[];input_checks={}
    for name,valid,canvas in (("long960",(540,960),(544,960)),("fixed640x480",(270,480),(640,480))):
        rgb,label,pad=padded_pair(work,mask,valid,canvas)
        directory=OUT/"input_visibility"/name
        label.save(directory/"C10_mask.png")
        values=np.asarray(label)
        core=values[pad[1]:pad[1]+valid[1],pad[0]:pad[0]+valid[0]]
        assert np.array_equal(core,np.asarray(Image.fromarray(mask).resize(valid,Image.Resampling.NEAREST)))
        padding=np.ones(values.shape,bool);padding[pad[1]:pad[1]+valid[1],pad[0]:pad[0]+valid[0]]=False
        assert np.all(values[padding]==255)
        preview=Image.new("RGB",(1280,694),"white")
        for k,im in enumerate((rgb,common.overlay(rgb,values))):
            preview.paste(common.annotate_panel(im,"RGB预览（非模型输入实测）" if k==0 else "待人审标签可见性",(640,640)),(k*640,0))
        preview.save(directory/"C10_preview.png")
        input_checks[name]={"valid_wh":valid,"canvas_wh":canvas,"pad_left_top":pad,"rgb_resampling":"Pillow bilinear; visibility only",
            "mask_resampling":"nearest","mask_padding":255,"source_to_input":[[valid[0]/1080,0,pad[0]],[0,valid[1]/1920,pad[1]],[0,0,1]],
            "nearest_core_exact":True,"padding_255_pass":True}
        for risk in ann["risk_regions"]:
            selected=np.isin(owners,[owner_ids.index(k) for k in risk["region_ids"]])
            area=common.region_mask(risk,work.size)
            target=selected&area&np.isin(mask,risk["expected_class_ids"])&(mask!=255)
            count=int(target.sum());resized=np.asarray(Image.fromarray(target.astype(np.uint8)).resize(valid,Image.Resampling.NEAREST))
            assert count>0 and resized.any()
            visibility.append({"sample_id":"C10","id":risk["id"],"input":name,"working_target_pixels":count,
                "input_target_pixels":int(resized.sum()),"roi_ignore_pixels":int((area&(mask==255)).sum()),
                "target_definition":"final owner in region_ids AND ROI AND GT expected class AND valid",
                "human_review_status":"pending","instance_count":None,"miss_rate":None,"note":"草稿几何非真值；本次只局部重描，不评分"})
    checks=read(OUT/"technical_checks.json")
    row=next(r for r in checks["samples"] if r["id"]=="C10")
    before_row=copy.deepcopy(row)
    ignored=[{"region_id":r["id"],"final_ignore_pixels":int(((owners==i)&(mask==255)).sum()),
              "reason":r["ignore_reason"],"note":r["note"]} for i,r in enumerate(ann["regions"]) if r["class_id"]==255]
    row.update(annotation_sha256=sha(path),mask_sha256=sha(DATA/"masks/C10.png"),valid_pixels=int((mask!=255).sum()),
        ignore_pixels=int((mask==255).sum()),ignore_fraction=float((mask==255).mean()),ignore_reasons=ignored,
        nested_points_checked=check_nested_coordinates(ann),input_checks=input_checks)
    checks["risk_visibility"]=[v for v in checks["risk_visibility"] if v["sample_id"]!="C10"]+visibility
    write(OUT/"risk_visibility_owner_checked.json",checks["risk_visibility"])
    basic=read(OUT/"checks.json")
    basic_row=next(r for r in basic["samples"] if r["id"]=="C10")
    basic_row.update(ignore_fraction=row["ignore_fraction"],pixels_per_class={str(v):int((mask==v).sum()) for v in np.unique(mask)})
    write(OUT/"checks.json",basic)
    old_vis=read(OUT/"risk_visibility.json")
    for v in old_vis:
        if v["sample_id"]=="C10":
            current=next(r for r in visibility if r["input"]=="long960" and r["id"]==v["risk_id"])
            v.update(working_expected_pixels=current["working_target_pixels"],network_expected_pixels=current["input_target_pixels"],
                     target_definition=current["target_definition"])
            if v["risk_id"]=="right_railing":v["width_probes_network_px"]=[5.5]
    write(OUT/"risk_visibility.json",old_vis)
    old_ignore=[r for r in read(OUT/"ignore_regions.json") if r["sample_id"]!="C10"]
    old_ignore += [{"sample_id":"C10","region_id":x["region_id"],"pixels":x["final_ignore_pixels"],"reason":x["reason"],
                   "note":x["note"],"human_review_status":"pending"} for x in ignored]
    write(OUT/"ignore_regions.json",old_ignore)
    batch.write_review(manifest,annotations,checks["samples"])
    batch.update_progress(manifest)
    assert all(sha(ROOT/p)==value for p,value in protected.items())
    assert all(sha(ROOT/p)==value for p,value in other_hashes.items())
    changes=[]
    for old,new in zip(before["regions"],ann["regions"]):
        if old!=new:
            changes.append({"id":new["id"],"before_working_xy":common.points(old["points"],work.size),
                            "after_working_xy":common.points(new["points"],work.size)})
    result={"sample_id":"C10","revision_before":str(previous.relative_to(ROOT)),"before_annotation_sha256":old_hash,
        "after_annotation_sha256":sha(path),"changed_regions":changes,"changed_risk_ids":["right_railing"],
        "before_mask_sha256":before_row["mask_sha256"],"after_mask_sha256":row["mask_sha256"],
        "before_ignore_fraction":before_row["ignore_fraction"],"after_ignore_fraction":row["ignore_fraction"],
        "other_five_canonical_mask_overlay_unchanged":True,"protected_other_five":other_hashes,
        "first_four_approval_and_masks_unchanged":True,"human_review_status":"pending","training_allowed":False,
        "canonical_raster_exact":True,"labelme_raster_exact":True,"both_inputs_nearest_padding_pass":True,
        "owner_visibility":visibility,"model_forward_calls":0,"training_steps_added":0,
        "source_inspection":"实际view C10未增强源图局部800..1080/735..1195及20px网格；不从其他图迁移",
        "changed_description":"1-4横杆按实际可见端点/斜率收回；5-7竖杆重新定位，6/7向左收回且截短；8-10及其他区域不动",
        "notes":"仅可确认杆件，不补黑区；该ROI不称完整栏杆实例"}
    checks["c10_local_revision"]={"report":"C10栏杆局部修订.json","changed_regions":changed,"human_review_status":"pending"}
    write(OUT/"technical_checks.json",checks)
    write(OUT/"C10栏杆局部修订.json",result)
    batch.report(checks["samples"],checks["risk_visibility"])
    report=OUT/"技术检查报告.md"
    report.write_text(report.read_text(encoding="utf-8")+"\nC10局部修订：只重描railing_1–7及right_railing ROI/探针，其他5张canonical/mask/叠加字节不变。修订前JSON和crop已保存，具体前后工作图坐标见C10栏杆局部修订.json；新crop为details/C10_right_railing.jpg。仍pending，未评分或训练。\n",encoding="utf-8")
    source=OUT/"sources"/(Path(__file__).stem+"_"+sha(Path(__file__))[:16]+".py")
    shutil.copyfile(Path(__file__),source)
    sources=read(OUT/"source_manifest.json")
    sources["local_revision"]={"source":str(source.relative_to(ROOT)),"sha256":sha(source),"canonical_revision":str(previous.relative_to(ROOT)),
                              "note":"初始seed对应修订前；当前canonical以已保存局部修订为准"}
    write(OUT/"source_manifest.json",sources)
    write(OUT/"artifact_manifest.json",[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size}
        for p in list(OUT.rglob("*"))+list(DATA.rglob("*")) if p.is_file() and p.name!="artifact_manifest.json"])
    print(json.dumps({"changed_regions":changed,"changed_risk":"right_railing","other_five_unchanged":True,
                      "human_review_status":"pending","model_forward_calls":0},ensure_ascii=False))


if __name__=="__main__":
    main()

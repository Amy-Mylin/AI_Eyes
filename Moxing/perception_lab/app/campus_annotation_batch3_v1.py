"""校园第三批恰好4帧；薄封装复用既有栅格、两档预览与最终owner检查。"""
import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw
import campus_annotation_batch2_v1 as helper

ROOT = helper.ROOT
DATA = ROOT / "data/campus_annotation_batch3_v1"
OUT = ROOT / "results/campus_annotation_batch3_v1"
IDS = ("C11", "C12", "C13", "C14")
SELECTION = dict(zip(IDS, ("C01O_V003_f001950", "C01O_V001_f002541", "C01O_V005_f000651", "C01O_V006_f001841")))
PURPOSES = ("走廊平台与正面楼梯", "转角平台拼色砖与栏杆孔洞", "树木与可见自然地面、前景栏杆", "近距裁切两椅、扶手遮挡及可见足部")
BATCH_NO=3
SEED_FILENAME="seed_campus_annotation_batch3_v1.py"
ENTRY_FILENAME="campus_annotation_batch3_v1.py"
FOCUS_NOTES="C11近处横条不凭颜色赋4；C12拼色砖缝不赋4，孔洞后可见不代表通路连通；C13自然地面2/植被8区分，不证明S弯或路外可走；C14仅可见足部/鞋拖6，不计完整行人或动态人覆盖。"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare():
    if (DATA / "manifest.json").exists():
        raise FileExistsError("已有本批manifest，不覆盖")
    candidates = read(helper.CANDIDATES)["items"]
    assert len(candidates) == 46
    items=[]
    for sid,purpose in zip(IDS,PURPOSES):
        record=next(x for x in candidates if x["id"]==SELECTION[sid])
        source=ROOT/record["path"]
        assert sha(source)==record["sha256"] and record["leakage_group"]=="campus_C_same_day_01"
        work=DATA/"working_images"/(sid+".png")
        work.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,work)
        image=Image.open(source).convert("RGB")
        assert image.size==(1080,1920)
        preview=image.resize((540,960),Image.Resampling.BILINEAR)
        folder=OUT/"drafting";folder.mkdir(parents=True,exist_ok=True)
        preview.save(folder/(sid+"_source.png"))
        grid=preview.copy();draw=ImageDraw.Draw(grid)
        for x in range(0,540,50):
            draw.line((x,0,x,959),fill=(255,180,0));draw.text((x+2,2),str(x),fill=(255,80,0))
        for y in range(0,960,50):
            draw.line((0,y,539,y),fill=(255,180,0));draw.text((2,y+2),str(y),fill=(255,80,0))
        grid.save(folder/(sid+"_grid.png"))
        items.append({"id":sid,"candidate_id":record["id"],"purpose":purpose,"source":record["path"],"source_sha256":record["sha256"],
            "source_video":record["source_path"],"source_video_sha256":record["source_sha256"],"source_id":record["source_id"],
            "source_family_id":record["source_family_id"],"decoded_timestamp_s":record["decoded_timestamp_s"],
            "requested_time_s":record["requested_time_s"],"working_image":str(work.relative_to(ROOT)).replace("\\","/"),
            "working_sha256":sha(work),"raw_wh":[1080,1920],"oriented_wh":[1080,1920],"working_wh":[1080,1920],
            "oriented_to_working":[[1,0,0],[0,1,0],[0,0,1]],"source_candidate_record":record,
            "source_manifest":str(helper.CANDIDATES.relative_to(ROOT)),"source_manifest_sha256":sha(helper.CANDIDATES),
            "leakage_group":"campus_C_same_day_01","split":"pilot_development_only","annotation_status":"assistant_draft",
            "human_review_status":"pending","is_human_ground_truth":False,"training_allowed":False,
            "author":"用户自采","license":"沿当前本地开发试标授权，不声明对外发布许可","place":"校园C栋，同日开发组"})
    write(DATA/"manifest.json",{"items":items,"schema":"pilot-v0.2","human_ground_truth":False,"training_allowed":False,
        "human_reviewed_count":0,"pending_count":len(IDS),"selection_scope":"仅明确选定帧；继续不等于标签批准；不扩其余未处理候选",
        "leakage_group":"campus_C_same_day_01","split":"pilot_development_only"})
    schema=read(ROOT/"data/campus_annotation_batch2_v1/label_schema_draft.json")
    schema={k:schema[k] for k in ("version","classes","ignore_id","allowed_values","static_entity_language_limit")}
    schema.update(status=f"campus_batch{BATCH_NO}_draft_pending",human_ground_truth=False,training_allowed=False,
                  review_scope=f"本批{len(IDS)}张未人审，不继承首4批准/继续指令/光照策略确认")
    write(DATA/"label_schema_draft.json",schema)
    print(str(IDS)+"精确原PNG已准备；未重新抽帧")


def protect_existing():
    paths=[]
    folders=[ROOT/"data/campus_annotation_pilot_v1"]+sorted((ROOT/"data").glob("campus_annotation_batch*_v1"))
    for folder in folders:
        if folder==DATA or not (folder/"manifest.json").exists():continue
        ids=[x["id"] for x in read(folder/"manifest.json")["items"]]
        paths += [folder/"annotations"/(sid+".json") for sid in ids]+[folder/"masks"/(sid+".png") for sid in ids]
        paths += [folder/"manifest.json",folder/"label_schema_draft.json"]
    paths += [ROOT/"results/campus_annotation_pilot_v1/human_review_first_four_20261102.json",
        ROOT/"results/campus_annotation_batch2_v1/technical_checks.json",ROOT/"results/campus_annotation_batch2_v1/lighting_policy_user_confirmation_20261102.json",
        ROOT/"data/campus_annotation_batch2_v1/onsite_facts/C09_user_feedback_20261102.json",ROOT/"data/campus_annotation_batch2_v1/sample_usage_v1.json",
        ROOT/"configs/training_pilot_v1/lighting_policy_v1.json",ROOT/"configs/training_pilot_v1/admission.json",ROOT/"configs/training_pilot_v1/smoke_debug.json",
        ROOT/"results/semantic10_smoke_v1/run.json",ROOT/"results/semantic10_smoke_v1/admission_at_start.json"]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def update_progress(manifest):
    path=ROOT/"data/xiamen_capture_v1/annotation_progress.json"
    progress=read(path)
    if not (OUT/"progress_before_batch.json").exists():shutil.copyfile(path,OUT/"progress_before_batch.json")
    entries={x["sample_id"]:x for x in progress["items"]}
    for item in manifest["items"]:
        sid=item["id"]
        entries[sid]={"sample_id":sid,"candidate_id":item["candidate_id"],"annotation_path":str((DATA/"annotations"/(sid+".json")).relative_to(ROOT)),
            "annotation_sha256":sha(DATA/"annotations"/(sid+".json")),"status":"assistant_draft","human_review":"pending",
            "is_human_ground_truth":False,"training_allowed":False,"leakage_group":"campus_C_same_day_01","split":"pilot_development_only"}
    progress["items"]=[entries[k] for k in sorted(entries)]
    assert sum(x["human_review"]=="approved" for x in entries.values())==4
    candidate_ids=[sid for sid in sorted(entries) if entries[sid]["human_review"]=="pending" and sid not in {"C08","C09"}]
    pending=sum(x["human_review"]=="pending" for x in entries.values());total=len(entries)
    progress.update(assistant_drafts=pending,pending_assistant_drafts=pending,total_annotations_created=total,assistant_authored_annotations=total,
        human_reviewed_campus_frames=4,remaining_without_draft=46-total,status_counts={"human_reviewed":4,"assistant_draft_pending":pending,"without_draft":46-total},
        assistant_drafts_note="当前待审数与总已产出分开；总产出含首4已批准",training_started=False,
        pending_primary_training_candidate_ids=candidate_ids,pending_primary_training_candidate_count=len(candidate_ids),
        pending_observation_only_ids=["C08","C09"],pending_observation_only_count=2,
        latest_batch_manifest=str((DATA/"manifest.json").relative_to(ROOT)),latest_batch_review_page=str((OUT/"review.html").relative_to(ROOT)))
    progress[f"batch{BATCH_NO}_manifest"]=str((DATA/"manifest.json").relative_to(ROOT))
    progress[f"batch{BATCH_NO}_review_page"]=str((OUT/"review.html").relative_to(ROOT))
    write(path,progress)
    policy=ROOT/"configs/training_pilot_v1/lighting_policy_v1.json"
    write(DATA/"sample_usage_v1.json",{"scope":"本批仅待审主训候选，不授予训练准入","lighting_policy":{"path":str(policy.relative_to(ROOT)),"sha256":sha(policy)},
        "items":[{"id":x["id"],"candidate_id":x["candidate_id"],"source_sha256":x["source_sha256"],"working_sha256":x["working_sha256"],
                  "current_use":"primary_training_candidate_pending_admission","human_review_status":"pending","primary_training_allowed":False,
                  "leakage_group":"campus_C_same_day_01","independent_test":False} for x in manifest["items"]],
        "global_pending_primary_candidates":candidate_ids,"global_pending_observation_only":["C08","C09"],"training_started":False})


def write_review(manifest,annotations,rows):
    progress=read(ROOT/"data/xiamen_capture_v1/annotation_progress.json")
    total=len({x["sample_id"] for x in progress["items"]}|set(IDS));pending=total-4
    parts=[f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>校园第{BATCH_NO}批{len(IDS)}张待复核</title><style>body{{font:16px system-ui;max-width:1280px;margin:24px auto;padding:0 16px}}img{{max-width:100%}}p,li{{line-height:1.7}}.warning{{background:#fff3cd;padding:16px}}section{{margin:36px 0}}</style>',
        f'<h1>校园第{BATCH_NO}批{len(IDS)}张助手草稿 · 待人工复核</h1><p class="warning">本批{IDS[0]}–{IDS[-1]}为0/{len(IDS)}人审、全部pending；不继承首4批准、“继续”或光照策略确认。校园46候选＝4已人审＋{pending}待审＋{46-total}未起草；待审中{pending-2}张为主训候选，C08/C09两张为观察用途。尚未校园训练。</p>',
        '<p>灰色255只表示未精描/不确定的标签排除，不表示不能走或有障碍。只标本帧可见像素，拼色砖缝/近处横条不凭颜色判高差；自然地面不等于可走，栏杆孔洞后的地面不等于连通通路。</p>',
        '<p><a href="../campus_annotation_pilot_v1/review.html">首4已批准</a> · <a href="../campus_annotation_batch2_v1/review.html">前批6张待复核</a> · <a href="技术检查报告.md">本批技术检查</a></p>']
    for item,row in zip(manifest["items"],rows):
        sid=item["id"]
        parts += [f'<section id="{sid}"><h2>{sid} · {html.escape(item["purpose"])}</h2><p>{item["candidate_id"]}；{item["decoded_timestamp_s"]:.6f}s；pending，ignore={row["ignore_fraction"]*100:.2f}%。</p>',
            f'<details><summary>未叠加原帧预览</summary><img src="drafting/{sid}_source.png"></details><img src="overlays/{sid}.jpg">',
            f'<p><a href="../../data/{DATA.name}/annotations/{sid}.json">editable canonical</a> · <a href="../../data/{DATA.name}/masks/{sid}.png">L mask</a> · <a href="../../data/{DATA.name}/labelme_exports/{sid}.json">Labelme导出</a></p>',
            '<h3>集中复核点</h3><ul>'+''.join('<li>'+html.escape(q)+'</li>' for q in annotations[sid]["review_questions"])+'</ul>',
            f'<details><summary>960长边可见性预览（非推理）</summary><img src="input_visibility/long960/{sid}_preview.png"></details>',
            f'<details><summary>固定640×480全画幅预览（非推理）</summary><img src="input_visibility/fixed640x480/{sid}_preview.png"></details>']
        for risk in annotations[sid]["risk_regions"]:parts.append(f'<details><summary>{html.escape(risk["id"])}局部</summary><img src="details/{sid}_{risk["id"]}.jpg"></details>')
        parts.append('</section>')
    (OUT/"review.html").write_text("\n".join(parts)+"</html>",encoding="utf-8")


def report(rows,visibility):
    progress=read(ROOT/"data/xiamen_capture_v1/annotation_progress.json")
    table="\n".join(f'|{r["id"]}|{r["regions"]}|{r["risk_rois"]}|{r["valid_pixels"]}|{r["ignore_fraction"]*100:.3f}%|' for r in rows)
    text=f"""# 校园第{BATCH_NO}批{len(IDS)}张助手草稿技术检查

恰好{IDS[0]}–{IDS[-1]}，0/{len(IDS)}人审、全部pending。冻结46manifest按精确ID/PNG SHA/原视频摘要/解码时间核对，原工作PNG1080×1920字节相同，不重抽帧、不裁切、不跨帧迁移。来源同C栋同日开发组，新增独立场次0。

|样本|区域|风险ROI|有效草稿像素|ignore比例|
|---|---:|---:|---:|---:|
{table}

每张2073600像素，有效分母mask!=255；覆盖率不是模型精度。255含未精描/不确定，不表示不能走。{FOCUS_NOTES}

复用已验证rasterizer/两档变换/最终owner检查。坐标、ID、尺寸、摘要、canonical和Labelme重栅格、ignore原因通过。风险分母为final owner∈region_ids ∩ ROI ∩ expected class ∩ valid；工作图目标非空，缩放结果逐条见risk_visibility_owner_checked.json。instance_count/miss_rate均null，不评分。

960有效540×960/画布544×960，固定640×480有效270×480；RGB为Pillow bilinear预览，mask nearest+255。未构造实际模型输入，不声称与OpenCV推理字节一致。

此前批次canonical/mask、首4批准、原训练合同/8步run、光照策略及确认历史保持不动。当前46＝4approved＋{progress['pending_assistant_drafts']}pending＋{progress['remaining_without_draft']}notdraft，总产出{progress['total_annotations_created']}；待审主训候选{progress['pending_primary_training_candidate_count']}、观察用途2。用途候选仍须人审/许可/划分/配置准入，未训练。

复现：`.venv/Scripts/python.exe app/{ENTRY_FILENAME} render`。标注由源图人工查看后手工polygon录入，seed拒绝覆盖已有JSON。没有模型前向、评分、训练、设备连接或新采集，其余{progress['remaining_without_draft']}候选未精标。Labelme GUI、几何/距离/通行未测。
"""
    (OUT/"技术检查报告.md").write_text(text,encoding="utf-8")


def render():
    if (ROOT/"results/campus_annotation_review_v1/human_review_primary14_20261102.json").exists():
        from build_campus_review_v1 import main as current_review
        current_review()
        return
    # 只替换当前进程中的目录和回调；所有旧批次文件保持只读，退出后恢复helper。
    names=("DATA","OUT","IDS","SELECTION","protected_first_four","update_progress","write_review","report")
    previous={k:getattr(helper,k) for k in names}
    replacements={"DATA":DATA,"OUT":OUT,"IDS":IDS,"SELECTION":SELECTION,"protected_first_four":protect_existing,
                  "update_progress":update_progress,"write_review":write_review,"report":report}
    try:
        for key,value in replacements.items():setattr(helper,key,value)
        helper.render()
    finally:
        for key,value in previous.items():setattr(helper,key,value)
    checks=read(OUT/"technical_checks.json")
    progress=read(ROOT/"data/xiamen_capture_v1/annotation_progress.json")
    checks.update(human_reviewed=0,pending=len(IDS),total_campus_state={"candidates":46,"approved":4,"draft_pending":progress['pending_assistant_drafts'],"without_draft":progress['remaining_without_draft'],"annotations_created":progress['total_annotations_created']},
                  source_selection_exact=True,assistant_visual_review_pending=True)
    checks["visual_qa"]={"source_originals_viewed":list(IDS),"is_human_approval":False,"overlay_review_status":"pending_assistant_visual_check"}
    write(OUT/"technical_checks.json",checks)
    sources=[]
    for p in set((Path(__file__).resolve(),ROOT/"app"/ENTRY_FILENAME,ROOT/"app"/SEED_FILENAME,ROOT/"app/campus_annotation_batch2_v1.py",ROOT/"app/annotation_pilot_v1.py")):
        target=OUT/"sources"/(p.stem+"_"+sha(p)[:16]+".py");shutil.copyfile(p,target)
        sources.append({"path":str(p.relative_to(ROOT)),"sha256":sha(p),"snapshot":str(target.relative_to(ROOT))})
    write(OUT/"source_manifest.json",{"sources":sources,"candidate_manifest_sha256":sha(helper.CANDIDATES),
          "source_viewing":f"本聊天实际view{len(IDS)}张未增强原PNG和构图网格；未读模型预测；未重抽/跨帧补标","selection":SELECTION})
    write(OUT/"artifact_manifest.json",[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size}
        for p in list(OUT.rglob("*"))+list(DATA.rglob("*")) if p.is_file() and p.name!="artifact_manifest.json"])
    print(json.dumps({"drafts":len(IDS),"human_reviewed":0,"global_approved":4,"global_pending":progress['pending_assistant_drafts'],"not_drafted":progress['remaining_without_draft'],"model_forward_calls":0},ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=["prepare","render"])
    args=parser.parse_args();prepare() if args.action=="prepare" else render()

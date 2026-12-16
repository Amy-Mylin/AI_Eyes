"""统一页14份主训候选的专用批准记录和当前绑定验证，不批准训练。"""
import argparse
import copy
import hashlib
import json
import shutil
from datetime import datetime,timezone,timedelta
from pathlib import Path

import numpy as np
from PIL import Image
from annotation_pilot_v1 import annotation_content_hash, review_is_current as content_current, rasterize

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/campus_annotation_review_v1"
EVENT=OUT/"human_review_primary14_20261102.json"
IDS=("C05","C06","C07")+tuple(f"C{i:02d}" for i in range(10,21))
SOURCE="主控聊天2026-11-02用户对校园统一审核页14份主训候选的明确回复"
STATEMENT="通过，继续"
SCOPE="当前统一审核页14份主训候选C05/C06/C07/C10-C20的canonical区域、语义和ignore范围，用户单人复核；不含已过首4的重审、不含C08/C09或26未精标；不是模型质量、空间、部署或实际训练准入批准"


def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def taxonomy_hash(schema):
    value={k:schema[k] for k in ("version","classes","ignore_id","allowed_values")}
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def locate(sid):
    for name in ("campus_annotation_batch2_v1","campus_annotation_batch3_v1","campus_annotation_batch4_v1"):
        data=ROOT/"data"/name
        for row in read(data/"manifest.json")["items"]:
            if row["id"]==sid:return data,row
    raise ValueError("找不到批准样本:"+sid)


def review_details(annotation):
    sid=annotation.get("sample_id")
    if sid not in IDS or not EVENT.exists() or not content_current(annotation):
        return {"approved":False,"reason":"not_in_primary14_or_pending_or_content_changed"}
    event=read(EVENT);rows=[r for r in event["samples"] if r["id"]==sid]
    review=annotation["human_review"]
    if (event.get("event")!="explicit_user_approval" or event.get("statement")!=STATEMENT or event.get("source")!=SOURCE
            or len(rows)!=1 or review.get("statement")!=STATEMENT or review.get("source")!=SOURCE
            or review.get("reviewer")!=event["reviewer"] or review.get("reviewed_at")!=event["recorded_at"]):
        return {"approved":False,"reason":"approval_event_mismatch"}
    row=rows[0];data,item=locate(sid)
    if annotation_content_hash(annotation)!=row["approved_content_sha256"]:return {"approved":False,"reason":"approved_content_changed"}
    if sha(data/"masks"/(sid+".png"))!=row["mask_sha256_at_approval"]:return {"approved":False,"reason":"approved_mask_changed"}
    if sha(ROOT/item["working_image"])!=row["working_image_sha256_at_approval"]:return {"approved":False,"reason":"working_image_changed"}
    if sha(ROOT/item["source"])!=row["source_png_sha256_at_approval"]:return {"approved":False,"reason":"source_png_changed"}
    if taxonomy_hash(read(data/"label_schema_draft.json"))!=row["schema_taxonomy_sha256"]:return {"approved":False,"reason":"taxonomy_changed"}
    return {"approved":True,"reason":"event_content_mask_working_source_taxonomy_match","event":str(EVENT.relative_to(ROOT)),
            "event_sha256":sha(EVENT),"approved_content_sha256":row["approved_content_sha256"],"mask_sha256_at_approval":row["mask_sha256_at_approval"]}


def record(statement):
    if statement!=STATEMENT:raise ValueError("必须逐字保留本次明确回复")
    if EVENT.exists():raise FileExistsError("已有本次批准事件，不覆盖")
    shown=read(OUT/"candidate_usage_v1.json")
    selected={x["sample_id"]:x for x in shown["items"] if x.get("sample_id") in IDS}
    assert len(IDS)==14 and set(selected)==set(IDS)
    inputs=[]
    for sid in IDS:
        data,item=locate(sid);path=data/"annotations"/(sid+".json");ann=read(path)
        assert ann["human_review"]["status"]=="pending" and ann["is_human_ground_truth"] is False
        assert selected[sid]["use"]=="primary_training_candidate_pending_admission"
        assert sha(path)==selected[sid]["canonical"]["sha256"]
        maskpath=data/"masks"/(sid+".png");assert sha(maskpath)==selected[sid]["mask"]["sha256"]
        with Image.open(maskpath) as image:
            assert image.mode=="L" and image.size==(1080,1920)
            assert np.array_equal(np.asarray(image),rasterize(ann,image.size))
        assert sha(ROOT/item["source"])==sha(ROOT/item["working_image"])==item["source_sha256"]
        inputs.append((sid,data,item,path,ann,sha(maskpath)))
    protected_paths=[]
    for name in ("campus_annotation_pilot_v1","campus_annotation_batch2_v1","campus_annotation_batch3_v1","campus_annotation_batch4_v1"):
        data=ROOT/"data"/name
        protected_paths+=list((data/"masks").glob("C*.png"))+list((data/"working_images").glob("C*.png"))
        protected_paths+=list((ROOT/"results"/name).glob("*checks.json"))+list((ROOT/"results"/name).glob("技术检查报告.md"))
    first=ROOT/"data/campus_annotation_pilot_v1"
    protected_paths+=list((first/"annotations").glob("C*.json"))+[first/"manifest.json",first/"label_schema_draft.json",
        ROOT/"results/campus_annotation_pilot_v1/human_review_first_four_20261102.json",
        ROOT/"data/campus_annotation_batch2_v1/annotations/C08.json",ROOT/"data/campus_annotation_batch2_v1/annotations/C09.json",
        ROOT/"configs/training_pilot_v1/admission.json",ROOT/"configs/training_pilot_v1/smoke_debug.json",ROOT/"configs/training_pilot_v1/source_groups.json",
        ROOT/"models/semantic10_smoke_v1/yolo26n_semantic10_8steps_debug_only.pt",ROOT/"results/semantic10_smoke_v1/run.json",
        ROOT/"results/semantic10_smoke_v1/admission_at_start.json",ROOT/"results/semantic10_smoke_v1/single_authorized_attempt.json",
        ROOT/"configs/training_pilot_v1/lighting_policy_v1.json"]
    public=ROOT/"data/xiamen_annotation_pilot_v1"
    protected_paths+=list((public/"annotations").glob("X*.json"))+list((public/"masks").glob("X*.png"))
    protected_paths += [ROOT/"results/xiamen_annotation_pilot_v1/human_review_first_four.json",ROOT/"results/xiamen_annotation_pilot_v1/human_review_remaining_six.json"]
    protected={str(p.relative_to(ROOT)):sha(p) for p in protected_paths}
    history=OUT/"revisions/before_primary14_approval_20261102";history.mkdir(parents=True,exist_ok=False)
    for p in list(OUT.glob("*.json"))+[OUT/"review.html"]:
        shutil.copyfile(p,history/p.name)
    for name in ("campus_annotation_batch2_v1","campus_annotation_batch3_v1","campus_annotation_batch4_v1"):
        folder=history/name;folder.mkdir()
        for filename in ("manifest.json","label_schema_draft.json","sample_usage_v1.json"):
            p=ROOT/"data"/name/filename
            if p.exists():shutil.copyfile(p,folder/filename)
    shutil.copyfile(ROOT/"data/xiamen_capture_v1/annotation_progress.json",history/"annotation_progress.json")
    recorded_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    event={"event":"explicit_user_approval","statement":STATEMENT,"source":SOURCE,"scope":SCOPE,"reviewer":"项目用户（主控聊天明确回复）",
        "reviewer_count":1,"recorded_at":recorded_at,"timestamp_note":"仅系统记账时间；未提供实际看图时间/耗时，不编造messageID",
        "exact_sample_ids":list(IDS),"shown_usage_sha256":sha(OUT/"candidate_usage_v1.json"),"samples":[],
        "excluded_observation_ids":["C08","C09"],"training_allowed_by_this_event":False,"protected_before_sha256":protected}
    for sid,data,item,path,ann,mask_sha in inputs:
        before_sha=sha(path);prior=data/"annotations/revisions"/(sid+"_before_unified_approval_"+before_sha[:12]+".json")
        prior.parent.mkdir(exist_ok=True);shutil.copyfile(path,prior)
        digest=annotation_content_hash(ann)
        ann.update(status="human_reviewed_assistant_annotation",is_human_ground_truth=True,training_allowed=False,
            ground_truth_scope="用户单人复核的当前语义/ignore标注；有效像素可作开发标签，不是模型/空间/部署验收")
        ann["human_review"]={"status":"approved","reviewer":event["reviewer"],"reviewed_at":recorded_at,"timestamp_note":event["timestamp_note"],
            "statement":STATEMENT,"source":SOURCE,"scope":SCOPE,"approved_content_sha256":digest,"approval_event":str(EVENT.relative_to(ROOT)),"independent_second_reviewer":False}
        for r in ann["regions"]+ann["risk_regions"]:
            r["review_status"]="approved_by_user"
            if "metric_status" in r:r["metric_status"]="not_scored_requires_prediction_mapping"
        assert annotation_content_hash(ann)==digest
        write(path,ann)
        event["samples"].append({"id":sid,"dataset":data.name,"approved_content_sha256":digest,"mask_sha256_at_approval":mask_sha,
            "annotation_before_sha256":before_sha,"annotation_after_sha256":sha(path),"revision_before":str(prior.relative_to(ROOT)),
            "working_image":item["working_image"],"working_image_sha256_at_approval":sha(ROOT/item["working_image"]),
            "source_png":item["source"],"source_png_sha256_at_approval":sha(ROOT/item["source"]),
            "schema_version":"pilot-v0.2","schema_taxonomy_sha256":taxonomy_hash(read(data/"label_schema_draft.json")),
            "source_family_id":item["source_family_id"],"leakage_group":"campus_C_same_day_01"})
    write(EVENT,event)
    for name in ("campus_annotation_batch2_v1","campus_annotation_batch3_v1","campus_annotation_batch4_v1"):
        data=ROOT/"data"/name;manifest=read(data/"manifest.json");reviewed=[]
        for item in manifest["items"]:
            if item["id"] in IDS:
                item.update(annotation_status="human_reviewed_assistant_annotation",human_review_status="approved",is_human_ground_truth=True,
                    training_allowed=False,annotation_sha256=sha(data/"annotations"/(item["id"]+".json")),human_review_event=str(EVENT.relative_to(ROOT)))
                reviewed.append(item["id"])
        manifest.update(human_ground_truth=len(reviewed)==len(manifest["items"]),human_reviewed_count=len(reviewed),
            pending_count=len(manifest["items"])-len(reviewed),training_allowed=False,review_event=str(EVENT.relative_to(ROOT)))
        write(data/"manifest.json",manifest)
        schema=read(data/"label_schema_draft.json");before_taxonomy=taxonomy_hash(schema)
        schema.update(status="user_reviewed_subset" if name.endswith("2_v1") else "user_single_reviewer_approved",human_ground_truth=manifest["human_ground_truth"],
            training_allowed=False,reviewed_sample_ids=reviewed,review_evidence=[str(EVENT.relative_to(ROOT))],
            review_scope="仅列出的已展示当前标注获单人批准；不含C08/C09，不代表训练准入或全场景验收")
        assert taxonomy_hash(schema)==before_taxonomy;write(data/"label_schema_draft.json",schema)
    progress_path=ROOT/"data/xiamen_capture_v1/annotation_progress.json";progress=read(progress_path)
    for row in progress["items"]:
        if row["sample_id"] in IDS:
            data,item=locate(row["sample_id"]);row.update(status="human_reviewed_assistant_annotation",human_review="approved",is_human_ground_truth=True,
                annotation_sha256=sha(data/"annotations"/(row["sample_id"]+".json")),training_allowed=False,human_review_event=str(EVENT.relative_to(ROOT)))
    progress.update(human_reviewed_campus_frames=18,pending_assistant_drafts=2,assistant_drafts=2,total_annotations_created=20,
        remaining_without_draft=26,status_counts={"human_reviewed":18,"assistant_draft_pending":2,"without_draft":26},
        pending_primary_training_candidate_ids=[],pending_primary_training_candidate_count=0,pending_observation_only_ids=["C08","C09"],pending_observation_only_count=2,
        approved_primary_training_candidate_ids=[f"C{i:02d}" for i in range(1,21) if i not in (8,9)],
        assistant_drafts_note="只统计当前待审观察2；总产出20含已批准18",training_started=False,
        latest_label_approval_event=str(EVENT.relative_to(ROOT)))
    write(progress_path,progress)
    assert all(sha(ROOT/p)==value for p,value in protected.items())
    assert all(review_details(read(locate(sid)[0]/"annotations"/(sid+".json")))["approved"] for sid in IDS)
    print(json.dumps({"approved_exact_ids":list(IDS),"event":str(EVENT),"mask_files_written":0,"protected_files_unchanged":len(protected),
                      "campus_approved":18,"pending_observation":2,"not_drafted":26,"training_started":False},ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--statement",required=True)
    record(parser.parse_args().statement)

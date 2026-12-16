"""静态统一复核入口及46候选用途表；不生成新标签、不批准、不运行模型。"""
import hashlib
import html
import json
import os
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from campus_annotation_review_v1 import review_is_current
from annotation_pilot_v1 import annotation_content_hash, CLASSES, font
from campus_primary14_review_v1 import EVENT as PRIMARY_EVENT, IDS as PRIMARY_IDS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/campus_annotation_review_v1"
CANDIDATES=ROOT/"data/xiamen_capture_v1/annotation_candidates/phone_originals_v1_manifest.json"
RETAINED=ROOT/"configs/campus_annotation_review_v1/retained_candidates_v1.json"
DATASETS=("campus_annotation_pilot_v1","campus_annotation_batch2_v1","campus_annotation_batch3_v1","campus_annotation_batch4_v1")
STATUS_LABELS={"approved":"已审核通过","pending":"待审核","not_drafted":"未精标"}
USE_LABELS={"reviewed_development_label":"已过开发标签（非训练放行）",
    "primary_training_candidate_pending_admission":"主训候选待审（仍需准入）","difficult_observation_pending":"困难观察（待审、暂不主训）",
    "reserve":"保留备选","difficult_observation":"保留困难观察","near_duplicate":"内容近似保留"}


def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def url(path):return os.path.relpath(path,OUT).replace("\\","/")


def current_caption_asset(source,kind,records):
    """另存当前审核标题PNG；原技术图不动，标题带外解码像素保持一致。"""
    target=OUT/"current_review_assets_20261102"/kind/(source.stem+".png")
    with Image.open(source) as opened:image=opened.convert("RGB")
    before=np.asarray(image).copy();w,h=image.size
    pane=w//2 if kind in {"long960","fixed"} else w//3
    label="用户已审核标签可见性（非模型）" if kind in {"long960","fixed"} else "用户单人复核通过（试标）"
    draw=ImageDraw.Draw(image);draw.rectangle((pane,0,2*pane-1,53),fill="white")
    draw.text((pane+10,10),label,font=font(20),fill=(20,20,20))
    changed=np.any(np.asarray(image)!=before,axis=2);changed[:54,pane:2*pane]=False
    assert not changed.any()
    target.parent.mkdir(parents=True,exist_ok=True);image.save(target)
    records.append({"source":str(source.relative_to(ROOT)),"source_sha256":sha(source),"target":str(target.relative_to(ROOT)),
                    "target_sha256":sha(target),"only_header_band_changed":True})
    return target


class Refs(HTMLParser):
    def __init__(self):super().__init__();self.paths=[]
    def handle_starttag(self,tag,attrs):
        self.paths += [v for k,v in attrs if k in {"src","href"} and v and not v.startswith(("#","http:","https:"))]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pilot_path=ROOT/"results/development_pilot_v1/stage_B/result.json"
    pilot=read(pilot_path) if pilot_path.exists() else None
    pilot_complete=bool(pilot and pilot.get("completed") and pilot.get("engineering_pass"))
    execution_text=('已完成有限开发A52/B520更新；工程通路通过，但开发留出关键错误仍严重，未接受为可用行走感知模型。<a href="../development_pilot_v1/review/开发小试实际结果.md">开发小试实际结果</a>。未导出新模型、未替换默认或部署。' if pilot_complete else '当前只准备下一开发小试审计，实际训练另按具体合同执行。')
    frozen=read(CANDIDATES)["items"];assert len(frozen)==46 and len({x["id"] for x in frozen})==46
    decisions=read(RETAINED)
    kept={x["candidate_id"]:x for x in decisions["items"]}
    assert len(kept)==26 and Counter(x["use"] for x in kept.values())=={"reserve":10,"difficult_observation":7,"near_duplicate":9}
    selected={};proofs=[];caption_records=[]
    primary=read(PRIMARY_EVENT) if PRIMARY_EVENT.exists() else None
    for name in DATASETS:
        data=ROOT/"data"/name;result=ROOT/"results"/name;manifest=read(data/"manifest.json")
        schema=read(data/"label_schema_draft.json")
        assert [(x["id"],x["name"]) for x in schema["classes"]]==[(i,n) for i,n,c in CLASSES] and schema["version"]=="pilot-v0.2"
        checked=result/("current_review_20261102/approval_checks.json" if name==DATASETS[0] else "technical_checks.json")
        check=read(checked);proofs.append({"path":str(checked.relative_to(ROOT)),"sha256":sha(checked)})
        for item in manifest["items"]:
            cid=item["candidate_id"];sid=item["id"];assert cid not in selected and cid not in kept
            source=next(x for x in frozen if x["id"]==cid)
            assert sha(ROOT/item["source"])==item["source_sha256"]==source["sha256"]
            work=ROOT/item["working_image"];assert sha(work)==source["sha256"]
            annpath=data/"annotations"/(sid+".json");ann=read(annpath);maskpath=data/"masks"/(sid+".png")
            with Image.open(maskpath) as image:
                mask=np.asarray(image);assert image.mode=="L" and image.size==(1080,1920) and mask.dtype==np.uint8
                assert set(np.unique(mask)).issubset(set(range(10))|{255})
            row=next(x for x in check["samples"] if x["id"]==sid)
            if name==DATASETS[0]:
                assert review_is_current(ann) and row["annotation_file_sha256"]==sha(annpath) and row["mask_sha256"]==sha(maskpath)
                status="approved";use="reviewed_development_label"
                assets=result/"current_review_20261102"
            elif review_is_current(ann):
                assert primary is not None
                approved=next(x for x in primary["samples"] if x["id"]==sid)
                assert row["annotation_sha256"]==approved["annotation_before_sha256"]
                assert row["mask_sha256"]==sha(maskpath)==approved["mask_sha256_at_approval"]
                status="approved";use="reviewed_development_label";assets=result
            else:
                assert ann["human_review"]=={"status":"pending","reviewer":None,"reviewed_at":None}
                assert ann["is_human_ground_truth"] is False and row["annotation_sha256"]==sha(annpath) and row["mask_sha256"]==sha(maskpath)
                status="pending";use="difficult_observation_pending" if sid in {"C08","C09"} else "primary_training_candidate_pending_admission"
                assets=result
            selected[cid]={"sample_id":sid,"dataset":name,"candidate_id":cid,"annotation_status":status,"use":use,
                "canonical":{"path":str(annpath.relative_to(ROOT)),"sha256":sha(annpath),"content_sha256":annotation_content_hash(ann)},
                "mask":{"path":str(maskpath.relative_to(ROOT)),"sha256":sha(maskpath)},"working":{"path":str(work.relative_to(ROOT)),"sha256":sha(work)},
                "source_evidence_level":"original","source_evidence_reader":"助手实际查看源PNG后草稿；首4另有用户单人复核",
                "overlay":str((assets/"overlays"/(sid+".jpg")).relative_to(ROOT)),
                "details":[str((assets/"details"/(sid+"_"+r["id"]+".jpg")).relative_to(ROOT)) for r in ann["risk_regions"]],
                "preview_long960":str((assets/"input_visibility/long960"/(sid+"_preview.png")).relative_to(ROOT)),
                "preview_fixed":str((assets/"input_visibility/fixed640x480"/(sid+"_preview.png")).relative_to(ROOT)),
                "review_questions":ann["review_questions"],"purpose":item.get("purpose"),"ignore_pixels":int((mask==255).sum()),
                "valid_pixels":int((mask!=255).sum()),"training_allowed":False,"independent_test":False}
            if sid in PRIMARY_IDS and status=="approved":
                record=selected[cid]
                record["overlay"]=str(current_caption_asset(ROOT/record["overlay"],"overlays",caption_records).relative_to(ROOT))
                record["details"]=[str(current_caption_asset(ROOT/p,"details",caption_records).relative_to(ROOT)) for p in record["details"]]
                for key,kind in (("preview_long960","long960"),("preview_fixed","fixed")):
                    record[key]=str(current_caption_asset(ROOT/record[key],kind,caption_records).relative_to(ROOT))
    assert len(selected)==20 and set(selected)|set(kept)=={x["id"] for x in frozen}
    assert {x["sample_id"] for x in selected.values()}=={f"C{i:02d}" for i in range(1,21)}
    rows=[]
    for candidate in frozen:
        path=ROOT/candidate["path"];assert path.exists() and sha(path)==candidate["sha256"]
        cid=candidate["id"]
        common={"candidate_id":cid,"source_png":{"path":candidate["path"],"sha256":candidate["sha256"]},
            "source_id":candidate["source_id"],"source_family_id":candidate["source_family_id"],
            "source_video_sha256_from_frozen_manifest":candidate["source_sha256"],"decoded_timestamp_s":candidate["decoded_timestamp_s"],
            "leakage_group":"campus_C_same_day_01","source_retained":True,"independent_test":False}
        if cid in selected:rows.append({**common,**selected[cid],"annotation_created":True})
        else:
            d=kept[cid];rows.append({**common,"annotation_created":False,"annotation_status":"not_drafted","sample_id":None,
                "use":d["use"],"reason":d["reason"],"source_evidence_level":d["evidence_level"],"source_evidence_reader":d["evidence_reader"],
                "mask":None,"canonical":None,"training_allowed":False})
    status=Counter(x["annotation_status"] for x in rows);uses=Counter(x["use"] for x in rows)
    assert status=={"approved":18,"pending":2,"not_drafted":26}
    assert uses["primary_training_candidate_pending_admission"]==0 and uses["difficult_observation_pending"]==2
    table={"scope":"46候选全部有用途，只有20份标注；不把26未精标写成已完成标注","candidate_manifest":{"path":str(CANDIDATES.relative_to(ROOT)),"sha256":sha(CANDIDATES)},
        "retained_decisions":{"path":str(RETAINED.relative_to(ROOT)),"sha256":sha(RETAINED)},"status_counts":dict(status),"use_counts":dict(uses),
        "evidence_legend":decisions["evidence_legend"],"items":rows,"new_independent_scenes":0,"model_forward_calls":0,
        "training_started":pilot_complete,"development_pilot_completed":pilot_complete,
        "training_permission_scope":"标签审核本身不授予训练；独立development_pilot合同已执行时另行记录，不等于正式训练/产品验收"}
    save(OUT/"candidate_usage_v1.json",table)
    save(OUT/"current_caption_assets_v1.json",{"scope":"只更新当前图内审核标题，原图/技术图/mask均保留","records":caption_records})
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>校园46候选统一复核</title><style>body{font:16px system-ui;max-width:1380px;margin:24px auto;padding:0 16px;color:#222}img{max-width:100%;height:auto}p,li{line-height:1.7}table{border-collapse:collapse;font-size:14px;width:100%}td,th{border:1px solid #ccc;padding:7px;vertical-align:top}.notice{background:#fff3cd;padding:16px}.passed{background:#e8f5e9;padding:12px}section{margin:36px 0}summary{cursor:pointer}a{color:#175eb1}</style>',
        '<h1>校园素材当前审核入口</h1><p class="passed">46候选＝20份标注（18已审核通过＋C08/C09两份观察用途待审）＋26未精标。用户已对精确14份主训候选回复“通过，继续”，与原首4合计18份通过；不再要求重复审核。这是标签批准，不是模型质量、空间、部署或实际训练放行。</p>',
        '<p>灰色255只是未精描/不确定的标签排除，不表示不能走或有障碍。所有素材仍为同C栋同日开发组，新增独立场次0。此处没有模型预测、距离或通行指令。</p>',
        '<p>首轮主训光照分层用途已获用户确认，C08/C09仍不主训。<a href="../../configs/training_pilot_v1/lighting_policy_v1.json">用途策略</a> · <a href="human_review_primary14_20261102.json">本次14份标签批准</a> · <a href="current_approval_checks_v1.json">当前审核核验</a>。'+execution_text+'</p>',
        '<p><a href="candidate_usage_v1.json">完整46条用途/来源/摘要JSON</a> · <a href="delivery_checks.json">交付完整性检查</a></p>']
    groups=[("18份已审核通过：原首4与本次14，不重复要求批准","approved",None),
            ("困难观察：C08/C09仍待审，暂不主训","pending","difficult_observation_pending")]
    for heading,st,use in groups:
        chosen=sorted([x for x in rows if x["annotation_status"]==st and (use is None or x["use"]==use)],key=lambda x:x["sample_id"])
        page.append('<h2>'+heading+'</h2><p>'+" · ".join(f'<a href="#{x["sample_id"]}">{x["sample_id"]}</a>' for x in chosen)+'</p>')
        if use=="difficult_observation_pending":page.append('<p>这两帧仅观察，当前无有效人工GT，不要求为首轮主训精修；未来标签批准后可作明确开发失败回归。来源同组不冒充独立test，限制不扩大到整视频。</p>')
        for x in chosen:
            sid=x["sample_id"];closed=st=="approved"
            page.append(f'<section id="{sid}"><h3>{sid} · {html.escape(x["purpose"] or "")} · {STATUS_LABELS[st]}</h3>')
            if closed:page.append('<p class="passed">已获用户单人复核，原批准/内容/掩膜绑定有效；只展示历史已过状态。</p><details><summary>查看已过素材</summary>')
            else:page.append('<p class="notice">仅困难观察，仍待审核，暂不进入主训；不要求为首轮主训精修。</p>')
            if sid=="C04":page.append('<p>现场已确认地下线缆金属盖板、略微凸起；保持原批准255，具体mm/边缘/通行未测。<a href="../../data/campus_annotation_pilot_v1/onsite_facts/C04_user_onsite_20261102.json">现场补充</a></p>')
            if sid=="C09":page.append('<p>用户现场确认“那边区域实际可走”，但未指定逐像素范围；现场性质与RGB可靠勾画边界分开记录，灰区不自动改地面。<a href="../../data/campus_annotation_batch2_v1/onsite_facts/C09_user_feedback_20261102.json">原现场反馈（讨论历史保留）</a></p>')
            page += [f'<details><summary>未叠加原PNG</summary><img loading="lazy" src="{url(ROOT/x["source_png"]["path"])}"></details>',
                f'<img loading="lazy" src="{url(ROOT/x["overlay"])}" alt="{sid}源图、当前标注叠加与mask">',
                f'<p><a href="{url(ROOT/x["canonical"]["path"])}">可编辑标注JSON</a> · <a href="{url(ROOT/x["mask"]["path"])}">单通道类别图</a> · {x["decoded_timestamp_s"]:.6f}s · 标签忽略 {x["ignore_pixels"]}/2073600像素</p>']
            if not closed:
                questions='<ul>'+''.join('<li>'+html.escape(q)+'</li>' for q in x["review_questions"])+'</ul>'
                if sid=="C09":
                    page.append('<p>当前只区分已收到的现场性质与RGB可标边界；原提问不再作为新的待问事项，观察用途不要求为首轮主训精修。</p><details><summary>原试标问题（历史留存，非当前提问）</summary>'+questions+'</details>')
                else:page.append(questions)
            for detail in x["details"]:page.append(f'<details><summary>{html.escape(Path(detail).stem)}局部</summary><img loading="lazy" src="{url(ROOT/detail)}"></details>')
            page += [f'<details><summary>960长边预览（非模型实测）</summary><img loading="lazy" src="{url(ROOT/x["preview_long960"])}"></details>',
                     f'<details><summary>固定640×480全画幅预览（非模型实测）</summary><img loading="lazy" src="{url(ROOT/x["preview_fixed"])}"></details>']
            if closed:page.append('</details>')
            page.append('</section>')
    page += ['<h2>全部46候选用途与证据等级</h2><p>26条保留：reserve10、difficult_observation7、near_duplicate9。contact为接触表粗筛，不声称逐像素审阅；original为Astra看过源PNG大图，不是标签批准。near_duplicate指内容近似，不是SHA重复。所有原PNG保留，未精标不等于整图不可见。</p>',
             '<table><tr><th>候选</th><th>来源/秒</th><th>标注状态</th><th>用途</th><th>理由/当前范围</th><th>证据</th></tr>']
    for x in rows:
        label=x["sample_id"] or "无类别图/未精标"
        reason=x.get("reason") or ("仅开发已过标签，未正式训练" if x["annotation_status"]=="approved" else "助手草稿；先人审/许可/划分/配置准入")
        evidence_label="接触表粗筛" if x["source_evidence_level"]=="contact" else "源图大图查看"
        page.append(f'<tr><td><a href="{url(ROOT/x["source_png"]["path"])}">{x["candidate_id"]}</a></td><td>{x["source_id"]}<br>{x["decoded_timestamp_s"]:.6f}</td><td>{label}<br>{STATUS_LABELS[x["annotation_status"]]}</td><td>{USE_LABELS[x["use"]]}</td><td>{html.escape(reason)}</td><td>{evidence_label}<br>{html.escape(x["source_evidence_reader"])}</td></tr>')
    page += ['</table><h2>当前覆盖缺口</h2><ul><li>没有可据此验收的纸箱独立样本；静态实体5合并不证明区分椅子/纸箱。</li><li>C14只含部分足部/鞋拖6，不是完整行人或动态行人覆盖。</li><li>尚无明亮教室完整行走路线覆盖；现教室弱光图不替代整教室验证。</li><li>没有真实S弯路线/路外连接验证；C13自然地面语义不证明可走或连通。</li><li>来源均同C栋同日；不构成新独立泛化/最终测试集。</li></ul><p>这些是现有数据缺口说明，本轮不继续新增采集/标注/训练或硬件操作。</p></html>']
    (OUT/"review.html").write_text("\n".join(page),encoding="utf-8")
    parser=Refs();parser.feed((OUT/"review.html").read_text(encoding="utf-8"));missing=[p for p in parser.paths if not (OUT/p).resolve().exists() and p!="delivery_checks.json"]
    assert not missing
    checks={"all_46_accounted_once":True,"candidate_ids_unique":True,"source_png_hashes_pass":True,"selected_annotations":20,
        "approved":18,"pending":2,"pending_primary_candidates":0,"approved_primary_candidates":18,"pending_observation":2,"not_drafted":26,
        "retained_use_counts":{"reserve":10,"difficult_observation":7,"near_duplicate":9},"current_approval_and_historical_mask_bindings_pass":True,
        "historical_batch_annotation_hashes_preserved_not_current":True,
        "no_new_label_approval":False,"new_label_approval_event":"human_review_primary14_20261102.json","new_independent_scenes":0,"all_source_files_retained":True,
        "page_reference_count":len(parser.paths),"missing_page_references":missing,"batch_check_bindings":proofs,
        "model_forward_calls":0,"training_steps_added":0,"runtime_services_added":0,
        "authorized_local_revisions":["results/campus_annotation_batch3_v1/C13局部修订.json","results/campus_annotation_batch4_v1/C17_C18_C19支撑局部修订.json"],
        "execution_errors_retained":["最后批次初次页面链接错目录已修，partial记录保留","C13首次暂存目录超出workspace导致source相对路径失败已修，旧JSON保留","支撑修订脚本首次语法错误及C17后腿定位检查失败均修正，未调用模型"],
        "builder_source_sha256":sha(Path(__file__)),"candidate_usage_sha256":sha(OUT/"candidate_usage_v1.json")}
    previous_checks=read(OUT/"delivery_checks.json") if (OUT/"delivery_checks.json").exists() else {}
    previous_checks.pop("all_current_annotation_mask_hashes_match_batch_checks",None)
    previous_checks.pop("prior_ten_campus_canonical_masks_and_policy_smoke_files_unchanged",None)
    previous_checks.pop("current_C13_protection_hash_matches_authorized_revision",None)
    save(OUT/"delivery_checks.json",{**previous_checks,**checks})
    progress_path=ROOT/"data/xiamen_capture_v1/annotation_progress.json";progress=read(progress_path)
    assert progress["status_counts"]=={"human_reviewed":18,"assistant_draft_pending":2,"without_draft":26}
    progress.update(unified_review_page=str((OUT/"review.html").relative_to(ROOT)),current_candidate_usage_table=str((OUT/"candidate_usage_v1.json").relative_to(ROOT)))
    if pilot_complete:
        progress.update(training_started=True,training_scope="校园18＋公开8已参加有限development_pilot A52/B520；不是正式训练/独立泛化/产品通过",
            development_pilot_completed=True,development_pilot_result="results/development_pilot_v1/review/summary.json",
            development_training_updates={"A":52,"B":520},formal_training_completed=False)
    save(progress_path,progress)
    save(ROOT/"data/xiamen_capture_v1/annotation_usage_current_v1.json",{
        "scope":"当前跨批用途叠层，旧各批用途/技术结果作为历史保留","source_usage_table":str((OUT/"candidate_usage_v1.json").relative_to(ROOT)),
        "source_usage_sha256":sha(OUT/"candidate_usage_v1.json"),"approved":18,"pending_observation":2,"not_drafted":26,
        "items":[{"id":x["sample_id"],"candidate_id":x["candidate_id"],"status":x["annotation_status"],"use":x["use"],
                  "canonical":x["canonical"],"mask":x["mask"],"training_authorized_by_label_alone":False,
                  "development_pilot_training_used":pilot_complete and x["annotation_status"]=="approved"} for x in rows if x["annotation_created"]],
        "training_started":pilot_complete,"development_pilot_completed":pilot_complete,"formal_training_completed":False})
    source=OUT/"sources"/(Path(__file__).stem+"_"+sha(Path(__file__))[:16]+".py");source.parent.mkdir(exist_ok=True);source.write_bytes(Path(__file__).read_bytes())
    save(OUT/"artifact_manifest.json",[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size} for p in OUT.rglob("*") if p.is_file() and p.name!="artifact_manifest.json"])
    print(json.dumps({"all_46_accounted":True,"annotated":20,"approved":18,"pending_observation":2,"not_drafted":26,"page_references":len(parser.paths)},ensure_ascii=False))


if __name__=="__main__":main()

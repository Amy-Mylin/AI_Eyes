"""跨批当前校园审批核验；读取真实事件，不改旧技术检查或掩膜。"""
import copy
import json
from pathlib import Path
from unittest.mock import patch

from annotation_pilot_v1 import annotation_content_hash
import campus_annotation_review_v1 as first
import campus_primary14_review_v1 as primary

ROOT=primary.ROOT;OUT=primary.OUT
DATASETS=("campus_annotation_pilot_v1","campus_annotation_batch2_v1","campus_annotation_batch3_v1","campus_annotation_batch4_v1")


def main():
    event=primary.read(primary.EVENT);rows=[];annotations={}
    assert tuple(event["exact_sample_ids"])==primary.IDS and len(event["samples"])==14
    for name in DATASETS:
        data=ROOT/"data"/name
        for item in primary.read(data/"manifest.json")["items"]:
            sid=item["id"];ann=primary.read(data/"annotations"/(sid+".json"));annotations[sid]=ann
            details=first.review_details(ann)
            if sid in {"C08","C09"}:
                assert not details["approved"] and ann["human_review"]=={"status":"pending","reviewer":None,"reviewed_at":None}
                rows.append({"id":sid,"status":"pending_observation","approved":False,"mask_sha256":primary.sha(data/"masks"/(sid+".png"))})
                continue
            assert details["approved"]
            proof=primary.read(first.EVENT) if sid in first.IDS else event
            row=next(x for x in proof["samples"] if x["id"]==sid)
            before=primary.read(ROOT/row["revision_before"])
            assert annotation_content_hash(before)==annotation_content_hash(ann)==row["approved_content_sha256"]
            assert primary.sha(data/"masks"/(sid+".png"))==row["mask_sha256_at_approval"]
            rows.append({"id":sid,"status":"approved","approved":True,"event":str((first.EVENT if sid in first.IDS else primary.EVENT).relative_to(ROOT)),
                "approved_content_sha256":row["approved_content_sha256"],"mask_sha256":row["mask_sha256_at_approval"],
                "annotation_sha256":primary.sha(data/"annotations"/(sid+".json")),"content_unchanged_from_pending_revision":True,
                "current_binding":details,"training_allowed":False})
    assert sum(x["approved"] for x in rows)==18
    protected=event["protected_before_sha256"]
    assert all(primary.sha(ROOT/p)==v for p,v in protected.items())
    tests=[{"case":"exact_primary14_valid","pass":all(first.review_is_current(annotations[sid]) for sid in primary.IDS)}]
    edit=copy.deepcopy(annotations["C13"]);edit["regions"][0]["points"][0][0]+=0.1
    tests.append({"case":"geometry_edit_invalidates_review","pass":not first.review_is_current(edit)})
    original_sha=primary.sha
    for role,path in (("mask",ROOT/"data/campus_annotation_batch4_v1/masks/C18.png"),
                      ("working_image",ROOT/"data/campus_annotation_batch4_v1/working_images/C18.png")):
        def modified_sha(p,path=path):return "0"*64 if Path(p)==path else original_sha(p)
        with patch("campus_primary14_review_v1.sha",side_effect=modified_sha):
            tests.append({"case":role+"_edit_invalidates_review","pass":not first.review_is_current(annotations["C18"])})
    original_read=primary.read
    def modified_schema(path):
        value=original_read(path)
        if Path(path).name=="label_schema_draft.json":value=copy.deepcopy(value);value["classes"][0]["name"]="已变义"
        return value
    with patch("campus_primary14_review_v1.read",side_effect=modified_schema):
        tests.append({"case":"schema_edit_invalidates_review","pass":not first.review_is_current(annotations["C18"])})
    tests.append({"case":"observation_not_inherited","pass":all(not first.review_is_current(annotations[s]) for s in ("C08","C09"))})
    assert all(x["pass"] for x in tests)
    progress=primary.read(ROOT/"data/xiamen_capture_v1/annotation_progress.json")
    assert progress["status_counts"]=={"human_reviewed":18,"assistant_draft_pending":2,"without_draft":26}
    result={"scope":"当前跨批真实标签审批，不是模型/空间/部署/训练验收","samples":rows,"approved":18,"pending_observation":2,"not_drafted":26,
        "primary14_event":{"path":str(primary.EVENT.relative_to(ROOT)),"sha256":primary.sha(primary.EVENT),"statement":event["statement"],"source":event["source"],"recorded_at":event["recorded_at"]},
        "all_approved_content_mask_working_source_schema_bindings_pass":True,"all_approved_geometry_semantics_ignore_unchanged":True,
        "mask_files_written":0,"protected_historical_files_unchanged":True,"protected_count":len(protected),"regressions":tests,
        "regressions_pass":True,"training_authorized_by_this_check":False,"optimizer_steps":0,"model_forward_calls":0,
        "historical_note":"各批技术检查保留批准前annotation文件hash；当前approval event和内容/mask绑定用于当前状态，不回填旧hash"}
    primary.write(OUT/"current_approval_checks_v1.json",result)
    text=f"""# 当前校园审核核验

本次用户原话：“{event['statement']}”。来源：{event['source']}。recorded_at={event['recorded_at']}仅记账时间，不冒充看图时间或耗时。

14张精确范围：{', '.join(primary.IDS)}。与原C01–C04合计18已批准；C08/C09两张观察用途仍pending；26未精标不扩批准范围。18张均由真实事件、内容摘要、批准时mask、工作图、来源PNG和schema字典对应核验。几何/语义/ignore内容和mask字节不变，10类不变。

6项针对性检查通过：当前精确批准、几何编辑失效、mask编辑失效、工作图编辑失效、schema编辑失效、观察样本不继承。负例仅内存模拟。{len(protected)}个历史/像素文件保持：首4事件与canonical、全部mask/working、旧公开10批准与标签、旧8步合同/run/锁/权重及原技术报告；本次批准前JSON另存各annotations/revisions。

这不是模型准确性、空间可通行或部署验收，不授权实际训练；static5仍为合并实体，不能据此宣称已区分椅子/纸箱。下一开发小试等待具体合同，当前没有新增参数更新。
"""
    (OUT/"当前审核核验.md").write_text(text,encoding="utf-8")
    print(json.dumps({"approved":18,"pending_observation":2,"regressions_pass":True,"historical_files_unchanged":True,"training_started":False},ensure_ascii=False))
    return result


if __name__=="__main__":main()

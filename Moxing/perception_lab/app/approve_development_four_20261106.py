"""记录本聊天明确四图批准，绑定实际标签并准备新开发评测；不训练。"""

import copy
import json

from eyeview_structure_batch_v1 import ROOT, render, save, sha
from frozen_development_eval_v1 import approval_payload, digest
import numpy as np
from PIL import Image


def main():
    data=ROOT/"data/development_annotation_20261106"
    out=ROOT/"results/development_annotation_20261106"
    inbox=ROOT/"data/xiamen_capture_incoming/development_next"
    manifest_path=inbox/"manifest.json"
    proof_path=out/"human_review_four_20261106.json"
    assert not proof_path.exists() and not manifest_path.exists(), "已有批准/manifest不覆盖"
    old=json.loads((data/"draft_manifest.json").read_text(encoding="utf-8"))
    assert old["human_approved"]==0 and len(old["items"])==4
    group={"id":"courtyard_and_adjacent_stairs_20261106","capture_batch":"20261106_received_7_videos",
           "site":"same_courtyard_user_report","room":"courtyard_and_adjacent_stairs",
           "site_relation":"same_site_new_batch","complete_capture_group":"courtyard_and_adjacent_stairs_20261106"}
    proof={"status":"approved","reviewer":"user_single_reviewer","reviewed_at":"2026-11-06",
           "source":"request_user_input_async call_60bd3354b0c24fa887756db2ee7dc902",
           "statement":"4张均通过（已看过）","source_and_group_reviewed":True,"capture_group_not_in_known_sets":True,
           "source_group_evidence":"用户先前call_ba2a09312a504369aab19a7465fd0fa0确认同场地155～170cm、先用7段；同场地新组不称独立场地",
           "scope":"只批准四图所示局部类别、轮廓与忽略区；只作开发评估，不转训练",
           "records":[]}
    items=[]
    for row in old["items"]:
        assert all(sha(ROOT/row[k])==v for k,v in row["binding"].items())
        p=ROOT/row["annotation"]
        annotation=json.loads(p.read_text(encoding="utf-8"))
        before=sha(p); regions=copy.deepcopy(annotation["regions"])
        mask=np.asarray(Image.open(ROOT/row["mask"]))
        assert np.array_equal(mask,render(regions,(mask.shape[1],mask.shape[0])))
        annotation["human_review"]={k:proof[k] for k in ("status","reviewer","reviewed_at","source","statement")}
        annotation["is_human_ground_truth"]=True
        annotation["training_allowed"]=False
        save(p,annotation)
        assert regions==annotation["regions"]
        source=annotation["source"]
        item={"id":row["id"],"split":"new_development","group":group["id"],"image":row["image"],"mask":row["mask"],
              "binding":{k:sha(ROOT/row[k]) for k in ("image","mask")},
              "source":{"kind":"video","identity":source["video_id"],"path":row["source_video"],"sha256":row["source_sha256"],
                        "timestamp_seconds":source["decoded_pts_seconds"],
                        "extraction":json.dumps({k:source[k] for k in ("requested_seconds","decoded_pts_seconds","native_wh","reference_wh","source_to_reference")},ensure_ascii=False)},
              "risk_annotation":{"path":row["annotation"],"sha256":sha(p)}}
        proof["records"].append({"id":row["id"],"approved_payload_sha256":digest(approval_payload(item,group)),
            "annotation_sha256_before_review":before,"annotation_sha256_after_review":sha(p),
            "mask_sha256":sha(ROOT/row["mask"]),"geometry_changed":False})
        items.append(item)
        row.update(human_review="approved",approval=str(proof_path.relative_to(ROOT)))
        row["binding"]["annotation"]=sha(p)
    save(proof_path,proof)
    for item in items:
        item["approval"]={"path":str(proof_path.relative_to(ROOT)),"sha256":sha(proof_path)}
    save(manifest_path,{"version":"frozen-development-manifest-v1","purpose":"new_development",
                       "status":"four_partial_labels_user_approved","groups":[group],"items":items})
    old.update(human_approved=4,training_allowed=False)
    save(data/"draft_manifest.json",old)
    page=out/"review.html"
    content=page.read_text(encoding="utf-8").replace("助手草稿，待真人复核","助手起草，用户2026-11-06已看过并通过")
    page.write_text(content,encoding="utf-8")
    save(out/"post_review_checks.json",{"approved":4,"geometry_unchanged":True,"masks_unchanged":True,
         "training_allowed":False,"manifest":str(manifest_path.relative_to(ROOT)),"proof_sha256":sha(proof_path)})
    print({"approved_new_development":4,"training_allowed":False})


if __name__=="__main__":main()

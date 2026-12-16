"""准备26训练候选+2已看开发留出；只做数据/配置审计，不构造或训练模型。"""
import copy
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime,timezone,timedelta
from pathlib import Path

from training_gate_v1 import ROOT, read, save, sha, audit

CFG=ROOT/"configs/development_pilot_v1"
OUT=ROOT/"results/development_pilot_v1/preparation"
TRAIN_PUBLIC=["X04","X05","X06","X07","X08","X13","X17","X22"]
TRAIN_CAMPUS=[f"C{i:02d}" for i in range(1,21) if i not in (8,9)]
VAL=["X01","X14"]
CONFIG=CFG/"admission.json"
CONTRACT=CFG/"contract.json"


def main():
    CFG.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    old=read(ROOT/"configs/training_pilot_v1/admission.json")
    provenance=read(ROOT/"configs/training_pilot_v1/source_groups.json")
    public_records={r["id"]:r for r in provenance["items"] if r["id"].startswith("X")}
    current=read(ROOT/"results/campus_annotation_review_v1/current_approval_checks_v1.json")
    assert current["approved"]==18 and current["pending_observation"]==2
    if CONTRACT.exists():
        contract=read(CONTRACT)
    else:
        disabled={k:0 for k in ("mosaic","mixup","cutmix","copy_paste","scale","translate","degrees","shear","perspective","fliplr","flipud","hsv_h","hsv_s","hsv_v","erasing")}
        contract={"purpose":"development_pilot","status":"awaiting_master_contract_A_review","authorization_status":"not_authorized_to_execute",
            "seed":20261102,"model":"YOLO26n-sem","schema_version":"pilot-v0.2","train":TRAIN_PUBLIC+TRAIN_CAMPUS,"debug_validation":VAL,"final_test":[],
            "development_holdout_seen":True,"independent_generalization_claim":False,"campus_group":"campus_C_same_day_01",
            "batch":1,"precision":"FP32","optimizer":"AdamW","lr":0.0001,"weight_decay":0.01,"class_weights":None,
            "batch_norm":"freeze_running_statistics_train_affine","rgb_padding":114,"mask_padding":255,"mask_interpolation":"nearest",
            "full_frame_fit":True,"crop_fraction":1.0,"augmentations":disabled,
            "cublas_workspace_config":":4096:8","torch_deterministic_algorithms":True,"cudnn_benchmark":False,"cudnn_deterministic":True,"allow_tf32":False,
            "stage_A":{"epochs":2,"max_optimizer_steps":52,"input_mode":"fixed_fit","input_hw":[480,640],
                "initialization":"fresh_from_original_19class_pretrained","required_engineering_checks":["finite_nonzero_loss_grad","nearest_pad255","parameters_updated","buffers_frozen","strict_reload_exact"]},
            "stage_B":{"epochs":20,"max_optimizer_steps":520,"input_mode":"long_side_fit_stride32","long_side":960,"stride":32,
                "initialization":"fresh_from_original_19class_pretrained_not_A_or_smoke","requires_stage_A_engineering_pass":True},
            "best_and_stop_criteria_status":"awaiting_Astra_detail","oom_policy":"stop_and_record_no_silent_crop_precision_or_size_fallback",
            "training_execution_authorization":None,"optimizer_steps_authorized_now":0,
            "scope":"仅有限开发小试，A/B不是分辨率收益对照；不是正式训练完成/独立测试/产品验收"}
        save(CONTRACT,contract)
    config={"purpose":"development_pilot","taxonomy":old["taxonomy"],"initialization":old["initialization"],
        "items":[],"training_contract":{"path":str(CONTRACT.relative_to(ROOT)),"sha256":sha(CONTRACT)},
        "representative_coverage_verified":False,"new_independent_test":False,"scope":"26train + 原X01/X14 seen开发留出2，finaltest0"}
    items=[];records=[]
    for row in old["items"]:
        if row["id"].startswith("X"):
            item=copy.deepcopy(row);item["provenance"]="configs/development_pilot_v1/source_groups.json";items.append(item);records.append(copy.deepcopy(public_records[row["id"]]))
    first_proof="results/campus_annotation_pilot_v1/human_review_first_four_20261102.json"
    later_proof="results/campus_annotation_review_v1/human_review_primary14_20261102.json"
    for name in ("campus_annotation_pilot_v1","campus_annotation_batch2_v1","campus_annotation_batch3_v1","campus_annotation_batch4_v1"):
        manifest_path=f"data/{name}/manifest.json";manifest=read(ROOT/manifest_path)
        for raw in manifest["items"]:
            sid=raw["id"]
            if sid not in TRAIN_CAMPUS:continue
            approval=first_proof if sid in {"C01","C02","C03","C04"} else later_proof
            item={"id":sid,"candidate_id":raw["candidate_id"],"split":"train","image":raw["working_image"],"source":raw["source"],
                "mask":f"data/{name}/masks/{sid}.png","annotation":f"data/{name}/annotations/{sid}.json",
                "schema":f"data/{name}/label_schema_draft.json","provenance":"configs/development_pilot_v1/source_groups.json",
                "approval_record":approval,"approval_record_sha256":sha(ROOT/approval)}
            items.append(item)
            records.append({"id":sid,"source_identity":raw["source_video"],"source_family":raw.get("source_family_id",raw["source_candidate_record"]["source_family_id"]),
                "location":"校园C栋同日场地组","room":"具体楼层/房间未逐帧核验；C04现场为C201",
                "capture_batch":"campus_C_same_day_01","capture_date":"2026-11-01（原片批次标签，设备时钟未独立校验）",
                "leakage_group":"campus_C_same_day_01","group_kind":"known_same_day_development_group","actual_recording_session_known":True,
                "source_manifest":manifest_path,"source_manifest_sha256":sha(ROOT/manifest_path),"source_sha256":raw["source_sha256"],
                "source_candidate_manifest":raw["source_manifest"],"source_candidate_manifest_sha256":raw["source_manifest_sha256"],
                "seen_in_development":True,"independent_evaluation_verified":False,"author":"用户提供自采素材",
                "license":{"name":raw["license"],"version":"local_project_intake_20261101","source":"用户自采本项目素材及本次主控有限开发小试指令",
                    "scope":"仅本项目本地开发；实际训练仍需本次具体合同执行授权；未声明产品分发许可","local_research_allowed":True},
                "source_family_note":"原片/微信版本沿既有phone_source_registry同family，不拆到开发留出或test"})
    assert {x["id"] for x in items if x["split"]=="train"}==set(TRAIN_PUBLIC+TRAIN_CAMPUS)
    assert {x["id"] for x in items if x["split"]=="val"}==set(VAL)
    save(CFG/"source_groups.json",{"scope":"开发用途来源闭包；全部校园18留在train，同日组不冒充独立场次","items":records})
    for item in items:item["binding"]={k:sha(ROOT/item[k]) for k in ("image","mask","annotation","schema","source","provenance")}
    config["items"]=items;save(CONFIG,config)
    result=audit(ROOT,config,purpose="development_pilot");save(OUT/"gate_current.json",result)
    versions={}
    for name in ("torch","torchvision","ultralytics","onnx","onnxruntime-gpu","numpy","opencv-python"):
        versions[name]=importlib.metadata.version(name)
    resource={"recorded_at":datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),"python":sys.version,
        "platform":platform.platform(),"packages":versions,"disk_free_bytes":shutil.disk_usage(ROOT).free,"model_compute_retested":False,"model_forward_calls":0}
    gpu=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.free,utilization.gpu,driver_version","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=15)
    resource["gpu_snapshot"]={"returncode":gpu.returncode,"columns":["name","total_MiB","free_MiB","utilization_percent","driver"],"stdout":gpu.stdout.strip(),"stderr":gpu.stderr.strip()}
    save(OUT/"resources.json",resource)
    installed=read(ROOT/"results/training_preflight_v1/installed_source_audit.json")
    checks=[{"path":x["path"],"sha256":sha(Path(x["path"])),"matches_previous_installed_source":sha(Path(x["path"]))==x["sha256"]} for x in installed["files"]]
    save(OUT/"semantic_source_unchanged.json",{"files":checks,"all_match":all(x["matches_previous_installed_source"] for x in checks),
        "prior_loss_contract":"results/semantic10_probe_v1/loss_contract.json","loss_contract_reexecuted":False})
    from collections import Counter
    print(json.dumps({"train":26,"campus_train":18,"public_train":8,"seen_dev_holdout":2,"final_test":0,
        "blocked":result["blocked"],"blockers":dict(Counter(x["code"] for x in result["blockers"])),"optimizer_steps":0},ensure_ascii=False))


if __name__=="__main__":main()

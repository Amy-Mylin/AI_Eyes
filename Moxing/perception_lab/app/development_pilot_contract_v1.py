"""开发小试唯一合同检查；授权事件绑定合同正文，不接受标签批准充当执行授权。"""
import hashlib
import json
from pathlib import Path

TRAIN_PUBLIC=["X04","X05","X06","X07","X08","X13","X17","X22"]
TRAIN_CAMPUS=[f"C{i:02d}" for i in range(1,21) if i not in (8,9)]
TRAIN=TRAIN_PUBLIC+TRAIN_CAMPUS
VAL=["X01","X14"]
SOURCE_SHA="f3f293cca764de1f93044030d8d5612de9c5ffbf37c9c8ea1b69418b73038999"


def dataset_fingerprint(config):
    rows=[{"id":x["id"],"split":x["split"],"binding":x["binding"],
           "approval_record_sha256":x["approval_record_sha256"]} for x in config["items"]]
    return hashlib.sha256(json.dumps(sorted(rows,key=lambda x:x["id"]),sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def body_hash(contract):
    value={k:v for k,v in contract.items() if k not in {"authorization_status","training_execution_authorization","optimizer_steps_authorized_now"}}
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def errors(contract,root,config):
    failures=[]
    def expect(field,actual,expected):
        if actual!=expected:failures.append({"code":"development_contract_invalid","detail":{"field":field,"actual":actual,"expected":expected}})
    scalar={"purpose":"development_pilot","status":"configuration_frozen_awaiting_execution_review","seed":20261101,
        "model":"YOLO26n-sem","schema_version":"pilot-v0.2","train":TRAIN,"debug_validation":VAL,"final_test":[],
        "batch":1,"precision":"FP32","optimizer":"AdamW","lr":0.0001,"weight_decay":0.01,"lr_schedule":"constant",
        "accumulation_steps":1,"amp":False,"ema":False,"automatic_early_stop":False,"class_weights":None,
        "batch_norm":"freeze_running_statistics_train_affine","rgb_padding":114,"mask_padding":255,"mask_interpolation":"nearest",
        "full_frame_fit":True,"crop_fraction":1.0,"cublas_workspace_config":":4096:8","torch_deterministic_algorithms":True,
        "cudnn_benchmark":False,"cudnn_deterministic":True,"allow_tf32":False,"independent_generalization_claim":False,
        "best_and_stop_criteria_status":"specified","source_weight_sha256":SOURCE_SHA,"oom_policy":"stop_no_fallback","development_holdout_seen":True}
    for key,value in scalar.items():expect(key,contract.get(key),value)
    for key in ("mosaic","mixup","cutmix","copy_paste","scale","translate","degrees","shear","perspective","fliplr","flipud","hsv_h","hsv_s","hsv_v","erasing"):
        expect("augmentations."+key,contract.get("augmentations",{}).get(key),0)
    stages={"A":{"epochs":2,"max_optimizer_steps":52,"input_mode":"fixed_fit","input_hw":[480,640],
                  "initialization":"fresh_from_original_19class_pretrained","checkpoint_epoch":2},
            "B":{"epochs":20,"max_optimizer_steps":520,"input_mode":"long_side_fit_stride32","long_side":960,"stride":32,
                  "initialization":"fresh_from_original_19class_pretrained_not_A_or_smoke","requires_stage_A_engineering_pass":True,
                  "train_diagnostic_epochs":[1,10,20],"checkpoint_epoch":20}}
    for stage,fields in stages.items():
        for key,value in fields.items():expect("stage_"+stage+"."+key,contract.get("stage_"+stage,{}).get(key),value)
    expect("best_selection",contract.get("best_selection"),{"metric":"merged_seen_dev_miou","mode":"max","tie":"earlier_epoch"})
    expect("dataset_fingerprint",contract.get("dataset_fingerprint"),dataset_fingerprint(config))
    expect("initialization.path",config.get("initialization",{}).get("path"),"models/yolo26n-sem.pt")
    expect("initialization.sha256",config.get("initialization",{}).get("sha256"),SOURCE_SHA)
    actual={s:sorted(x["id"] for x in config["items"] if x["split"]==s) for s in ("train","val","test")}
    expect("actual_membership",actual,{"train":sorted(TRAIN),"val":VAL,"test":[]})
    if contract.get("authorization_status")!="authorized_to_execute" or not contract.get("training_execution_authorization"):
        failures.append({"code":"development_execution_authorization_pending","detail":"等待主控/Astra核合同后明确放行，不更新参数"})
    else:
        try:
            proof=contract["training_execution_authorization"];path=Path(root)/proof["path"]
            event=json.loads(path.read_text(encoding="utf-8-sig"))
            allowed=event.get("allowed_stages")
            expected_limits={"A":52} if allowed==["A"] else {"A":52,"B":520}
            valid=(hashlib.sha256(path.read_bytes()).hexdigest()==proof["sha256"] and event.get("event")=="explicit_training_execution_authorization"
                and event.get("purpose")=="development_pilot" and event.get("contract_body_sha256")==body_hash(contract)
                and allowed in (["A"],["A","B"]) and event.get("stage_B_requires_A_engineering_pass") is True
                and event.get("stage_limits")==expected_limits and bool(event.get("source")))
            if not valid:failures.append({"code":"development_execution_authorization_invalid","detail":"来源/正文hash/阶段条件或步数授权不符"})
        except (OSError,KeyError,ValueError) as exc:
            failures.append({"code":"development_execution_authorization_invalid","detail":str(exc)})
    return failures

"""R2固定D/E合同：相同新十类输出初值，两轮输出层热身，随后全网。"""
import copy
from pathlib import Path
from development_pilot_contract_v1 import body_hash, dataset_fingerprint, TRAIN, VAL
from training_gate_v1 import ROOT, read, sha

CFG = ROOT / "configs/head_warmup_development_v1"
OUT = ROOT / "results/head_warmup_development_v1"
MODELS = ROOT / "models/head_warmup_development_v1"
HEAD_KEYS = ["model.17.classifier.1.weight", "model.17.classifier.1.bias",
             "model.17.aux_head.1.weight", "model.17.aux_head.1.bias"]
INITIAL_D_SHA = "58028faba5f5dc73e8e0ca19f32862f454a9a37f1c78b5ac85871ee275b7ab75"
SOURCES = {
    "D": {"path": "models/yolo26n-sem.pt", "sha256": "f3f293cca764de1f93044030d8d5612de9c5ffbf37c9c8ea1b69418b73038999", "classes": 19},
    "E": {"path": "models/ade20k_candidate_v1/yolo26n-sem-ade20k.pt", "sha256": "68ac71bef2868c987fff7cd7c49cb656922f6d8447ad21af3893305577435000", "classes": 150},
}


def expected_contract():
    path = ROOT / "results/development_pilot_v1/stage_B/contract_at_execution.json"
    value = copy.deepcopy(read(path))
    assert body_hash(value) == "03d6a371c293966f773c2895da4fba0aa8d298b9956e756e7f92982cefeb9eea"
    for key in ("stage_A", "stage_B", "source_weight_sha256", "best_selection", "training_execution_authorization"):
        value.pop(key, None)
    stage = {"epochs": 20, "max_optimizer_steps": 520, "input_mode": "long_side_fit_stride32",
             "long_side": 960, "stride": 32, "checkpoint_epoch": 20, "warmup_epochs": 2,
             "warmup_steps": 52, "full_network_steps": 468, "train_diagnostic_epochs": [1, 2, 10, 20]}
    value.update(purpose="head_warmup_development", status="fixed_D_E_execution_contract",
        authorization_status="pending_preflight", training_execution_authorization=None, optimizer_steps_authorized_now=0,
        stage_D={**stage, "source": SOURCES["D"]}, stage_E={**stage, "source": SOURCES["E"]},
        base_B_contract={"path": str(path.relative_to(ROOT)), "sha256": sha(path)},
        expected_initial_D_state_sha256=INITIAL_D_SHA, warmup_output_parameter_keys=HEAD_KEYS,
        optimizer_all_parameters_from_start=True, preserve_head_AdamW_state_on_unfreeze=True,
        frozen_phase_check="every first52 step non-output state and BN bit exact to initial",
        source_class_name_remapping=False, shared_10class_output_initialization=True,
        ROI_weights=False, exact_B_input_GT_order_check_every_step=True,
        primary="last_epoch20_only", model_selection_by_seen2=False,
        initialization="fresh_original_pretrained_each_stage_not_A_B_C_or_8step",
        scope="用户好的计入方案然后去执行授权的两个有界开发对照；520步各一次，不追加s/系数/seed/轮数",
        evaluation_scope="26train/seen2/independent0；每轮逐类/原mIoU/同GT支持类辅助均值；训练诊断1/2/10/20",
        no_deployment_or_board_access=True, no_export_required=True)
    return value


def validate_contract(value, config, execution=False):
    errors = []
    if body_hash(value) != body_hash(expected_contract()):
        errors.append("D_E_contract_body_changed")
    if dataset_fingerprint(config) != value["dataset_fingerprint"]:
        errors.append("D_E_dataset_changed")
    if sorted(v["id"] for v in config["items"] if v["split"] == "train") != sorted(TRAIN):
        errors.append("D_E_train_membership_changed")
    if [v["id"] for v in config["items"] if v["split"] == "val"] != VAL or any(v["split"] == "test" for v in config["items"]):
        errors.append("D_E_seen_or_test_changed")
    if execution:
        try:
            proof = value["training_execution_authorization"]
            event = read(ROOT / proof["path"])
            if not (value["authorization_status"] == "authorized_after_automatic_preflight"
                and value["optimizer_steps_authorized_now"] == {"D": 520, "E": 520}
                and sha(ROOT / proof["path"]) == proof["sha256"]
                and event["event"] == "explicit_user_R1_R2_execution_authorization"
                and event["user_statement"] == "好的，计入方案，然后去执行"
                and event["contract_body_sha256"] == body_hash(value)
                and event["allowed_stages"] == ["D", "E"] and event["stage_limits"] == {"D": 520, "E": 520}
                and event["preparation_checks_sha256"] == sha(OUT / "preparation_checks.json")):
                errors.append("D_E_execution_authorization_invalid")
        except (OSError, KeyError, TypeError, ValueError):
            errors.append("D_E_execution_authorization_pending")
    return errors

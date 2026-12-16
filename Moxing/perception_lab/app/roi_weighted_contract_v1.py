"""C预注册合同；数据批准和B执行授权均不能替代C训练放行。"""
import copy
import hashlib
import json
from pathlib import Path

from development_pilot_contract_v1 import body_hash, dataset_fingerprint, TRAIN, VAL
from training_gate_v1 import ROOT, read, sha

CFG = ROOT / "configs/roi_weighted_development_v1"
OUT = ROOT / "results/roi_weighted_development_v1"
BASE_CONTRACT = ROOT / "results/development_pilot_v1/stage_B/contract_at_execution.json"
INITIAL_SHA = "58028faba5f5dc73e8e0ca19f32862f454a9a37f1c78b5ac85871ee275b7ab75"
FIXED_ROIS = {"C03": "stair_railing", "C05": "chair_thin_legs", "C06": "chair_legs",
              "C17": "small_legs", "C14": "visible_partial_foot"}


def expected_contract():
    baseline = read(BASE_CONTRACT)
    if body_hash(baseline) != "03d6a371c293966f773c2895da4fba0aa8d298b9956e756e7f92982cefeb9eea":
        raise ValueError("冻结B合同正文变化")
    value = copy.deepcopy(baseline)
    for key in ("stage_A", "stage_B", "training_execution_authorization", "best_selection"):
        value.pop(key, None)
    value.update(
        purpose="roi_weighted_development", status="preregistered_pending_execution_review",
        authorization_status="pending_main_and_astra_review", training_execution_authorization=None,
        optimizer_steps_authorized_now=0,
        base_B_contract={"path": str(BASE_CONTRACT.relative_to(ROOT)), "sha256": sha(BASE_CONTRACT)},
        only_training_change="approved_training_risk_ROI_pixel_union_CE_weight4",
        expected_initial_state_sha256=INITIAL_SHA,
        stage_C={"epochs": 20, "max_optimizer_steps": 520, "input_mode": "long_side_fit_stride32",
                 "long_side": 960, "stride": 32, "checkpoint_epoch": 20,
                 "initialization": "fresh_from_original_19class_pretrained_not_A_B_or_smoke",
                 "train_diagnostic_epochs": [1, 10, 20]},
        spatial_loss={"target_weight": 4, "other_valid_weight": 1, "ignore_weight": 0,
            "target": "ROI AND final_owner in region_ids AND GT in expected_class_ids AND GT not in {0,255}",
            "all_risk_types": True, "overlap": "pixel_union_once", "prediction_selected_regions": False,
            "resize": "same cv2.INTER_NEAREST/round/stride32/pad as B GT; weight pad0",
            "ce": "sum(w*CE)/sum(w).clamp_min(1)", "aux_coefficient": 0.4, "dice": "unchanged_upstream",
            "weight_meaning": "training_heuristic_not_physical_danger_severity",
            "X22_natural2": "outside_approved_ROIs_not_added"},
        expected_map_totals={"original": {"target": 4999994, "valid": 52916576},
                             "mapped": {"target": 1167330, "valid": 12529695}},
        evaluation={"primary_checkpoint": "last_epoch20", "model_selection_by_seen2": False,
            "adjust_weight_seed_epochs_from_results": False, "always_report_final_comparison": True,
            "fixed_ROIs": FIXED_ROIS, "roi_metrics": ["target_exact_class_recall", "target_as_ground", "equal_five_ROI_mean"],
            "groups": ["campus_train", "public_train", "seen_dev_holdout"],
            "full_unweighted_confusion_matrix": True, "ground_precision_recall": True,
            "class5_FP": True, "road_curb_natural2": True, "all_10_classes": True,
            "union_positive_class_set_per_group": True, "fixed_GT_supported_class_mean_auxiliary": True,
            "B_historical_miou_unchanged": True, "weighted_C_loss_percent_vs_B": "invalid_not_reported"},
        scope="独立有限开发试验；同26/2/0，不是独立泛化或产品验收；C放行前不前向模型或更新参数",
        evaluation_scope="未加权同GT分母；全量报告ROI收益与全图退化；seen2非选模依据",
    )
    return value


def validate_contract(contract, config, require_authorization=False):
    errors = []
    if body_hash(contract) != body_hash(expected_contract()):
        errors.append("C_contract_body_changed")
    if dataset_fingerprint(config) != contract.get("dataset_fingerprint"):
        errors.append("C_dataset_changed")
    if sorted(x["id"] for x in config["items"] if x["split"] == "train") != sorted(TRAIN):
        errors.append("C_train_membership_changed")
    if [x["id"] for x in config["items"] if x["split"] == "val"] != VAL:
        errors.append("C_seen_membership_changed")
    if require_authorization:
        try:
            proof = contract["training_execution_authorization"]
            event = read(ROOT / proof["path"])
            valid = (contract["authorization_status"] == "authorized_to_execute"
                and contract["optimizer_steps_authorized_now"] == 520
                and sha(ROOT / proof["path"]) == proof["sha256"]
                and event.get("event") == "explicit_training_execution_authorization"
                and event.get("purpose") == "roi_weighted_development"
                and event.get("contract_body_sha256") == body_hash(contract)
                and event.get("preparation_checks_sha256") == sha(OUT / "preparation_review_checks.json")
                and event.get("allowed_stages") == ["C"] and event.get("stage_limits") == {"C": 520}
                and event.get("main_and_astra_reviewed") is True and bool(event.get("source")))
            if not valid:
                errors.append("C_execution_authorization_invalid")
        except (OSError, ValueError, KeyError, TypeError):
            errors.append("C_execution_authorization_pending")
    return errors

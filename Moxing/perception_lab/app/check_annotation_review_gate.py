"""检查真实人工复核与标签映射门槛；助手草稿不得进入漏检评分或训练。"""

import json
from annotation_pilot_v1 import DATA, RESULTS, review_is_current

FIRST = {"X01", "X08", "X17", "X22"}
SECOND = {"X04", "X05", "X06", "X07", "X13", "X14"}

records = []
for path in sorted((DATA / "annotations").glob("X*.json")):
    annotation = json.loads(path.read_text(encoding="utf-8"))
    approved = review_is_current(annotation)
    records.append({
        "sample_id": annotation["sample_id"], "human_review_approved": approved,
        "review_source": annotation.get("human_review", {}).get("source"),
        "review_scope": annotation.get("human_review", {}).get("scope"),
        "risk_target_count": len(annotation.get("risk_regions", [])),
        "eligible_for_ground_truth_scoring": approved,
        "reason": "用户单人复核及内容摘要一致；评分仍需兼容标签映射和对象范围" if approved else "无有效批准或内容已修改，拒绝作为真值",
    })
approved_ids = {r["sample_id"] for r in records if r["human_review_approved"]}
result = {
    "samples": records,
    "expected_stage_count": 4,
    "all_first_four_human_reviewed": FIRST.issubset(approved_ids),
    "remaining_six_human_reviewed": SECOND.issubset(approved_ids),
    "all_ten_pilot_annotations_reviewed": (FIRST | SECOND).issubset(approved_ids),
    "may_prepare_remaining_six": FIRST.issubset(approved_ids),
    "training_allowed_by_this_result": False,
    "training_blockers": ["首轮约200～300张真实多场次数据未就绪", "场地/房间/批次划分及许可、配置尚需开训前检查"],
    "must_check_prediction_label_schema": "pilot-v0.2; Cityscapes19类不能直接按数字ID比较",
    "model_miss_metrics_computed": False,
}
(RESULTS / "review_gate.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))

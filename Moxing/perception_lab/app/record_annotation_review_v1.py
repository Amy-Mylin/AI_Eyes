"""仅在收到明确真人审核回复后调用；保存批准时文件和内容摘要。"""

import argparse
import hashlib
import json
from datetime import datetime, timezone, timedelta

from annotation_pilot_v1 import DATA, RESULTS, annotation_content_hash, write_json

BATCHES = {
    "first_four": {
        "ids": {"X01", "X08", "X17", "X22"},
        "statement": "可以，我这边审核通过",
        "source": "request_user_input_async回复：call_a26feaa7efcc461588ed0e8042d246b6，项目0",
        "scope": "首批4张的试标规则、区域与已列忽略项，允许继续其余6张；不代表双人逐像素精标或训练准入",
    },
    "remaining_six": {
        "ids": {"X04", "X05", "X06", "X07", "X13", "X14"},
        "statement": "可以",
        "source": "request_user_input_async回复：call_72a7c1d4ead54625a4207878f450b5f2，项目0",
        "scope": "其余6张已展示的试标区域与忽略处理；用户对集中复核请求回复可以。保留X05玻璃/单级入口阶、X06孔洞、X07/X14未精修冠层与X14阶底排除范围；不代表忽略区域已精修、专业双人标注或训练准入",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--statement", required=True)
    parser.add_argument("--batch", choices=tuple(BATCHES), default="first_four")
    args = parser.parse_args()
    batch = BATCHES[args.batch]
    if set(args.ids) != batch["ids"] or len(args.ids) != len(batch["ids"]):
        raise ValueError("批准范围必须与对应真人回复所指图片完全一致")
    if args.statement != batch["statement"]:
        raise ValueError("必须逐字保留对应真人回复，不能替换为更强的批准措辞")
    destination = RESULTS / f"human_review_{args.batch}.json"
    if destination.exists():
        raise FileExistsError("已有批准证据，不自动覆盖")
    recorded_at = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    event = {
        "event": "explicit_user_approval", "recorded_at": recorded_at,
        "reviewer": "项目用户（本聊天明确回复）", "reviewer_count": 1,
        "statement": args.statement,
        "source": batch["source"], "scope": batch["scope"],
        "samples": [],
    }
    # 全部预检后再落盘，避免重复执行覆盖已批准的标签。
    inputs = []
    for ident in args.ids:
        path = DATA / "annotations" / f"{ident}.json"
        old_bytes = path.read_bytes()
        annotation = json.loads(old_bytes)
        if annotation["human_review"]["status"] != "pending":
            raise ValueError(f"已有复核记录，不覆盖：{ident}")
        inputs.append((ident, path, old_bytes, annotation))
    for ident, path, old_bytes, annotation in inputs:
        digest = annotation_content_hash(annotation)
        previous = DATA / "annotations/revisions" / f"{ident}_before_user_approval_{hashlib.sha256(old_bytes).hexdigest()[:12]}.json"
        previous.parent.mkdir(parents=True, exist_ok=True)
        previous.write_bytes(old_bytes)
        annotation["human_review"] = {
            "status": "approved", "reviewer": event["reviewer"],
            "reviewed_at": recorded_at, "timestamp_note": "系统记账时间；用户未提供实际看图时间或耗时",
            "statement": args.statement, "source": event["source"],
            "scope": event["scope"], "approved_content_sha256": digest,
            "independent_second_reviewer": False,
        }
        annotation["status"] = "human_reviewed_assistant_annotation"
        annotation["is_human_ground_truth"] = True
        annotation["ground_truth_scope"] = "用户单人复核的试标标签；ignore及未标对象不纳入真值分母"
        for item in annotation["regions"] + annotation["risk_regions"]:
            item["review_status"] = "approved_by_user"
            if "metric_status" in item:
                item["metric_status"] = "not_scored_requires_prediction_mapping"
        write_json(path, annotation)
        event["samples"].append({
            "id": ident, "approved_content_sha256": digest,
            "mask_sha256_at_approval": hashlib.sha256((DATA / "masks" / f"{ident}.png").read_bytes()).hexdigest(),
            "annotation_before_sha256": hashlib.sha256(old_bytes).hexdigest(),
        })
    write_json(destination, event)
    print(json.dumps({"approved_ids": args.ids, "evidence": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""只读旧批准标签，登记椅箱实例学习的任务特定候选与来源隔离。"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/perception_v1_recognition/instance_admission_candidates.json"
CONTRACT = ROOT / "configs/eyeview_structure53_v1/contract.json"
TARGETS = {
    "N04A01": {"chair": [], "box": [["paper_box_upper"], ["paper_box_lower"]],
               "source": "N04V03, 20261104, 8.9995s", "role": "conditional_local_boxes"},
    "N04B02": {"chair": [["chair_5", "chair_6"]], "box": [["paper_upper"], ["paper_lower"]],
               "source": "N04V05, 20261104, 20.9938s", "role": "conditional_local_chair_boxes"},
    "O01": {"chair": [["whole_chair_0"]], "box": [["upper_carton_0"], ["lower_carton_0"]],
            "source": "N04V05, 20261104, 37.8903s; same original as N04B02", "role": "conditional_local_chair_boxes"},
    "C18": {"chair": [["left_chair_back", "left_chair_seat"],
                       ["middle_chair_back", "middle_chair_seat"],
                       ["right_chair_back", "right_chair_seat"]], "box": [],
            "source": "C01_V006, campus_C_same_day_01, 20261101, 0.1999s", "role": "detail_review_before_instance_use"},
    "C19": {"chair": [["left_rear_back", "left_rear_seat"],
                       ["middle_rear_back", "middle_rear_seat"],
                       ["right_side_back", "right_side_seat"]], "box": [],
            "source": "C01_V005, campus_C_same_day_01, 20261101, 58.8859s", "role": "detail_review_before_instance_use"},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    items = {item["id"]: item for item in contract["items"]}
    rows = []
    for sid, spec in TARGETS.items():
        item = items[sid]
        paths = {key: ROOT / item[key] for key in ("image", "mask", "annotation", "approval")}
        hashes = {key: sha(path) for key, path in paths.items()}
        assert all(hashes[key] == item["binding"][key] for key in paths)
        annotation = json.loads(paths["annotation"].read_text(encoding="utf-8"))
        regions = {r["id"]: r for r in annotation["regions"]}
        for class_name, class_id in (("chair", 10), ("box", 11)):
            for group in spec[class_name]:
                assert all(region_id in regions and regions[region_id]["class_id"] == class_id
                           and regions[region_id].get("review_status") == "approved_by_user"
                           for region_id in group)
        mask = np.asarray(Image.open(paths["mask"]))
        pixels = {str(value): int((mask == value).sum()) for value in (10, 11, 255)}
        rows.append({"id": sid, "status": spec["role"], "old_split": item["split"],
                     "old_group": item["group"], "source": spec["source"],
                     "paths": {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items()},
                     "sha256": hashes, "approved_region_groups": spec["chair"] + spec["box"],
                     "visible_chair_group_count": len(spec["chair"]),
                     "visible_box_group_count": len(spec["box"]),
                     "semantic_mask_pixels": pixels,
                     "instance_warning": "分组由批准region名称/同图可见性建立；原mask是语义ID，未自带实例ID；255及未标区域不当背景"})
    result = {"task": "chair_box_instance_training_pre_admission_read_only",
              "current_training_allowed": False,
              "current_global_gate": "configs/annotation_coverage_revision_v2/status.json",
              "old_contract_sha256": sha(CONTRACT), "rows": rows,
              "source_group_rule": "N04A01/N04B02/O01属于20261104同轮；B02与O01为N04V05同一原片相邻时段。同组不得切train/val。C18/C19虽原片不同，但同属campus_C_same_day_01，整组隔离。N06三帧为20261106已看开发组，不是独立留出。",
              "immediate_training_whitelist": [],
              "conditional_minimal_conversion_pool": ["N04A01", "N04B02", "O01"],
              "multiple_chair_after_detail_review": ["C18", "C19"],
              "reason": "当前门槛关闭；实例ID、完整相关负例和ignore损失未建立，不能把旧语义局部mask直接转YOLO标准分割标签"}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": [{"id": r["id"], "chairs": r["visible_chair_group_count"],
                                "boxes": r["visible_box_group_count"], "sha_ok": True} for r in rows],
                      "immediate_training_whitelist": []}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

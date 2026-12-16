"""冻结36训练＋2已看诊断的单模型新三行实验合同。"""

import copy
import importlib.metadata as metadata
import math
from pathlib import Path

import numpy as np
from PIL import Image

from annotation_pilot_v1 import annotation_content_hash, rasterize, review_is_current
from e13_preserved_development_v1 import HEAD, ROOT, read, save, sha
from semantic13_smoke_v1 import pair, verify_inputs

CFG = ROOT / "configs/e13_newrows_development_v1"
OUT = ROOT / "results/e13_newrows_development_v1"
GROUPS = ["old_train26", "new_train4", "new_train6", "seen_dev2"]


def main():
    assert not CFG.exists() and not OUT.exists()
    original_path = ROOT / "configs/e13_preserved_development_v1/contract.json"
    config = copy.deepcopy(read(original_path))
    verify_inputs(config)
    for k in ["warmup_epochs", "warmup_steps", "full_network_steps", "warmup_parameter_keys",
              "optimizer_all_parameters_from_start", "preserve_optimizer_state_on_unfreeze",
              "previous_fresh_contract", "previous_fresh_result"]:
        config.pop(k, None)
    manifest_path = ROOT / "data/phone_annotation_batch2_20261104/manifest.json"
    manifest = read(manifest_path)
    approval_path = ROOT / manifest["approval_event"]
    approval = read(approval_path)
    scenes = read(ROOT / config["protected_sources"]["path"])
    scene_lookup = {x["id"]: x for x in scenes["items"]}
    source_audit = []
    for entry in manifest["items"]:
        sid = entry["id"]
        assert entry["human_review"] == "approved" and entry["video_id"] not in config["protected_sources"]["ids"]
        scene = scene_lookup[entry["video_id"]]
        assert scene["role"] == "development_annotation_candidate"
        assert entry["source_video"] == scene["source_path"]
        actual_source = sha(ROOT / entry["source_video"])
        assert actual_source == scene["sha256"] == entry["source_sha256_from_verified_intake"]
        record = next(x for x in approval["records"] if x["id"] == sid)
        assert record["mask_sha256"] == entry["mask_sha256"] == sha(ROOT / entry["mask"])
        assert record["annotation_sha256_after_review"] == sha(ROOT / entry["annotation"])
        assert sha(ROOT / entry["working_image"]) == entry["working_sha256"]
        a = read(ROOT / entry["annotation"])
        assert review_is_current(a) and record["approved_content_sha256"] == annotation_content_hash(a)
        item = {"id": sid, "split": "train", "group": "new_train6", "image": entry["working_image"],
                "mask": entry["mask"], "annotation": entry["annotation"], "approval": manifest["approval_event"]}
        item["binding"] = {k: sha(ROOT / item[k]) for k in ["image", "mask", "annotation", "approval"]}
        config["items"].append(item)
        config["train_ids"].append(sid)
        source_audit.append({"id": sid, "video_id": entry["video_id"], "source_path": entry["source_video"],
                             "source_sha256": actual_source, "approved_content_sha256": annotation_content_hash(a)})
    counts = {g: {"working_pixels": np.zeros(13, np.int64), "input_pixels": np.zeros(13, np.int64),
                  "working_images": np.zeros(13, np.int64), "input_images": np.zeros(13, np.int64)} for g in GROUPS}
    rows = []
    for item in config["items"]:
        truth = np.asarray(Image.open(ROOT / item["mask"]))
        a = read(ROOT / item["annotation"])
        if item["id"] in {"C05", "C06", "C17", "X14"}:
            # 首批四张使用旧版字段；复核原批准与字节绑定，不改写历史批准。
            proof = next(x for x in read(ROOT / item["approval"])["records"] if x["id"] == item["id"])
            assert a["human_review"]["status"] == "approved" and a["is_human_ground_truth"]
            assert proof["semantic_content_sha256"] == a["human_review"]["approved_semantic_content_sha256"]
            assert proof["annotation_sha256_after_review"] == sha(ROOT / item["annotation"])
            assert proof["mask_sha256"] == sha(ROOT / item["mask"])
        else:
            assert review_is_current(a)
        assert np.array_equal(rasterize(a, Image.open(ROOT / item["image"]).size), truth)
        _, mask, transform = pair(item)
        working = np.bincount(truth[truth != 255], minlength=13)
        input_counts = np.bincount(mask[mask != 255], minlength=13)
        for key, value in [("working_pixels", working), ("input_pixels", input_counts),
                           ("working_images", working > 0), ("input_images", input_counts > 0)]:
            counts[item["group"]][key] += value
        rows.append({"id": item["id"], "group": item["group"], "working_class_pixels": working.tolist(),
                     "input_class_pixels": input_counts.tolist(), "transform": transform,
                     "vanished_classes": [i for i in range(13) if working[i] and not input_counts[i]]})
    train_counts = sum((counts[g]["input_pixels"] for g in GROUPS[:3]), start=np.zeros(13, np.int64))
    train_images = sum((counts[g]["input_images"] for g in GROUPS[:3]), start=np.zeros(13, np.int64))
    assert train_images[4] == 2 and all(train_counts[i] > 0 for i in [10, 11, 12])
    weights = [1.0] * 13
    terms = []
    for cid, family in [(10, [5, 10, 11]), (11, [5, 10, 11]), (12, [8, 12])]:
        numerator, denominator = int(train_counts[family].sum()), int(train_counts[cid])
        weights[cid] = min(4.0, max(1.0, math.sqrt(numerator / denominator)))
        terms.append({"class_id": cid, "family": family, "numerator": numerator,
                      "denominator": denominator, "weight": weights[cid]})
    loss_path = Path(metadata.distribution("ultralytics").locate_file("ultralytics/utils/loss.py"))
    assert sha(loss_path) == config["loss_source"]["sha256"]
    assert {k: metadata.version(k) for k in config["software"]} == config["software"]
    config.update(
        purpose="E_expansion_newrows_only_with_added_supervision_and_bounded_CE_weights",
        execution_basis="用户已批准本批6张；主控冻结现有单模型13类、36训练＋seen2、20轮720步、仅新三行方案",
        previous_contract={"path": original_path.relative_to(ROOT).as_posix(), "sha256": sha(original_path)},
        epochs=20, max_optimizer_steps=720, new_optimizer_step_budget=720,
        loss="本地SemanticSegmentationLoss：有界类权重CE＋原Dice＋0.4辅助有界权重CE",
        class_weights=weights, class_weight_derivation=terms,
        CE_denominator="每图有效目标像素对应权重之和；255不参与CE和Dice",
        weight_decay=0.0, new_rows_decoupled_weight_decay=0.01,
        trainable_parameter_keys=sorted(HEAD), trainable_rows=[10, 11, 12], frozen_rows=list(range(10)),
        gradient_mask="四输出tensor仅行10/11/12梯度；旧0～9梯度及AdamW矩均为0",
        batch_norm="冻结全部参数及所有运行统计，除四个最终输出tensor新三行",
        initialization="E_expanded13_initial_only_no_failed_checkpoint_resume",
        total_project_history_note="继承E已训练520步状态，另做720步；冻结＋新监督＋类权重组合，不作单变量因果比较",
        paper_box_positive_train_images=int(train_images[11]),
        paper_box_scope="同一纸箱布置多视角，共4张训练正例；只报告开发拟合，不称多实例泛化",
        initial_parent_mask_gate="全38图父类硬分类等于E；旧32缓存复用，E仅新增6次前向",
        final_logit_gate="全部38图旧10行raw逐值不变；最终ground是E_ground子集，仍报告ground recall代价",
        input_manifest={"path": manifest_path.relative_to(ROOT).as_posix(), "sha256": sha(manifest_path)},
        data_groups=GROUPS, independent_test=[],
    )
    config["E_baseline"]["new_E_forwards"] = 6
    assert len(config["items"]) == 38 and len(config["train_ids"]) == 36
    assert set(config["seen_dev_ids"]) == {"X01", "X14"}
    assert config["seed"] == 20261101 and config["initialization_checkpoint"]["sha256"] == "80b60ed295b6194eb9518045586b7a49a5e4152bc65e765cb0cea30bc3647528"
    assert sha(ROOT / config["protected_sources"]["path"]) == config["protected_sources"]["sha256"]
    CFG.mkdir(parents=True)
    OUT.mkdir(parents=True)
    save(CFG / "contract.json", config)
    save(OUT / "label_audit.json", {"passed": True, "groups": {g: {k: v.tolist() for k, v in d.items()} for g, d in counts.items()},
         "train_input_class_pixels": train_counts.tolist(), "train_positive_images": train_images.tolist(),
         "class_weight_derivation": terms, "rows": rows, "new6_sources": source_audit,
         "class4_training_images": 2, "paper_box_independent_instance_claim": False, "independent_test": 0})
    save(OUT / "preparation.json", {"passed": True, "contract_sha256": sha(CFG / "contract.json"),
         "new_approved": 6, "total_approved": 38, "train": 36, "seen_dev": 2,
         "independent_test": 0, "new_optimizer_steps": 0, "new_model_forwards": 0,
         "protected_sources_sha256": config["protected_sources"]["sha256"], "software_matches": True})
    print({"train_pixels": train_counts.tolist(), "train_positive_images": train_images.tolist(), "CE_weights": weights})


if __name__ == "__main__":
    main()

"""记录当前独立环境和已安装语义源码；不创建模型、不训练、不连接设备。"""
import ast
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from training_gate_v1 import ROOT, OUT, CONFIG, read, save, sha, taxonomy

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def environment():
    import torch
    import onnxruntime as ort
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "onnx", "onnxruntime-gpu", "onnxruntime", "numpy", "opencv-python", "pillow"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    result = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "packages": packages, "disk_free_bytes": shutil.disk_usage(ROOT).free,
              "cuda_visible": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
              "compiled_architectures": torch.cuda.get_arch_list(), "ort_providers": ort.get_available_providers(),
              "docker_path": shutil.which("docker"), "cuda_compute_retested": False,
              "prior_actual_compute_evidence": "results/deploy_precheck_v1/environment.json"}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        result["gpu"] = {"name": p.name, "capability": [p.major, p.minor], "total_bytes": p.total_memory}
    wsl = shutil.which("wsl")
    if wsl:
        proc = subprocess.run([wsl, "--list", "--verbose"], capture_output=True, timeout=20)
        raw = proc.stdout + proc.stderr
        result["wsl"] = {"path": wsl, "returncode": proc.returncode,
                         "output": raw.decode("utf-16-le" if b"\x00" in raw else "utf-8", errors="replace")}
    save(OUT / "environment.json", result)


def source_audit():
    base = ROOT / ".venv/Lib/site-packages/ultralytics"
    wanted = {
        "data/dataset.py": {"SemanticDataset", "YOLODataset"},
        "data/utils.py": {"read_mask", "verify_image_mask", "img2label_paths"},
        "data/augment.py": {"LetterBox", "SemanticFormat", "v8_transforms"},
        "utils/loss.py": {"SemanticSegmentationLoss"},
        "nn/tasks.py": {"SemanticSegmentationModel", "BaseModel"},
        "nn/modules/head.py": {"SemanticSegment"},
        "models/yolo/semantic/train.py": {"SemanticSegmentationTrainer"},
        "models/yolo/semantic/val.py": {"SemanticSegmentationValidator"},
        "models/yolo/detect/train.py": {"DetectionTrainer"},
        "engine/trainer.py": {"BaseTrainer"},
        "utils/torch_utils.py": {"intersect_dicts"},
    }
    selected_methods = {"build_dataset", "build_transforms", "get_model", "set_model_names_for_load",
                        "__init__", "load", "_remap_cls_by_names", "get_image_and_label", "load_mask",
                        "_parse_label_mapping", "_build_label_luts", "get_label_files", "convert_label",
                        "forward", "_ce_loss", "_dice_loss", "_binary_dice_loss", "_resize_masks",
                        "apply_semantic", "get_params", "postprocess", "preprocess"}
    files = []
    for rel, names in wanted.items():
        p = base / rel
        lines = p.read_text(encoding="utf-8").splitlines()
        nodes = []
        for node in ast.parse("\n".join(lines)).body:
            if getattr(node, "name", None) not in names:
                continue
            members = node.body if isinstance(node, ast.ClassDef) else [node]
            for member in members:
                if isinstance(member, ast.FunctionDef) and (member is node or member.name in selected_methods):
                    nodes.append({"symbol": node.name + ("." + member.name if member is not node else ""),
                                  "start": member.lineno, "end": member.end_lineno,
                                  "source": "\n".join(lines[member.lineno - 1:member.end_lineno])})
        files.append({"path": str(p), "sha256": sha(p), "symbols": nodes})
    save(OUT / "installed_source_audit.json", {"ultralytics_version": metadata.version("ultralytics"), "files": files})


def synthetic_data_contract():
    import numpy as np
    from PIL import Image
    from ultralytics.data.utils import verify_image_mask, img2label_paths
    from ultralytics.data.dataset import SemanticDataset
    rows = []
    with tempfile.TemporaryDirectory(prefix="ai_eyes_semantic_loader_") as temp:
        root = Path(temp)
        image, mask = root / "input.png", root / "mask.png"
        Image.fromarray(np.zeros((16, 24, 3), np.uint8)).save(image)
        invalid = np.ones(256, np.uint8)
        invalid[list(range(10)) + [255]] = 0
        for name, shape, fill, expected in (("valid", (16, 24), 9, True),
                                           ("dimension_mismatch", (15, 24), 9, False),
                                           ("invalid_id", (16, 24), 42, False),
                                           ("all_ignore_loader_accepts", (16, 24), 255, True)):
            Image.fromarray(np.full(shape, fill, np.uint8)).save(mask)
            value = verify_image_mask((str(image), str(mask), "", invalid))
            rows.append({"case": name, "loader_accepts": value[0] is not None,
                         "expected": expected, "pass": (value[0] is not None) == expected, "message": value[-1]})
        value = verify_image_mask((str(image), str(root / "absent.png"), "", invalid))
        rows.append({"case": "missing_mask", "loader_accepts": value[0] is not None,
                     "expected": False, "pass": value[0] is None, "message": value[-1]})
        original = np.tile(np.array(list(range(10)) + [255], np.uint8), (16, 3))[:, :24]
        Image.fromarray(original).save(mask)
        dataset = object.__new__(SemanticDataset)
        dataset.labels = [{"mask_file": str(mask), "mode": "L"}]
        dataset.label_mapping = None
        native = dataset.load_mask(0)
        rows.append({"case": "native_ids_and_ignore_preserved", "pass": bool(np.array_equal(original, native))})
    save(OUT / "synthetic_data_contract.json", {"all_pass": all(x["pass"] for x in rows), "cases": rows,
         "layout_example": img2label_paths(["fixture/images/train/a.jpg"], label_dir="masks", suffix=".png"),
         "boundary": "上游接受全ignore；本项目准入必须另行拒绝，不修改第三方源码"})


def make_initial_binding():
    # 只在首次建设时生成。后续默认audit不刷新摘要，防止把修改后的标签自动当成已批准。
    if CONFIG.exists():
        return
    schema_path = "data/xiamen_annotation_pilot_v1/label_schema_draft.json"
    model = next(x for x in read(ROOT / "models/manifest.json")["models"] if x["file"] == "models/yolo26n-sem.pt")
    contract = {"purpose": "smoke_debug_only", "seed": 20261101, "max_epochs": 1, "max_optimizer_steps": 8,
                "batch": 1, "lr": 0.0001, "optimizer": "AdamW", "weight_decay": 0.01,
                "input_hw": [480, 640], "full_frame_fit": True, "rgb_padding": 114, "mask_padding": 255,
                "mask_interpolation": "nearest", "logit_interpolation": "bilinear_align_corners_false",
                "mosaic": 0.0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0,
                "scale": 0.0, "translate": 0.0, "degrees": 0.0, "shear": 0.0, "perspective": 0.0,
                "fliplr": 0.0, "flipud": 0.0, "crop_fraction": 1.0,
                "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "auto_augment": None, "erasing": 0.0,
                "precision": "FP32", "batch_norm": "freeze running statistics; affine parameters trainable",
                "train": ["X04", "X05", "X06", "X07", "X08", "X13", "X17", "X22"],
                "debug_validation": ["X01", "X14"], "final_test": [], "real_training_authorized_steps": 8}
    contract_path = ROOT / "configs/training_pilot_v1/smoke_debug.json"
    save(contract_path, contract)
    config = {"taxonomy": taxonomy(read(ROOT / schema_path)), "items": [],
              "representative_coverage_verified": False,
              "training_contract": {"path": str(contract_path.relative_to(ROOT)), "sha256": sha(contract_path)},
              "initialization": {"path": model["file"], "sha256": model["sha256"], "source": model["source"],
                                 "license": model["license"], "license_version": "3.0", "scope": "本地研究与工程链路检查；未核产品分发许可边界"}}
    proofs = ["results/xiamen_annotation_pilot_v1/human_review_first_four.json",
              "results/xiamen_annotation_pilot_v1/human_review_remaining_six.json"]
    provenance = {"scope": "主控2026-11-01批准的保守公开来源闭包；不声称真实录制session", "items": []}
    merged = {"X04", "X05", "X06", "X07", "X08", "X17"}
    for dataset in ("xiamen_annotation_pilot_v1", "campus_annotation_pilot_v1"):
        manifest_path = f"data/{dataset}/manifest.json"
        for raw in read(ROOT / manifest_path)["items"]:
            sid = raw["id"]
            campus = sid.startswith("C")
            split = "excluded_pending" if campus else ("val" if sid in {"X01", "X14"} else "train")
            group = "campus_C_same_day_01" if campus else ("public_author_location_closure_train" if sid in merged else "public_source_" + sid)
            location = raw.get("place") or "unknown"
            source_record = {"id": sid, "source_identity": raw.get("source_page", raw.get("source_video")),
                             "source_family": raw.get("source_candidate_record", {}).get("source_family_id", raw.get("source_page")),
                             "location": location, "room": location + "/公开街景房间不适用" if not campus else "校园C栋同日开发组",
                             "capture_batch": group, "leakage_group": group,
                             "group_kind": "campus_known_same_day" if campus else "provisional_public_source_group",
                             "actual_recording_session_known": campus, "author": raw.get("author"),
                             "seen_in_development": True, "independent_evaluation_verified": False,
                             "source_manifest": manifest_path, "source_manifest_sha256": sha(ROOT / manifest_path),
                             "grouping_basis": "同作者或同龙头路传递合并为train簇；未知真实拍摄批次不编造",
                             "future_alias_constraints": ["X01同作者同日X02/X03/X09保持开发验证组", "X06=C026", "X08=C028", "原始/缩略/压缩版本同组"],
                             "license": {"name": raw.get("license"), "version": (raw.get("license", "").split()[-1] if not campus else None),
                                         "source": raw.get("license_url"), "scope": "本地研究；保留作者/来源/许可；未核产品分发边界",
                                         "local_research_allowed": not campus}}
            provenance["items"].append(source_record)
            item = {"id": sid, "split": split, "image": raw["working_image"], "source": raw["source"],
                    "annotation": f"data/{dataset}/annotations/{sid}.json", "mask": f"data/{dataset}/masks/{sid}.png",
                    "schema": f"data/{dataset}/label_schema_draft.json", "provenance": "configs/training_pilot_v1/source_groups.json"}
            if not campus:
                proof = next(p for p in proofs if any(s["id"] == sid for s in read(ROOT / p)["samples"]))
                item.update(approval_record=proof, approval_record_sha256=sha(ROOT / proof))
            config["items"].append(item)
    save(ROOT / "configs/training_pilot_v1/source_groups.json", provenance)
    for item in config["items"]:
        item["binding"] = {k: sha(ROOT / item[k]) for k in ("image", "mask", "annotation", "schema", "source", "provenance")}
    save(CONFIG, config)


if __name__ == "__main__":
    environment()
    source_audit()
    synthetic_data_contract()
    make_initial_binding()
    # 当前状态只读快照同时保留，技术通过不能替代人审。
    inputs = ["results/campus_annotation_pilot_v1/checks.json", "results/campus_annotation_pilot_v1/final_visual_check.json",
              "data/xiamen_capture_v1/annotation_progress.json"]
    save(OUT / "current_data_state.json", [{"path": p, "sha256": sha(ROOT / p), "value": read(ROOT / p)} for p in inputs])
    print(json.dumps({"environment_and_source_audit_written": True, "data_binding": str(CONFIG), "training_started": False}, ensure_ascii=False))

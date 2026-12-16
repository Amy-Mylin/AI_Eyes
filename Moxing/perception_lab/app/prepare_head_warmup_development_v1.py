"""R2自动预检与输入冻结；通过后按已有用户授权放行D/E，无额外例行等待。"""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys

from training_gate_v1 import ROOT, read, save, sha, audit
from development_pilot_contract_v1 import body_hash, dataset_fingerprint, TRAIN
from head_warmup_contract_v1 import CFG, OUT, MODELS, HEAD_KEYS, SOURCES, INITIAL_D_SHA, expected_contract, validate_contract

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
from PIL import Image
import torch
from types import SimpleNamespace
from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
from semantic10_metrics_v1 import validate_human_truth


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    CFG.mkdir(exist_ok=False)
    OUT.mkdir(exist_ok=False)
    MODELS.mkdir(exist_ok=False)
    contract = expected_contract()
    save(CFG / "contract.json", contract)
    shutil.copyfile(ROOT / "configs/development_pilot_v1/admission.json", CFG / "admission.json")
    config = read(CFG / "admission.json")
    gate = audit(ROOT, config, purpose="development_pilot")
    save(OUT / "data_gate_at_preparation.json", gate)
    if gate["blocked"] or validate_contract(contract, config):
        raise RuntimeError("D/E数据或合同预检失败")
    # 只复制已批准原字节，不动A/B/C输入，也不绑定当前进度或主控在维护的docs。
    old = read(ROOT / "results/development_pilot_v1/frozen_inputs/manifest.json")
    frozen = {"contract_body_sha256": body_hash(contract), "dataset_fingerprint": dataset_fingerprint(config),
              "items": [], "auxiliary_files": [], "live_bindings": old["live_bindings"]}
    target = OUT / "frozen_inputs"
    target.mkdir()
    for item in old["items"]:
        record = copy.deepcopy(item)
        for role, entry in item["files"].items():
            source = ROOT / entry["path"]
            if sha(source) != entry["sha256"]:
                raise RuntimeError("原冻结输入漂移:" + item["id"] + role)
            dest = target / item["id"] / source.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, dest)
            record["files"][role] = {"path": str(dest.relative_to(ROOT)), "sha256": sha(dest)}
        frozen["items"].append(record)
    initialization = {"stages": {}, "shared_output_tensor_sha256": {}, "passed": False,
                      "class_name_remapping": False, "model_forward_calls": 0, "optimizer_steps": 0}
    reference_shapes, shared = None, None
    torch.set_num_threads(4)
    for stage in ("D", "E"):
        source_info = SOURCES[stage]
        path = ROOT / source_info["path"]
        assert sha(path) == source_info["sha256"]
        dest = target / ("source_pretrained_" + stage + ".pt")
        shutil.copyfile(path, dest)
        frozen["auxiliary_files"].append({"path": str(dest.relative_to(ROOT)), "sha256": sha(dest)})
        frozen["live_bindings"][source_info["path"]] = source_info["sha256"]
        # 每次重设同一seed，按原B相同构造顺序；禁止模糊名或来源前10行迁移。
        torch.manual_seed(20261101)
        random.seed(20261101)
        np.random.seed(20261101)
        checkpoint = torch.load(dest, map_location="cpu", weights_only=False)
        source = (checkpoint.get("ema") or checkpoint["model"]).float().cpu()
        if type(source).__name__ != "SemanticSegmentationModel" or source.model[-1].nc != source_info["classes"]:
            raise RuntimeError("源不是预期原类semantic模型")
        trainer = object.__new__(SemanticSegmentationTrainer)
        trainer.data = {"nc": 10, "channels": 3, "names": {x["id"]: x["name"] for x in config["taxonomy"]["classes"]}}
        trainer.args = SimpleNamespace(cls_remap=False)
        model = trainer.get_model(cfg=copy.deepcopy(source.yaml), weights=source, verbose=False)
        model.names = dict(trainer.data["names"])
        state, origin = model.state_dict(), source.state_dict()
        loaded = [k for k, v in state.items() if k in origin and v.shape == origin[k].shape]
        reset = [k for k, v in state.items() if k in origin and v.shape != origin[k].shape]
        if len(loaded) != 360 or reset != HEAD_KEYS or not all(torch.equal(state[k], origin[k]) for k in loaded):
            raise RuntimeError("非输出state未逐值来自实际来源或输出没有四项重置")
        shapes = {k: (list(v.shape), str(v.dtype)) for k, v in state.items()}
        if reference_shapes is None:
            reference_shapes = shapes
            shared = {k: state[k].clone() for k in HEAD_KEYS}
            if state_hash(state) != INITIAL_D_SHA:
                raise RuntimeError("D实际初态与B不一致，停止，不改架构或seed")
            initialization["shared_output_tensor_sha256"] = {k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in shared.items()}
            torch.save({"role": "initialization_reference_only", "state_dict": shared, "seed": 20261101}, target / "shared_output_initial.pt")
            frozen["auxiliary_files"].append({"path": str((target / "shared_output_initial.pt").relative_to(ROOT)), "sha256": sha(target / "shared_output_initial.pt")})
        elif shapes != reference_shapes or not all(torch.equal(state[k], shared[k]) for k in HEAD_KEYS):
            raise RuntimeError("D/E网络形状或四项输出随机初态不同，停止，不静默适配")
        initialization["stages"][stage] = {"source": source_info, "source_original_names": source.names,
            "initial_state_sha256": state_hash(state), "loaded_count": len(loaded), "reset_keys": reset,
            "non_output_source_values_exact": True, "all_state_shapes": shapes,
            "parameter_count_unfused_10class": sum(p.numel() for p in model.parameters()), "D_E_shared_output_exact": True}
        del model, source, checkpoint
    initialization["passed"] = True
    save(OUT / "initialization_checks.json", initialization)
    save(target / "manifest.json", frozen)
    # 每个样本按B真实路径重建一次RGB/GT摘要；不运行模型。
    b_steps = [json.loads(line) for line in (ROOT / "results/development_pilot_v1/stage_B/steps.jsonl").read_text().splitlines()]
    by_id = {x["id"]: x for x in b_steps[:26]}
    transforms = []
    for item in frozen["items"]:
        if item["id"] not in TRAIN:
            continue
        files = item["files"]
        validate_human_truth(read(ROOT / files["annotation"]["path"]), files["mask"]["sha256"], read(ROOT / files["approval"]["path"]))
        rgb = np.asarray(Image.open(ROOT / files["image"]["path"]).convert("RGB"))
        truth = np.asarray(Image.open(ROOT / files["mask"]["path"])).copy()
        h, w = truth.shape
        gain = 960/max(h, w)
        nh, nw = round(h*gain), round(w*gain)
        ih, iw = (nh+31)//32*32, (nw+31)//32*32
        top, left = (ih-nh)//2, (iw-nw)//2
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.copyMakeBorder(resized, top, ih-nh-top, left, iw-nw-left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        array = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)/255
        mask = np.full((ih, iw), 255, np.uint8)
        mask[top:top+nh, left:left+nw] = cv2.resize(truth, (nw, nh), interpolation=cv2.INTER_NEAREST)
        source = by_id[item["id"]]
        if hashlib.sha256(array.tobytes()).hexdigest() != source["input_tensor_sha256"] or hashlib.sha256(mask.tobytes()).hexdigest() != source["training_mask_sha256"]:
            raise RuntimeError("预检实际输入/GT与B不同:" + item["id"])
        transforms.append({"id": item["id"], "input_GT_B_exact": True})
    save(OUT / "input_transform_checks.json", transforms)
    sources = []
    paths = [ROOT / "app" / name for name in (
        "head_warmup_development_v1.py", "head_warmup_contract_v1.py", "prepare_head_warmup_development_v1.py",
        "development_pilot_contract_v1.py", "training_gate_v1.py", "semantic10_metrics_v1.py", "annotation_pilot_v1.py",
        "lighting_policy_v1.py", "campus_annotation_review_v1.py", "campus_primary14_review_v1.py")]
    paths += [ROOT / ".venv/Lib/site-packages/ultralytics" / part for part in
              ("utils/loss.py", "nn/tasks.py", "nn/modules/head.py", "models/yolo/semantic/train.py", "models/yolo/detect/train.py")]
    for path in paths:
        snapshot = OUT / "preparation_sources" / (path.parent.name + "_" + path.stem + "_" + sha(path)[:16] + ".py")
        snapshot.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, snapshot)
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path), "snapshot": str(snapshot.relative_to(ROOT))})
    checks = {"passed": True, "sources": sources, "contract_body_sha256": body_hash(contract),
        "frozen_manifest_sha256": sha(target / "manifest.json"), "initialization_checks_sha256": sha(OUT / "initialization_checks.json"),
        "all_26_input_GT_B_exact": True, "no_new_model_forward_calls": True, "optimizer_steps": 0,
        "D_initial_state_B_exact": True, "D_E_output_initial_exact": True, "E_non_output_actual_ADE_exact": True}
    save(OUT / "preparation_checks.json", checks)
    event = {"event": "explicit_user_R1_R2_execution_authorization", "user_statement": "好的，计入方案，然后去执行",
        "source": "主控聊天2026-11-02传达用户明确授权；自动预检通过后自行执行D/E，不再例行等待",
        "source_chat_id": "01a18f7a-a12f-7ba3-ae05-fedd84088271", "contract_body_sha256": body_hash(contract),
        "preparation_checks_sha256": sha(OUT / "preparation_checks.json"), "allowed_stages": ["D", "E"], "stage_limits": {"D": 520, "E": 520},
        "warmup_steps": 52, "full_network_steps": 468, "no_additional_s_seed_epochs_or_weights": True}
    auth_path = OUT / "authorization_D_E_20261102.json"
    save(auth_path, event)
    contract.update(authorization_status="authorized_after_automatic_preflight",
        training_execution_authorization={"path": str(auth_path.relative_to(ROOT)), "sha256": sha(auth_path)}, optimizer_steps_authorized_now={"D": 520, "E": 520})
    save(CFG / "contract.json", contract)
    assert not validate_contract(contract, config, execution=True)
    negative = []
    for field, val in (("seed", 20261102), ("ROI_weights", True)):
        bad = copy.deepcopy(contract)
        bad[field] = val
        assert validate_contract(bad, config)
        negative.append(field)
    for field, val in (("epochs", 21), ("max_optimizer_steps", 521), ("warmup_steps", 0)):
        bad = copy.deepcopy(contract)
        bad["stage_D"][field] = val
        assert validate_contract(bad, config)
        negative.append(field)
    save(OUT / "contract_negative_checks.json", {"rejected": negative, "optimizer_steps": 0})
    protected = {}
    for directory in ("results/development_pilot_v1", "models/development_pilot_v1", "configs/development_pilot_v1",
                      "results/roi_weighted_development_v1", "models/roi_weighted_development_v1", "configs/roi_weighted_development_v1",
                      "results/development_pilot_B_export_v1", "results/roi_weighted_C_export_v1", "results/semantic10_smoke_v1",
                      "models/semantic10_smoke_v1", "results/semantic10_debug_export_v1", "models/semantic10_debug_export_v1",
                      "results/B_C_final_review_v1"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file():
                protected[str(path.relative_to(ROOT))] = sha(path)
    for path in (ROOT / "models").glob("*"):
        if path.is_file():
            protected[str(path.relative_to(ROOT))] = sha(path)
    protected.update(frozen["live_bindings"])
    save(OUT / "protected_before.json", protected)
    save(OUT / "contract_at_preflight.json", contract)
    print(json.dumps({"preflight_pass": True, "contract_body_sha256": body_hash(contract), "D_initial_B_exact": True,
        "D_E_4tensor_initial_exact": True, "E_loaded_actual_ADE_non_output": True, "optimizer_steps": 0,
        "protected_file_count": len(protected)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

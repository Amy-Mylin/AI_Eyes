"""冻结E保留初始化对照，并复用上一轮已执行训练代码的其余流程。"""

import ast
import copy
import importlib.metadata as metadata
import json
from pathlib import Path

from semantic13_smoke_v1 import verify_inputs

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/e13_preserved_development_v1"
OUT = ROOT / "results/e13_preserved_development_v1"
MODELS = ROOT / "models/e13_preserved_development_v1"
ENGINE = ROOT / "app/e13_preserved_development_v1.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    if any(p.exists() for p in [CFG, OUT, MODELS, ENGINE]):
        raise FileExistsError("已有本轮准备或运行，不覆盖")
    old_path = ROOT / "configs/semantic13_development_v1/contract.json"
    original = read(old_path)
    verify_inputs(original)
    assert {k: metadata.version(k) for k in original["software"]} == original["software"]
    gate_path = ROOT / "results/e13_initialization_probe_v1/result.json"
    gate = read(gate_path)
    assert gate["initialization_gate_passed"] and gate["new_optimizer_steps"] == 0
    assert gate["source_E_sha256"] == original["E_baseline"]["sha256"]
    assert sha(ROOT / gate["checkpoint"]) == gate["checkpoint_sha256"]
    source = ROOT / "results/semantic13_development_v1/executed_source.py"
    assert sha(source) == "38091c629bf6d69d69d6c726ee48feb63617d41144ca47c8d3bded9366e749ab"
    assert read(ROOT / "results/semantic13_development_v1/result.json")["completed"]
    config = copy.deepcopy(original)
    reference = ROOT / "results/semantic13_development_v1/E_parent_reference/metrics.json"
    config.update(
        purpose="single_E_preserved_initialization_comparison",
        execution_basis="用户对保留E能力再学细类的路径明确回复：好的，继续；沿用已审32张及同一600步开发预算",
        initialization="E_project_trained_state_preserved_then_expand13",
        initialization_checkpoint={"path": gate["checkpoint"], "sha256": gate["checkpoint_sha256"],
                                   "gate_path": gate_path.relative_to(ROOT).as_posix(), "gate_sha256": sha(gate_path)},
        previous_fresh_contract={"path": old_path.relative_to(ROOT).as_posix(), "sha256": sha(old_path)},
        previous_fresh_result={"path": "results/semantic13_development_v1/result.json",
                               "sha256": sha(ROOT / "results/semantic13_development_v1/result.json")},
        E_reference_metrics={"path": reference.relative_to(ROOT).as_posix(), "sha256": sha(reference)},
        prior_project_optimizer_steps=520, new_optimizer_step_budget=600,
        total_project_history_note="继承E的520步，另做600步；与fresh600不同总项目训练历史，不作同总训练量因果结论",
        initial_parent_mask_gate="全32图，与上轮E相同预处理/连续恢复后，回并原图硬分类必须逐像素相同",
    )
    config["E_baseline"]["new_E_forwards"] = 0
    fixed = ["seed", "epochs", "max_optimizer_steps", "batch", "long_side", "stride", "warmup_epochs",
             "warmup_steps", "full_network_steps", "warmup_parameter_keys", "lr", "weight_decay", "loss",
             "class_weights", "roi_weights", "augmentation", "train_ids", "seen_dev_ids", "items"]
    assert all(config[k] == original[k] for k in fixed)
    text = source.read_text(encoding="utf-8")
    text = text.replace('"""十三类单候选开发小试：固定20轮600步，分组报告，保护庭院素材。"""',
                        '"""E保留初始化的受控开发对照；其余流程源自上轮已执行代码。"""', 1)
    text = text.replace('configs/semantic13_development_v1', 'configs/e13_preserved_development_v1')
    text = text.replace('OUT = ROOT / "results/semantic13_development_v1"', 'OUT = ROOT / "results/e13_preserved_development_v1"')
    text = text.replace('MODELS = ROOT / "models/semantic13_development_v1"', 'MODELS = ROOT / "models/e13_preserved_development_v1"')
    text = text.replace('from semantic13_smoke_v1 import pair, verify_inputs',
                        'from semantic13_smoke_v1 import pair, verify_inputs as verify_basic_inputs')
    begin, end = text.index('def prepare():'), text.index('def summarize(cm):')
    verification = '''def verify_inputs(config):
    verify_basic_inputs(config)
    init = config["initialization_checkpoint"]
    assert sha(ROOT / init["path"]) == init["sha256"]
    assert sha(ROOT / init["gate_path"]) == init["gate_sha256"]
    assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
    assert sha(ROOT / config["E_reference_metrics"]["path"]) == config["E_reference_metrics"]["sha256"]


'''
    text = text[:begin] + verification + text[end:]
    anchor = '        model.to("cuda").float()\n'
    assert text.count(anchor) == 1
    initialization = '''        # 架构构造后以已过门槛的E整套状态覆盖，不沿用随机输出初态。
        init = torch.load(ROOT / config["initialization_checkpoint"]["path"], map_location="cpu", weights_only=False)
        assert init["source_E_sha256"] == config["E_baseline"]["sha256"]
        assert init["row_mapping"] == list(range(10)) + [5, 5, 8]
        model.load_state_dict(init["state_dict"], strict=True)
        assert all(torch.equal(v, init["state_dict"][k]) for k, v in model.state_dict().items())
        result["pretrained_copy"]["role"] = "architecture_construction_before_E_state_override"
        result["initialization"] = config["initialization"]
        result["prior_project_optimizer_steps"] = 520
        result["E_expanded_state_exact"] = True
        del init
'''
    text = text.replace(anchor, initialization + anchor)
    begin = text.index('        E_path = ROOT / config["E_baseline"]["checkpoint"]')
    end = text.index('        epoch_rows = []', begin)
    baseline_reuse = '''        E_path = ROOT / config["E_baseline"]["checkpoint"]
        assert sha(E_path) == config["E_baseline"]["sha256"]
        # 同一批数据和GT复用32份E输出；只检查新初始化，不重跑E推理。
        reference_dir = (ROOT / config["E_reference_metrics"]["path"]).parent
        differences = []
        for item in config["items"]:
            old_path = reference_dir / f"{item['id']}.png"
            old = np.asarray(Image.open(old_path))
            new = np.asarray(Image.open(OUT / "initial13" / f"{item['id']}.png"))
            assert old.shape == new.shape
            differences.append({"id": item["id"], "different_pixels": int((old != BACK[new]).sum()),
                                "original_pixels": int(old.size), "E_prediction_sha256": sha(old_path)})
        save(OUT / "initial_parent_gate.json", {"rows": differences,
             "passed": all(x["different_pixels"] == 0 for x in differences)})
        assert all(x["different_pixels"] == 0 for x in differences), "初态父类硬分类未保住，停止在更新前"
        result["initial_parent_gate_all32"] = True
        result["reused_E_predictions"] = 32
        # 与前轮构造相同E模型以保留训练开始前的随机数消耗，不作前向。
        E_ckpt = torch.load(E_path, map_location="cpu", weights_only=False)
        E = build(10, E_ckpt["yaml"])
        E.load_state_dict(E_ckpt["state_dict"], strict=True)
        del E, E_ckpt
        torch.cuda.empty_cache()
'''
    text = text[:begin] + baseline_reuse + text[end:]
    text = text[:text.index('if __name__ == "__main__":')] + 'if __name__ == "__main__":\n    run()\n'
    ast.parse(text)
    ENGINE.write_text(text, encoding="utf-8")
    CFG.mkdir(parents=True)
    OUT.mkdir(parents=True)
    save(CFG / "contract.json", config)
    save(OUT / "preparation.json", {"passed": True, "same_data_and_training_settings": fixed,
         "training_budget": 600, "train_images": 30, "seen_dev_images": 2, "independent_test": 0,
         "new_E_forwards": 0, "source_engine_sha256": sha(source), "generated_engine_sha256": sha(ENGINE),
         "contract_sha256": sha(CFG / "contract.json"), "actual_software_matches": True,
         "source_changes": ["output directories", "E full-state initialization and verification",
                            "reuse E reference and all32 initial mask gate", "remove prior preparation/CLI"]})
    print(json.dumps({"prepared": True, "initialization": config["initialization"],
                      "max_steps": 600, "train": 30, "seen_dev": 2}, ensure_ascii=False))


if __name__ == "__main__":
    main()

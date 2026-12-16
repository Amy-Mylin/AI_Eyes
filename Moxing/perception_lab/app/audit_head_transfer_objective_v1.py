"""只读审计头迁移与训练目标，并复用R1原生PNG；不训练或推理真实图。"""

import copy
import hashlib
import importlib.metadata as metadata
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from e13_newrows_development_v1 import verify_inputs
from e13_preserved_development_v1 import HEAD, ROOT, read, save, sha

OUT = ROOT / "results/head_transfer_objective_audit_v1"
R1 = ROOT / "results/pretrain_source_R1_v1"
IDS = ["C03", "C05", "C14", "C17", "X01", "X04", "X14", "X17"]
GROUPS = {
    "chair_related": {"target_id": 10, "source": {19: "chair", 30: "armchair", 75: "swivel chair"}},
    "tree_related": {"target_id": 12, "source": {4: "tree", 72: "palm"}},
    "person_related": {"target_id": 6, "source": {12: "person"}},
    "stairs_related": {"target_id": 3, "source": {53: "stairs", 59: "stairway", 121: "step"}},
}


def describe_source(obj):
    text = inspect.getsource(obj)
    path = Path(inspect.getsourcefile(obj))
    _, start = inspect.getsourcelines(obj)
    return {"path": path.relative_to(ROOT).as_posix(), "file_sha256": sha(path),
            "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "start_line": start, "end_line": start + len(text.splitlines()) - 1}


def rate(n, d):
    return float(n / d) if d else None


def measure(pred, truth, group):
    valid = truth != 255
    positive = truth == group["target_id"]
    selected = np.isin(pred, list(group["source"])) & valid
    tp = int((selected & positive).sum())
    gt, output = int(positive.sum()), int(selected.sum())
    return {"target_GT_pixels": gt, "native_group_pixels_on_valid_GT": output, "TP": tp,
            "FP": output - tp, "FN": gt - tp, "target_coverage": rate(tp, gt),
            "precision_with_taxonomy_caveat": rate(tp, output), "valid_GT_pixels": int(valid.sum()),
            "selected_pixels_by_project_GT_0_to_12": np.bincount(truth[selected], minlength=13).tolist()}


def main():
    assert not OUT.exists(), "已审计过，不覆盖或重复构造"
    config_path = ROOT / "configs/e13_newrows_development_v1/contract.json"
    config = read(config_path)
    verify_inputs(config)
    protected_hash = sha(ROOT / config["protected_sources"]["path"])
    old_result_path = ROOT / "results/e13_newrows_development_v1/result.json"
    old_result_hash = sha(old_result_path)
    OUT.mkdir(parents=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics.nn.tasks import BaseModel, SemanticSegmentationModel
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
    from ultralytics.utils.loss import SemanticSegmentationLoss
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    code = {name: describe_source(obj) for name, obj in {
        "BaseModel._remap_cls_by_names": BaseModel._remap_cls_by_names,
        "DetectionTrainer.set_model_names_for_load": DetectionTrainer.set_model_names_for_load,
        "SemanticSegmentationTrainer.get_model": SemanticSegmentationTrainer.get_model,
        "SemanticSegmentationModel.__init__": SemanticSegmentationModel.__init__,
        "SemanticSegmentationLoss": SemanticSegmentationLoss,
    }.items()}
    audit = {"completed": False, "software": {k: metadata.version(k) for k in config["software"]},
        "key_code": code, "script_sha256": sha(Path(__file__)), "new_optimizer_steps": 0,
        "new_real_image_forwards": 0, "constructor_dummy_forward_calls": [],
        "model_saved": False, "schema_changed": False, "data": {"approved": 38, "train": 36, "seen_dev": ["X01", "X14"], "test": 0},
        "contract_sha256": sha(config_path), "implementation_contradictions": [], "cache_gaps": []}
    try:
        manifest_path = R1 / "artifact_manifest.json"
        artifacts = {str(Path(r["path"])): r for r in read(manifest_path)}
        def verify_cached(path):
            key = str(path.relative_to(ROOT))
            assert key in artifacts and sha(path) == artifacts[key]["sha256"], key
        metadata_path, bindings_path = R1 / "ADE150_model.json", R1 / "input_bindings.json"
        verify_cached(metadata_path)
        verify_cached(bindings_path)
        native = read(metadata_path)
        names = {int(k): v for k, v in native["original_names"].items()}
        assert len(names) == native["classes"] == 150
        for group in GROUPS.values():
            assert all(names[i] == name for i, name in group["source"].items())
        assert names[17] == "plant" and names[69] == "bench" and names[41] == "box"
        source_path = ROOT / native["path"]
        assert sha(source_path) == native["sha256"] == config["source"]["sha256"]
        checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
        source = (checkpoint.get("ema") or checkpoint["model"]).float().cpu()
        assert source.names == names
        trainer = object.__new__(SemanticSegmentationTrainer)
        chinese = {int(k): v for k, v in config["names"].items()}
        trainer.data = {"nc": 13, "channels": 3, "names": chinese}
        trainer.args = SimpleNamespace(cls_remap=True)
        original_forward = BaseModel.forward
        def record_dummy(self, x, *args, **kwargs):
            assert isinstance(x, torch.Tensor) and x.device.type == "cpu"
            assert tuple(x.shape) == (1, 3, 256, 256) and torch.count_nonzero(x) == 0, "只允许构造器零张量"
            audit["constructor_dummy_forward_calls"].append({"shape": list(x.shape), "device": "cpu", "all_zero": True})
            return original_forward(self, x, *args, **kwargs)
        BaseModel.forward = record_dummy
        try:
            model = trainer.get_model(cfg=copy.deepcopy(source.yaml), verbose=False)
            before = {k: model.state_dict()[k].clone() for k in HEAD}
            source_state = source.state_dict()
            matched_chinese = {k: sk for k, v in chinese.items() for sk, sv in names.items() if v.strip().lower() == sv.strip().lower()}
            assert not matched_chinese and model.names == chinese
            model.load(source, verbose=False)
            assert all(torch.equal(model.state_dict()[k], before[k]) for k in HEAD)
            same_features = [k for k in model.state_dict() if k not in HEAD]
            assert len(same_features) == 360 and all(torch.equal(model.state_dict()[k], source_state[k]) for k in same_features)
            # 技术别名只用于验证官方逐行复制；不写schema，也不导出候选。
            alias = {i: f"__audit_unmatched_{i}__" for i in range(13)}
            alias.update({1: "road", 6: "person", 10: "chair", 12: "tree"})
            trainer.data["names"] = alias
            trainer.set_model_names_for_load(model)
            model.load(source, verbose=False)
            mapping = {1: 6, 6: 12, 10: 19, 12: 4}
            row_checks = [{"key": key, "target": target, "source": origin,
                           "exact": bool(torch.equal(model.state_dict()[key][target], source_state[key][origin]))}
                          for key in sorted(HEAD) for target, origin in mapping.items()]
            assert all(x["exact"] for x in row_checks)
            assert all(torch.equal(model.state_dict()[k], source_state[k]) for k in same_features)
            unmatched = [i for i in range(13) if i not in mapping]
            assert all(torch.equal(model.state_dict()[k][unmatched], before[k][unmatched]) for k in HEAD)
            audit["CPU_transfer_verification"] = {"passed": True, "target_models_constructed": 1,
                "same_model_reloaded_for_alias_check": True, "chinese_names_cls_remap_true_matches": matched_chinese,
                "chinese_head_unchanged": True, "feature_state_tensors_exact": 360,
                "alias_target_names": alias, "alias_row_mapping": mapping, "head_row_checks": row_checks,
                "unmatched_rows_remain_random": True, "alias_is_semantic_adoption": False,
                "limitation": "strip/lower同名逐行复制，不翻译、不合并chair/armchair/swivel chair，技术alias不保存"}
        finally:
            BaseModel.forward = original_forward
        assert len(audit["constructor_dummy_forward_calls"]) == 1
        del model, source, checkpoint
        bindings = {r["id"]: r for r in read(bindings_path)}
        samples = []
        for sid in IDS:
            item = next(x for x in config["items"] if x["id"] == sid)
            binding = bindings[sid]["files"]["image"]
            image_path, prediction_path = ROOT / item["image"], R1 / "ADE150" / f"{sid}.png"
            try:
                verify_cached(prediction_path)
                assert sha(image_path) == binding["sha256"] == sha(ROOT / binding["path"])
                truth = np.asarray(Image.open(ROOT / item["mask"]))
                prediction = np.asarray(Image.open(prediction_path))
                assert truth.shape == prediction.shape == (Image.open(image_path).height, Image.open(image_path).width)
                assert prediction.dtype == np.uint8 and set(np.unique(prediction)) <= set(range(150))
            except (AssertionError, FileNotFoundError) as error:
                audit["cache_gaps"].append({"id": sid, "error": repr(error), "rerun_R1": False})
                continue
            samples.append({"id": sid, "current_group": item["group"], "image_sha256": sha(image_path),
                "current_GT_sha256": item["binding"]["mask"], "original_prediction_sha256": sha(prediction_path),
                "working_hw": list(truth.shape), "paper_box_GT_pixels": int((truth == 11).sum()),
                "groups": {name: measure(prediction, truth, group) for name, group in GROUPS.items()}})
        totals = {}
        for name in GROUPS:
            entries = [x["groups"][name] for x in samples]
            total = {k: sum(x[k] for x in entries) for k in ["target_GT_pixels", "native_group_pixels_on_valid_GT", "TP", "FP", "FN", "valid_GT_pixels"]}
            total.update(target_coverage=rate(total["TP"], total["target_GT_pixels"]),
                         precision_with_taxonomy_caveat=rate(total["TP"], total["native_group_pixels_on_valid_GT"]))
            totals[name] = total
        audit["R1_cache_recount"] = {"native_groups_fixed_before_counting": GROUPS, "samples": samples, "totals": totals,
            "artifact_manifest_sha256": sha(manifest_path), "input_bindings_sha256": sha(bindings_path),
            "metadata_sha256": sha(metadata_path), "new_R1_forwards": 0, "raw_logits_used": False,
            "paper_box_GT_pixels": sum(x["paper_box_GT_pixels"] for x in samples), "paper_box_score": None,
            "cross_150_to_13_miou_computed": False,
            "limits": "原生相关组的局部GT覆盖/FP诊断，不是等价taxonomy映射或独立验收；bench69不属项目椅子，plant17不全属树，box41不等于纸箱11"}
        audit["target_contract"] = {
            "ten_class_ancestors": "E原5为静态实体（含椅子/纸箱），8为植被（含树木）；已训练520步",
            "current13": {"5": "其他静态实体，排除已确认椅子10/纸箱11", "8": "其他植被，排除已确认树木12",
                          "10": "椅子可见部件，含扶手/转椅等需对应项目范围，bench不自动纳入", "11": "纸箱，不能用ADE box材质未知类直接替代",
                          "12": "已确认树干/根/枝等局部可见监督，不把plant或所有树冠当确定GT"},
            "implementation_tension": "当前数据把5/8改成残余类；最新优化却冻结E粗父类5/8行，不允许它们直接学习排除新增子类。新增子类只可提高自身分数竞争。",
            "not_a_label_bug_claim": "这是目标语义与冻结优化约束的张力，不是标签故意父子混用；不证明数学上绝不可能学会",
            "source_code": [{"path": f"app/{p}", "sha256": sha(ROOT / "app" / p)} for p in ["semantic13_annotation_pilot_v1.py", "semantic13_expansion_v1.py"]],
            "actual_cls_remap_false": "fresh及E祖先构造器使用cls_remap=False，目标names在原生weights.load时为默认数字；后改中文names不追溯迁移原生细类。最新候选直接strict载入E扩展state。",
        }
        audit["head_history"] = []
        for name, stem, description in [
            ("fresh13_600", "semantic13_development_v1", "同源ADE特征360状态匹配；4最终输出tensor随机初始化，再训练600步；非原生细类头保留"),
            ("E_preserved13_600", "e13_preserved_development_v1", "整套E已训520步状态；0～9逐值复制，新10/11复制E5，新12复制E8，再新训600步"),
            ("E_newrows13_720", "e13_newrows_development_v1", "与前轮相同E扩展初态；仅四输出tensor新10/11/12可更新720步，旧5/8等行及特征冻结；非从失败600步续训")]:
            c, r = ROOT / f"configs/{stem}/contract.json", ROOT / f"results/{stem}/result.json"
            audit["head_history"].append({"name": name, "head_source": description, "contract_sha256": sha(c),
                "result_sha256": sha(r), "result_checkpoint_sha256": read(r)["checkpoint_sha256"],
                "objective": "13类互斥CE/Dice单头，10/11→5、12→8只作父类评价回并，不在GT混用父子标签"})
        audit["loss_contract"] = {
            "implementation": "本地SemanticSegmentationLoss，主CE+主Dice+0.4 aux CE，再乘batch_size=1",
            "ignore": "CE ignore_index=255；Dice仅valid像素构造softmax统计与target；所有255排除",
            "CE_denominator": "未加权时valid像素数；有权重时sum(weight[target])仅对valid目标累加；不是整图像素或未加权分母",
            "Dice": "所有13类平均，(2*intersection+1)/(pred_sum+target_sum+1)，无CE类权重；即使某类无GT也参与本图Dice平均",
            "aux": "训练时aux logits独立使用同一CE与分母，乘0.4；没有aux Dice",
            "resize": "预测logits双线性放大到输入mask尺寸align_corners=False；forward未调用_resize_masks缩小GT",
            "current_CE_weights": config["class_weights"], "weights_from_seen_dev": False,
            "class_weight_derivation": config["class_weight_derivation"],
        }
        verify_inputs(config)
        assert sha(old_result_path) == old_result_hash and sha(ROOT / config["protected_sources"]["path"]) == protected_hash
        audit.update(completed=True, cache_counted=len(samples), original38_bindings_unchanged=True,
            latest720_result_unchanged=True, E_checkpoint_unchanged=True, protected_scene_registry_unchanged=True,
            no_real_image_forward_enforced=True, second_training_started=False)
    except BaseException as error:
        audit["error"] = repr(error)
        save(OUT / "audit.json", audit)
        raise
    save(OUT / "audit.json", audit)
    table = ["|图|相关组→项目目标|GT像素|TP|FP|覆盖率|", "|---|---|---:|---:|---:|---:|"]
    for sample in samples:
        for name, row in sample["groups"].items():
            coverage = "无GT" if row["target_coverage"] is None else f"{row['target_coverage']:.2%}"
            table.append(f"|{sample['id']}|{name}→{GROUPS[name]['target_id']}|{row['target_GT_pixels']:,}|{row['TP']:,}|{row['FP']:,}|{coverage}|")
    report = """# 头迁移与目标契约审计

本次零训练、零新增真实图前向；CPU只构造一个13类模型，内部有1次1×3×256×256全零dummy-forward作stride检查，已单列计数。没有保存alias模型、改schema/标签/默认或启动第二项训练。当前38已审、36训练＋X01/X14已看开发2、独立test0。

本地固定Ultralytics版本、关键方法所在文件SHA/方法源码SHA与行号见audit.json的key_code。官方本地实现确实支持SemanticSegment classifier/aux_head的weight/bias四tensor按名字迁移，但仅strip/lower一对一同名，不翻译或自动合并细类。当前中文13 names即使cls_remap=True也0匹配；CPU实际加载后四输出tensor保持随机原值，360个同形特征/BN状态全部逐值复制。随后仅在同一临时模型上设置技术英文alias road1/person6/chair10/tree12，16项主/aux weight/bias行比较均与原road6/person12/chair19/tree4逐值相同，未匹配行保持原随机值。此检查不证明chair单行能代表全部项目椅子。

三轮头来源不同：fresh13保留ADE同形特征但随机四输出tensor；E保留轮复制E已训520步的旧0～9，并10/11←5、12←8，再训练600步；最新720轮从同一E扩展初态开始，只更新新三行。它们都没有直接保留ADE原生chair/tree/person输出行。完整来源、合同与权重摘要见head_history。

数据定义已把5/8变为排除椅子/纸箱或树木的残余类；最新权重仍冻结E的粗父类5/8，不能直接调整其分数以匹配残余定义，新增类只能靠自身分数竞争。这是目标语义与优化约束的张力，不是标签故意父子混用，也不等于数学上不可能学会。主CE+Dice+0.4辅助CE及ignore255、CE加权有效像素分母均与本轮声明一致，未发现相反实现；Dice不使用CE类权重，且所有13类参与本图平均。

R1只重计已存8份ADE150 PNG。按artifact_manifest核PNG/metadata/input_bindings，并将原工作图SHA/尺寸与最新38图合同匹配；使用当前13类已审有效GT。相关组事先固定：chair={19,30,75}，tree={4,72 palm}，person={12}，stairs-related={53,59,121}。plant17不全作树、bench69不作椅子、box41不作纸箱。stairs等仅为相关组，定义不保证完全一致；没有任意150→13全图mIoU，也不是独立质量验收。本8图纸箱GT为0，无法评价纸箱。

""" + "\n".join(table) + "\n\n复现命令（工程根目录）：`.venv/Scripts/python.exe app/audit_head_transfer_objective_v1.py`。结果目录存在时脚本拒绝覆盖；本次没有R1重跑、真实图模型推理、依赖安装或训练。详细FP在当前0～12 GT上的分解、分母、来源摘要与技术行复制检查均在audit.json。\n"
    (OUT / "审计报告.md").write_text(report, encoding="utf-8")
    print({"completed": True, "cache_images": len(samples), "real_image_forwards": 0,
           "constructor_dummy_forwards": 1, "optimizer_steps": 0, "totals": totals})


if __name__ == "__main__":
    main()

"""同n原ADE特征：仅人物输出行是否继承的有界A/B准备与数值门槛。"""

import copy
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer

from e13_preserved_development_v1 import ROOT, HEAD, read, save, sha
from semantic13_smoke_v1 import pair
from parent5_fit_probe_v1 import continuous


def main():
    directory = ROOT / "configs/native_person_ab_v1"
    output = ROOT / "results/native_person_ab_v1"
    models = ROOT / "models/native_person_ab_v1"
    assert not any(p.exists() for p in (directory, output, models)), "不覆盖已有实验"
    for p in (directory, output, models):
        p.mkdir(parents=True)
    source_info = read(ROOT / "configs/semantic13_development_v1/contract.json")["source"]
    assert sha(ROOT / source_info["path"]) == source_info["sha256"]
    base = read(ROOT / "configs/n_diversity48_refine_v1_r2/contract.json")
    assert len(base["items"]) == 48
    source = YOLO(str(ROOT / source_info["path"]), task="semantic").model.cpu().float().eval()
    assert source.names[12].strip().lower() == "person"
    torch.manual_seed(20261101)
    trainer = object.__new__(SemanticSegmentationTrainer)
    trainer.data = {"nc": 13, "channels": 3, "names": base["names"]}
    trainer.args = SimpleNamespace(cls_remap=False)
    target = trainer.get_model(cfg=copy.deepcopy(source.yaml), verbose=False).cpu().float()
    native = source.state_dict()
    state = target.state_dict()
    # 不依赖中文/英文名称自动匹配，也不平均多类权重。
    for key in state:
        if key not in HEAD:
            assert key in native and state[key].shape == native[key].shape
            state[key].copy_(native[key])
    a_state = {k: v.clone() for k, v in state.items()}
    b_state = {k: v.clone() for k, v in a_state.items()}
    for key in HEAD:
        assert a_state[key].shape[0] == 13 and native[key].shape[0] == 150
        b_state[key][6].copy_(native[key][12])
    others = [i for i in range(13) if i != 6]
    for key in a_state:
        if key in HEAD:
            assert torch.equal(a_state[key][others], b_state[key][others])
            assert torch.equal(b_state[key][6], native[key][12])
        else:
            assert torch.equal(a_state[key], b_state[key]) and torch.equal(a_state[key], native[key])
    for arm, values in (("A", a_state), ("B", b_state)):
        torch.save({"state_dict": values, "yaml": copy.deepcopy(target.yaml), "names": base["names"],
                    "source": source_info, "person_source_row": 12 if arm == "B" else None,
                    "role": "matched_initialization_not_deployment"}, models / f"{arm}_initial.pt")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    item = next(x for x in base["items"] if x["id"] == "X14")
    array, _, transform = pair(item)
    x = torch.from_numpy(array).to("cuda")
    truth = np.asarray(Image.open(ROOT / item["mask"]))
    gates, metrics = {}, {}
    source_raw = None
    for label, current, values, channel in (("source150", source, None, 12),
                                           ("B", target, b_state, 6), ("A", target, a_state, 6)):
        if values is not None:
            current.load_state_dict(values, strict=True)
        current.to("cuda").float().eval()
        # 仅开启末头的辅助输出；所有BN/Dropout保持eval，避免改变特征或随机性。
        current.model[-1].train()
        current.model[-1].export = False
        for module in current.modules():
            if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
                module.eval()
        with torch.inference_mode():
            raw = current(x)
        assert isinstance(raw, tuple) and len(raw) == 2
        if label == "source150":
            source_raw = [v[:, 12].clone() for v in raw]
        elif label == "B":
            for branch, reference, value in zip(("main", "aux"), source_raw, raw):
                difference = float((reference - value[:, 6]).abs().max())
                passed = torch.allclose(reference, value[:, 6], rtol=1e-4, atol=1e-5)
                gates[branch] = {"max_abs_difference": difference, "passed": passed,
                                 "rtol": 1e-4, "atol": 1e-5}
                assert passed, "人物原始logit迁移门槛未过，不开训"
        main = raw[0][0].cpu().numpy()
        predicted = continuous(main, transform).argmax(2)
        valid = truth != 255
        tp = int(((truth == 6) & (predicted == channel)).sum())
        fp = int((valid & (truth != 6) & (predicted == channel)).sum())
        metrics[label] = {"TP": tp, "FP": fp, "GT": int((truth == 6).sum())}
        current.cpu()
    save(output / "initialization_gate.json", {"passed": True, "same_other_state": True,
         "changed_only_four_output_tensors_row6": True, "raw_logit_gates": gates,
         "X14_initial_binary_person_metrics": metrics, "real_image_forwards": 3,
         "constructor_dummy_forwards": 1,
         "scope": "logits迁移不保证150到13竞争集合的概率或argmax保持"})
    for arm in ("A", "B"):
        config = copy.deepcopy(base)
        for key in ("resume_checkpoint", "resume_steps", "resume_lr_factor", "start_epoch",
                    "effective_backbone_lr", "effective_head_lr", "retry_reason"):
            config.pop(key, None)
        initial = models / f"{arm}_initial.pt"
        config.update(purpose=f"native_person_row_transfer_arm_{arm}",
                      initialization_checkpoint={"path": str(initial.relative_to(ROOT)), "sha256": sha(initial)},
                      native_source=source_info, epochs=40, max_steps=1840, evaluate_every=920,
                      max_real_forwards=1937, active_limit_seconds=1200,
                      lr_schedule="cosine", min_lr_factor=0.1, expected_train=46,
                      early_stop_on_fit=False, save_interval_checkpoints=False,
                      causal_scope="A/B only target6 final main+aux rows initialized from original ADE person12 or same random rows; 40epochs not convergence guarantee",
                      config_directory=f"configs/native_person_ab_v1/{arm}_run",
                      result_directory=f"results/native_person_ab_v1/{arm}",
                      weight_directory=f"models/native_person_ab_v1/{arm}",
                      initialization_gate={"path": str((output / 'initialization_gate.json').relative_to(ROOT)),
                                           "sha256": sha(output / "initialization_gate.json")})
        save(directory / f"{arm}_job.json", config)
    print({"gates": gates, "initial_person": metrics, "prepared": True})


if __name__ == "__main__":
    main()

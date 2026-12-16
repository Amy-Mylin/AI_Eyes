"""在已固定B初态上只增加chair/tree原生行初始化，按旧48图配对，避免混入新数据。"""

import copy
import os
from types import SimpleNamespace

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("YOLO_CONFIG_DIR", str(__import__("pathlib").Path(__file__).resolve().parents[1] / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer

from e13_preserved_development_v1 import ROOT, HEAD, read, save, sha
from semantic13_smoke_v1 import pair


def main():
    initial_path = ROOT / "models/native_person_ab_v1/G_initial.pt"
    config_path = ROOT / "configs/native_person_ab_v1/G_job.json"
    output = ROOT / "results/native_fine_G_gate_v1"
    assert not initial_path.exists() and not config_path.exists() and not output.exists()
    job = read(ROOT / "configs/native_person_ab_v1/B_job.json")
    b = torch.load(ROOT / job["initialization_checkpoint"]["path"], map_location="cpu", weights_only=False)
    source_info = job["native_source"]
    assert sha(ROOT / source_info["path"]) == source_info["sha256"]
    source = YOLO(str(ROOT / source_info["path"]), task="semantic").model.cpu().float().eval()
    mapping = {6: 12, 10: 19, 12: 4}
    for target, name in ((6, "person"), (10, "chair"), (12, "tree")):
        assert source.names[mapping[target]].strip().lower() == name
    native = source.state_dict()
    state = copy.deepcopy(b["state_dict"])
    for key in HEAD:
        for target in (10, 12):
            state[key][target].copy_(native[key][mapping[target]])
    for key in state:
        if key in HEAD:
            untouched = [i for i in range(13) if i not in (10, 12)]
            assert torch.equal(state[key][untouched], b["state_dict"][key][untouched])
            assert all(torch.equal(state[key][t], native[key][s]) for t, s in mapping.items())
        else:
            assert torch.equal(state[key], b["state_dict"][key])
    trainer = object.__new__(SemanticSegmentationTrainer)
    trainer.data = {"nc": 13, "channels": 3, "names": job["names"]}
    trainer.args = SimpleNamespace(cls_remap=False)
    target = trainer.get_model(cfg=copy.deepcopy(b["yaml"]), verbose=False).cpu().float()
    target.load_state_dict(state, strict=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    item = next(x for x in job["items"] if x["id"] == "X14")
    x = torch.from_numpy(pair(item)[0]).to("cuda")
    raws = []
    for model in (source, target):
        model.to("cuda").eval()
        model.model[-1].train()
        model.model[-1].export = False
        for module in model.modules():
            if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
                module.eval()
        with torch.inference_mode():
            value = model(x)
        assert len(value) == 2
        raws.append([a.detach().cpu() for a in value])
        model.cpu()
    gates = {}
    for t, s in mapping.items():
        gates[str(t)] = {}
        for branch, sr, tr in zip(("main", "aux"), raws[0], raws[1]):
            delta = float((sr[:, s] - tr[:, t]).abs().max())
            assert torch.allclose(sr[:, s], tr[:, t], rtol=1e-4, atol=1e-5)
            gates[str(t)][branch] = {"max_abs_difference": delta, "passed": True}
    output.mkdir()
    save(output / "gate.json", {"passed": True, "only_additional_target_rows": [10, 12],
        "person_and_all_other_B_initial_state_exact": True, "raw_gates": gates,
        "mapping": mapping, "real_image_forwards": 2, "constructor_dummy_forwards": 1,
        "semantic_boundary": "ADE chair/tree are initialization priors only; project labels remain authoritative; no box row, averaging, probability or argmax preservation"})
    torch.save({**b, "state_dict": state, "native_fine_mapping": mapping,
                "role": "matched_G_initialization_not_deployment"}, initial_path)
    assert not any(k in job for k in ("resume_checkpoint", "resume_steps"))
    job.update(purpose="native_person_chair_tree_row_transfer_G", trainable_policy="all",
        initialization_checkpoint={"path": str(initial_path.relative_to(ROOT)), "sha256": sha(initial_path)},
        initialization_gate={"path": str((output / "gate.json").relative_to(ROOT)), "sha256": sha(output / "gate.json")},
        config_directory="configs/native_person_ab_v1/G_run",
        result_directory="results/native_person_ab_v1/G", weight_directory="models/native_person_ab_v1/G",
        causal_scope="matched old B48 data/order/recipe/fresh optimizer; only target10 and12 output rows additionally copied from ADE chair19/tree4; joint initialization strategy effect, not per-row causality")
    save(config_path, job)
    print({"raw_gates": gates, "same_48_items": True, "prepared_G": True})


if __name__ == "__main__":
    main()

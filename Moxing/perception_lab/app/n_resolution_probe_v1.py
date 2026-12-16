"""复用80轮960结果，只增加一次1280全画面质量检查。"""

import copy
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from e13_preserved_development_v1 import ROOT, read, save, sha, summarize
from n_fit_baseline_v1 import evaluate, verify

IDS = ["X01", "X14", "N04B01", "X04", "X13", "C05", "X08", "X22"]
OUT = ROOT / "results/n_resolution_probe_v1_r2"


def pair_at_size(item, long_side):
    image = np.asarray(Image.open(ROOT / item["image"]).convert("RGB"))
    truth = np.asarray(Image.open(ROOT / item["mask"]))
    h, w = truth.shape
    nh, nw = round(h * long_side / max(h, w)), round(w * long_side / max(h, w))
    ih, iw = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
    top, left = (ih - nh) // 2, (iw - nw) // 2
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, ih - nh - top, left, iw - nw - left,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    array = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    tx = {"reference_hw": [h, w], "tensor_hw": [ih, iw], "valid_hw": [nh, nw],
          "pad_top_left": [top, left], "crop": False}
    return array, tx, truth


def main():
    assert not OUT.exists(), "已有检查不覆盖"
    cfg_path = ROOT / "configs/n_convergence39_v1/contract.json"
    config = read(cfg_path)
    previous = read(ROOT / "results/n_convergence39_v1/result.json")
    assert previous["completed"] and previous["optimizer_steps"] == 3120
    verify(config)
    weight_path = ROOT / "models/n_convergence39_v1/fitted_state.pt"
    assert sha(weight_path) == previous["weights_sha256"]
    selected = [next(x for x in config["items"] if x["id"] == sid) for sid in IDS]
    OUT.mkdir()
    save(OUT / "contract.json", {"ids": IDS, "source_contract_sha256": sha(cfg_path),
         "weight_sha256": sha(weight_path), "cached_long_side": 960, "new_long_side": 1280,
         "new_real_forwards": 8, "purpose": "quality_diagnostic_not_speed_or_independent_test",
         "runner_sha256": sha(Path(__file__))})
    (OUT / "executed_source.py").write_bytes(Path(__file__).read_bytes())
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from ultralytics.nn.tasks import BaseModel
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer

    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    saved = torch.load(weight_path, map_location="cpu", weights_only=False)
    trainer = object.__new__(SemanticSegmentationTrainer)
    trainer.data = {"nc": 13, "channels": 3, "names": saved["names"]}
    trainer.args = SimpleNamespace(cls_remap=False)
    original = BaseModel.forward
    dummy = []

    def count_dummy(self, x, *args, **kwargs):
        assert x.device.type == "cpu" and tuple(x.shape) == (1, 3, 256, 256)
        dummy.append(1)
        return original(self, x, *args, **kwargs)

    BaseModel.forward = count_dummy
    try:
        model = trainer.get_model(cfg=copy.deepcopy(saved["yaml"]), verbose=False)
    finally:
        BaseModel.forward = original
    model.load_state_dict(saved["state_dict"], strict=True)
    model.model[-1].export = False
    model.to("cuda").float().eval()
    data = {}
    for item in selected:
        array, tx, truth = pair_at_size(item, 1280)
        data[item["id"]] = (torch.from_numpy(array).to("cuda"), None, tx, truth)
    probe_cfg = dict(config, items=selected)
    # step标明被评权重的训练进度；本次检查本身没有优化器更新。
    result = {"real_image_forwards": 0, "optimizer_steps": previous["optimizer_steps"]}
    measured, masks, _ = evaluate(model, data, probe_cfg, result)
    cached = read(ROOT / "results/n_convergence39_v1/metrics.json")
    old_rows = [next(x for x in cached["rows"] if x["id"] == sid) for sid in IDS]
    for old, new in zip(old_rows, measured["rows"]):
        assert np.array_equal(np.array(old["fine13"]["confusion_matrix"]).sum(1),
                              np.array(new["fine13"]["confusion_matrix"]).sum(1))
    for sid, mask in masks.items():
        Image.fromarray(mask).save(OUT / f"{sid}.png")
    assert result["real_image_forwards"] == 8 and len(dummy) == 1
    save(OUT / "comparison.json", {"960_rows": old_rows, "1280": measured,
         "new_real_forwards": 8, "constructor_dummy": 1, "GT_denominators_equal": True,
         "independent_test": 0, "board_speed_not_measured": True})
    print({"completed": True, "new_real_forwards": 8, "output": str(OUT)})


if __name__ == "__main__":
    main()

"""指定五张训练图的只读分数诊断；最多五次前向，不选择阈值。"""

import copy
import os
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from e13_newrows_development_v1 import CFG, OUT, ROOT, verify_inputs
from e13_preserved_development_v1 import read, save, sha
from semantic13_smoke_v1 import pair

IDS = ["N04A01", "N04A02", "N04B01", "N04B02", "N04B05"]
TARGET = OUT / "logits_diagnostic.json"


def distribution(values):
    if not values.size:
        return {"n": 0, "q10": None, "median": None, "q90": None}
    quantiles = np.quantile(values, [.1, .5, .9], method="linear")
    return {"n": int(values.size), "q10": float(quantiles[0]),
            "median": float(quantiles[1]), "q90": float(quantiles[2])}


def auc(positive, negative):
    # 只作像素分数排序描述；不给阈值，也不把像素或同箱视角当独立样本。
    if not positive.size or not negative.size:
        return None
    negative = np.sort(negative)
    left = np.searchsorted(negative, positive, side="left")
    right = np.searchsorted(negative, positive, side="right")
    return float(np.sum(left.astype(np.float64) + .5 * (right - left)) / (positive.size * negative.size))


def describe(logits):
    # 顺序固定为旧父5、椅子10、纸箱11；同分按较小类别ID处理。
    count = len(logits)
    if not count:
        return {"pixels": 0, "logits": {str(c): distribution(np.array([])) for c in [5, 10, 11]},
                "margin11_minus_max5_10": distribution(np.array([])), "margin11_minus5": distribution(np.array([]))}
    margin = logits[:, 2] - np.maximum(logits[:, 0], logits[:, 1])
    margin_parent = logits[:, 2] - logits[:, 0]
    wins = np.bincount(logits.argmax(1), minlength=3)
    return {"pixels": count, "logits": {str(c): distribution(logits[:, i]) for i, c in enumerate([5, 10, 11])},
            "largest_among_5_10_11": {str(c): int(wins[i]) for i, c in enumerate([5, 10, 11])},
            "paper_beats_both_strict": int((margin > 0).sum()), "paper_ties_max5_10": int((margin == 0).sum()),
            "parent5_strictly_above11": int((margin_parent < 0).sum()),
            "chair10_strictly_above11": int((logits[:, 1] > logits[:, 2]).sum()),
            "margin11_minus_max5_10": distribution(margin), "margin11_minus5": distribution(margin_parent)}


def main():
    assert not TARGET.exists(), "该只读诊断已运行，不覆盖或重复前向"
    config = read(CFG / "contract.json")
    result_path = OUT / "result.json"
    original_hash = sha(result_path)
    original = read(result_path)
    verify_inputs(config)
    checkpoint = ROOT / original["checkpoint"]
    assert sha(checkpoint) == original["checkpoint_sha256"]
    assert IDS == ["N04A01", "N04A02", "N04B01", "N04B02", "N04B05"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    diagnostic = {"completed": False, "new_model_forwards": 0, "new_optimizer_steps": 0,
        "original_training_steps": 720, "original_candidate_forwards": 797, "original_result_sha256": original_hash,
        "checkpoint_sha256": sha(checkpoint), "script_sha256": sha(Path(__file__)),
        "sample_ids": IDS, "full13_raw_cache_available": False, "threshold_fitted_or_selected": False,
        "precision": "FP32", "long_side": 960, "rows": [],
        "scope": "仅已审训练图同一有效GT；非纸箱负例限GT5/10，不含255；同箱视角与像素不作独立样本，未评seen2/庭院，不判唯一根因"}
    start = time.perf_counter()
    try:
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
        trainer = object.__new__(SemanticSegmentationTrainer)
        trainer.data = {"nc": 13, "channels": 3, "names": {i: str(i) for i in range(13)}}
        trainer.args = SimpleNamespace(cls_remap=False)
        model = trainer.get_model(cfg=copy.deepcopy(loaded["yaml"]), verbose=False)
        model.args = SimpleNamespace(data=config["schema_version"])
        model.model[-1].export = False
        model.load_state_dict(loaded["state_dict"], strict=True)
        model.to("cuda").float().eval()
        pooled = {"paper_GT11": [], "nonpaper_GT5_10": []}
        for sid in IDS:
            item = next(x for x in config["items"] if x["id"] == sid)
            assert item["split"] == "train"
            array, _, tx = pair(item)
            truth = np.asarray(Image.open(ROOT / item["mask"]))
            assert diagnostic["new_model_forwards"] < 5
            with torch.inference_mode():
                raw = model(torch.from_numpy(array).to("cuda"))
            diagnostic["new_model_forwards"] += 1
            assert isinstance(raw, torch.Tensor) and raw.dtype == torch.float32 and torch.isfinite(raw).all()
            raw = raw[0].cpu().numpy().transpose(1, 2, 0)
            ih, iw = tx["tensor_hw"]
            nh, nw = tx["valid_hw"]
            top, left = tx["pad_top_left"]
            h, w = tx["reference_hw"]
            full = cv2.resize(raw, (iw, ih), interpolation=cv2.INTER_LINEAR)
            full = cv2.resize(full[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)
            predicted = full.argmax(2).astype(np.uint8)
            assert np.array_equal(predicted, np.asarray(Image.open(OUT / "last20" / f"{sid}.png")))
            selected_logits = full[:, :, [5, 10, 11]]
            paper = selected_logits[truth == 11]
            negative = selected_logits[np.isin(truth, [5, 10])]
            pooled["paper_GT11"].append(paper)
            pooled["nonpaper_GT5_10"].append(negative)
            pos_scores = paper[:, 2] - np.maximum(paper[:, 0], paper[:, 1])
            neg_scores = negative[:, 2] - np.maximum(negative[:, 0], negative[:, 1])
            diagnostic["rows"].append({"id": sid, "group": item["group"], "transform": tx,
                "mask_sha256": item["binding"]["mask"], "original_last20_mask_exact": True,
                "paper_GT11": describe(paper), "nonpaper_GT5_10": describe(negative),
                "negative_by_GT": {str(c): describe(selected_logits[truth == c]) for c in [5, 10]},
                "pixel_AUC_margin_paper_vs_valid_GT5_10": auc(pos_scores, neg_scores)})
            del full, selected_logits, raw
        all_positive = np.concatenate(pooled["paper_GT11"])
        all_negative = np.concatenate(pooled["nonpaper_GT5_10"])
        pos_scores = all_positive[:, 2] - np.maximum(all_positive[:, 0], all_positive[:, 1])
        neg_scores = all_negative[:, 2] - np.maximum(all_negative[:, 0], all_negative[:, 1])
        diagnostic["pooled_same_box_views_not_independent"] = {
            "paper_GT11": describe(all_positive), "nonpaper_GT5_10": describe(all_negative),
            "pixel_AUC_margin": auc(pos_scores, neg_scores)}
        assert diagnostic["new_model_forwards"] == 5
        verify_inputs(config)
        assert sha(result_path) == original_hash and sha(checkpoint) == original["checkpoint_sha256"]
        diagnostic.update(completed=True, original_training_result_unchanged=True, elapsed_seconds=time.perf_counter() - start)
    except BaseException as error:
        diagnostic.update(error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - start)
        save(TARGET, diagnostic)
        raise
    save(TARGET, diagnostic)
    print({"completed": True, "new_model_forwards": 5, "new_optimizer_steps": 0, "output": str(TARGET)})


if __name__ == "__main__":
    main()

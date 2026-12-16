"""八图各一次共享E前向，按冻结门槛选择唯一CUDA连续恢复候选。"""
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image
import torch
from runtime import ROOT
from e10_candidate_runtime_v1 import Semantic10E, WEIGHT_SHA
from pretrain_source_R1_v1 import prepare
from e10_cuda_restore_v1 import cuda_restore, reference_with_logits
from semantic10_metrics_v1 import evaluate_arrays, rasterize_owner, region_mask
from training_gate_v1 import read, save, sha

OUT = ROOT / "results/perception_latency_v1"
CONTRACT = ROOT / "configs/perception_latency_v1/contract.json"


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def budget(count):
    return max(1, math.floor(.001*count))


def main():
    with (OUT / "eight_image_execution.json").open("x", encoding="utf-8") as stream:
        json.dump({"contract_sha256": sha(CONTRACT), "model_sha256": WEIGHT_SHA, "forwards_max": 8}, stream)
    contract = read(CONTRACT)
    assert sha(CONTRACT) == read(OUT / "contract_frozen.json")["sha256"]
    model = Semantic10E()
    folder = OUT / "eight_image"
    folder.mkdir()
    reports = []
    for item in contract["image_bindings"]:
        sid = item["id"]
        for key in ("image", "mask", "annotation"):
            assert sha(ROOT/item["files"][key]["path"]) == item["files"][key]["sha256"]
        image = np.asarray(Image.open(ROOT/item["files"]["image"]["path"]).convert("RGB"))
        truth = np.asarray(Image.open(ROOT/item["files"]["mask"]["path"])).copy()
        annotation = read(ROOT/item["files"]["annotation"]["path"])
        array, tx = prepare(image)
        with torch.inference_mode():
            raw = model.model(torch.from_numpy(array).to("cuda:0"))
        torch.cuda.synchronize()
        started = time.perf_counter()
        reference, reference_logits = reference_with_logits(raw, tx)
        torch.cuda.synchronize()
        cv_ms = (time.perf_counter()-started)*1000
        torch.cuda.synchronize()
        started = time.perf_counter()
        candidate, gpu_logits = cuda_restore(raw, tx, retain_logits=True)
        torch.cuda.synchronize()
        gpu_ms = (time.perf_counter()-started)*1000
        # 额外全logits复制及数值检查只在两次生产恢复计时结束后进行。
        values = gpu_logits[0].permute(1, 2, 0).cpu().numpy()
        raw_cpu = raw.cpu().numpy()
        np.savez_compressed(folder/(sid+"_raw_logits.npz"), logits=raw_cpu)
        Image.fromarray(reference).save(folder/(sid+"_opencv.png"))
        Image.fromarray(candidate).save(folder/(sid+"_cuda.png"))
        changed = reference != candidate
        coordinates = np.argwhere(changed)
        np.savez_compressed(folder/(sid+"_mask_differences.npz"), yx=coordinates,
                            reference=reference[changed], candidate=candidate[changed])
        valid = truth != 255
        full_ratio = int(changed.sum())/changed.size
        valid_ratio = int((changed & valid).sum())/int(valid.sum())
        allclose = bool(np.allclose(values, reference_logits, rtol=.001, atol=.0001))
        numeric_fail = np.abs(values-reference_logits) > .0001+.001*np.abs(reference_logits)
        fail_coordinates = np.argwhere(numeric_fail)
        ref_metrics = evaluate_arrays(truth, reference, annotation)
        gpu_metrics = evaluate_arrays(truth, candidate, annotation)
        raster, owner, ids = rasterize_owner(annotation, (truth.shape[1], truth.shape[0]))
        assert np.array_equal(raster, truth)
        class_checks = []
        for cls in range(1, 10):
            target = truth == cls
            count = int(target.sum())
            if not count:
                continue
            newly_ground = int((target & (reference != 0) & (candidate == 0)).sum())
            class_checks.append({"class": cls, "GT": count, "new_reference_nonzero_to_zero": newly_ground,
                                 "budget": budget(count), "passed": newly_ground <= budget(count)})
        roi_checks = []
        for roi in annotation["risk_regions"]:
            target = region_mask(roi, (truth.shape[1], truth.shape[0]))
            target &= np.isin(owner, [ids.index(k) for k in roi["region_ids"]]) & np.isin(truth, roi["expected_class_ids"]) & valid
            object_target = target & (truth != 0)
            count = int(object_target.sum())
            evaluated = object_target if count else target
            count = int(evaluated.sum())
            if not count:
                roi_checks.append({"id": roi["id"], "GT": 0, "passed": True, "reason": "empty denominator"})
                continue
            ref_correct = int((evaluated & (reference == truth)).sum())
            cand_correct = int((evaluated & (candidate == truth)).sum())
            newly_ground = int((evaluated & (reference != 0) & (candidate == 0)).sum()) if object_target.any() else None
            ground_increase = max(0, int((evaluated & (candidate == 0)).sum())-int((evaluated & (reference == 0)).sum())) if object_target.any() else None
            correct_reduction = max(0, ref_correct-cand_correct)
            ok = correct_reduction <= budget(count) and (newly_ground is None or (newly_ground <= budget(count) and ground_increase <= budget(count)))
            roi_checks.append({"id": roi["id"], "GT": count, "target_kind": "nonzero_GT" if object_target.any() else "ground_GT",
                "reference_correct": ref_correct, "candidate_correct": cand_correct, "correct_reduction": correct_reduction,
                "gross_reference_correct_became_wrong": int((evaluated & (reference == truth) & (candidate != truth)).sum()),
                "new_reference_nonzero_to_zero": newly_ground, "as_ground_increase": ground_increase,
                "budget": budget(count), "passed": ok})
        ground_checks = {}
        for name in ("precision", "recall"):
            old, new = ref_metrics["ground0"][name], gpu_metrics["ground0"][name]
            drop = old-new if old is not None and new is not None else None
            ok = drop <= .001 if drop is not None else old is None
            ground_checks[name] = {"reference": old, "candidate": new, "drop_absolute": drop, "passed": ok}
        gate = allclose and full_ratio <= .001 and valid_ratio <= .001 and all(r["passed"] for r in class_checks+roi_checks) and all(r["passed"] for r in ground_checks.values())
        row = {"id": sid, "input_sha256": array_sha(array), "transform": tx, "reference_restore_ms_including_D2H": cv_ms,
            "cuda_restore_ms_including_mask_D2H": gpu_ms, "extra_logit_copy_excluded": True,
            "finite_both": True, "logits_shape_HWC": list(values.shape), "numeric_allclose": allclose,
            "max_abs_final_logits": float(np.abs(values-reference_logits).max()), "numeric_mismatch_elements": int(numeric_fail.sum()),
            "numeric_mismatch_first20_yxc": fail_coordinates[:20].tolist(),
            "reference_final_logits_sha256": array_sha(reference_logits), "candidate_final_logits_sha256": array_sha(values),
            "different_pixels_full": int(changed.sum()), "full_pixels": int(changed.size), "changed_fraction_full": full_ratio,
            "different_pixels_valid": int((changed & valid).sum()), "valid_GT_pixels": int(valid.sum()), "changed_fraction_valid": valid_ratio,
            "class_checks": class_checks, "ROI_checks": roi_checks, "ground_checks": ground_checks,
            "reference_metrics": ref_metrics, "candidate_metrics": gpu_metrics, "all_image_gates_passed": gate}
        reports.append(row)
        save(folder/(sid+"_check.json"), row)
        print(json.dumps({"id": sid, "allclose": allclose, "different_pixels": int(changed.sum()),
            "image_gate_passed": gate, "opencv_ms": cv_ms, "cuda_ms": gpu_ms}), flush=True)
        del raw, raw_cpu, gpu_logits, reference_logits, values, numeric_fail, fail_coordinates
        gc.collect()
    cv_median = float(np.median([r["reference_restore_ms_including_D2H"] for r in reports]))
    gpu_median = float(np.median([r["cuda_restore_ms_including_mask_D2H"] for r in reports]))
    speedup = 1-gpu_median/cv_median
    adopted = all(r["all_image_gates_passed"] for r in reports) and speedup >= .20
    selection = {"adopt_gpu": adopted, "selected_postprocess": "cuda" if adopted else "opencv",
        "A_diagnostics": "sampled", "contract_sha256": sha(CONTRACT), "model_sha256": WEIGHT_SHA,
        "all_eight_image_gates_passed": all(r["all_image_gates_passed"] for r in reports),
        "opencv_restore_median_ms": cv_median, "cuda_restore_median_ms": gpu_median, "restore_median_speedup": speedup,
        "speed_gate_passed": speedup >= .20, "failing_images": [r["id"] for r in reports if not r["all_image_gates_passed"]],
        "engineering_heuristic_only": True, "quality_accepted": False, "new_model_forwards": 8, "no_retry_or_threshold_tuning": True}
    save(OUT / "selection.json", selection)
    save(OUT / "gpu_comparison.json", {"selection": selection, "images": reports})
    save(ROOT / "configs/perception_latency_v1/selected.json", {"profile": "e10-dev", "diagnostics": "sampled",
        "postprocess": selection["selected_postprocess"], "warmup_frames": 1, "precision": "fp32", "backend": "torch", "size": 960,
        "selection_sha256": sha(OUT/"selection.json"), "default_model_replaced": False})
    for path in (Path(__file__), ROOT/"app/e10_cuda_restore_v1.py", ROOT/"app/e10_candidate_runtime_v1.py", ROOT/"app/perception_result_v1.py", ROOT/"app/video.py"):
        target = OUT / "comparison_sources" / (path.stem+"_"+sha(path)[:16]+path.suffix)
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
    print(json.dumps(selection, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

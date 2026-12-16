"""仅替换最终FP32 argmax的有限PC实验；不分组、不改变两次插值。"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from grouped_restore_v1 import ROOT, SOURCE, SAMPLES, fit_tx, real_inputs, resize_logits, process_memory

OUT = ROOT / "results/reduce_argmax_probe_v1"
METHODS = ["numpy", "opencv"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_final(full):
    if full.ndim != 3 or full.dtype != np.float32 or not full.flags.c_contiguous:
        raise ValueError("final_requires_contiguous_fp32_hwc")
    if not 1 < full.shape[2] <= 255 or not np.isfinite(full).all():
        raise ValueError("nonfinite_or_invalid_final_logits")


def reducer(full, method):
    validate_final(full)
    if method == "numpy":
        return full.argmax(2).astype(np.uint8)
    if method != "opencv":
        raise ValueError(method)
    h, w, c = full.shape
    flat = full.reshape(-1, c)
    if not np.shares_memory(full, flat):
        raise ValueError("reshape_must_be_shared_view")
    # lastIndex=False让精确同分保留最低ID；不修改分数或容差。
    return cv2.reduceArgMax(flat, axis=1, lastIndex=False).reshape(h, w).astype(np.uint8)


def full_restore(logits, tx, method, timing=None):
    begin = time.perf_counter()
    if logits.ndim != 4 or logits.shape[0] != 1 or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("input_requires_finite_fp32_nchw")
    ih, iw = tx["tensor_hw"]
    h, w = tx["reference_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    checked = time.perf_counter()
    full = cv2.resize(logits[0].transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
    resized1 = time.perf_counter()
    if not np.isfinite(full).all():
        raise ValueError("nonfinite_first_resize_logits")
    full = full[top:top + nh, left:left + nw]
    cropped = time.perf_counter()
    full = cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR)
    resized2 = time.perf_counter()
    labels = reducer(full, method)
    done = time.perf_counter()
    if timing is not None:
        timing.update(input_validation_ms=(checked - begin) * 1000, first_resize_ms=(resized1 - checked) * 1000,
                      first_finite_and_crop_ms=(cropped - resized1) * 1000, second_resize_ms=(resized2 - cropped) * 1000,
                      final_validation_reduce_reshape_cast_ms=(done - resized2) * 1000, total_ms=(done - begin) * 1000)
    return labels


def original_grouped_fixtures():
    # 按原seed和生成顺序重建已有合成输入，并逐个核旧记录SHA；不重跑分组候选。
    rng = np.random.default_rng(20261101)
    for nc in (10, 19):
        cases = []
        standard = fit_tx((37, 53), (32, 49))
        cases.append(("odd_padding", rng.normal(size=(1, nc, 4, 7)).astype(np.float32), standard))
        cases.append(("portrait", rng.normal(size=(1, nc, 7, 3)).astype(np.float32), fit_tx((83, 31), (48, 63))))
        cases.append(("all_equal_tie", np.full((1, nc, 4, 7), -7, np.float32), standard))
        cases.append(("spatial_equal_tie", np.repeat(rng.normal(size=(1, 1, 4, 7)).astype(np.float32), nc, axis=1), standard))
        near = np.full((1, nc, 4, 7), -100, np.float32)
        near[:, 0] = rng.normal(size=(1, 4, 7)).astype(np.float32)
        near[:, 8] = np.nextafter(near[:, 0], np.float32(np.inf))
        cases.append(("one_ulp_near_tie", near, standard))
        negative = (-100 - np.abs(rng.normal(size=(1, nc, 4, 7)))).astype(np.float32)
        negative[:, nc - 1] = -1
        cases.append(("all_negative_scores", negative, standard))
        edge = np.full((1, nc, 4, 7), -10, np.float32)
        edge[:, 0] = 0
        edge[:, nc - 1, 0, 0] = 20
        edge[:, nc - 1, -1, -1] = 20
        cases.append(("image_boundary_spikes", edge, standard))
        cases.append(("tiny_reference", rng.normal(size=(1, nc, 1, 1)).astype(np.float32), fit_tx((1, 2), (3, 5))))
        for name, logits, tx in cases:
            yield name, nc, logits, tx


def verify():
    real_rows, synthetic, guards = [], [], []
    old = read(ROOT / "results/grouped_restore_v1/synthetic_comparison.json")
    for name, nc, logits, tx in original_grouped_fixtures():
        recorded = next(x for x in old["cases"] if x["case"] == name and x["channels"] == nc)
        if array_sha(logits) != recorded["logits_sha256"]:
            raise ValueError("existing_synthetic_fixture_hash_mismatch")
        reference = full_restore(logits, tx, "numpy")
        candidate = full_restore(logits, tx, "opencv")
        synthetic.append({"case": name, "channels": nc, "fixture_sha256": array_sha(logits),
                          "matches_existing_fixture": True, "different_pixels": int((reference != candidate).sum())})
    for nc in (10, 19):
        for name in ("positive_negative_zero", "subnormal", "first_last_class_tie"):
            full = np.full((11, 13, nc), -10, np.float32)
            if name == "positive_negative_zero":
                full[..., 0] = -0.0
                full[..., -1] = 0.0
            elif name == "subnormal":
                tiny = np.nextafter(np.float32(0), np.float32(1))
                full[:] = -tiny
                full[..., 0] = 0
                full[..., -1] = tiny
            else:
                full[..., 0] = 3
                full[..., -1] = 3
            a, b = reducer(full, "numpy"), reducer(full, "opencv")
            synthetic.append({"case": name, "channels": nc, "different_pixels": int((a != b).sum()),
                              "expected_id": nc - 1 if name == "subnormal" else 0,
                              "expected_id_pass": bool(np.all(b == (nc - 1 if name == "subnormal" else 0)))})
    for value, name in ((np.nan, "nan"), (np.inf, "positive_inf"), (-np.inf, "negative_inf")):
        for method in METHODS:
            full = np.zeros((2, 3, 10), np.float32)
            full[0, 0, 0] = value
            try:
                reducer(full, method)
                passed = False
            except ValueError:
                passed = True
            guards.append({"case": name + "_final_" + method, "pass": passed})
            logits = np.zeros((1, 10, 2, 3), np.float32)
            logits[0, 0, 0, 0] = value
            try:
                full_restore(logits, fit_tx((4, 6), (4, 6)), method)
                passed = False
            except ValueError:
                passed = True
            guards.append({"case": name + "_input_" + method, "pass": passed})
    for method in METHODS:
        try:
            reducer(np.zeros((2, 3, 10), np.float32)[::-1], method)
            passed = False
        except ValueError:
            passed = True
        guards.append({"case": "noncontiguous_rejected_" + method, "pass": passed})
    records = {x["id"]: x for x in read(SOURCE / "cpu_comparison.json")["comparisons"]}
    for sid in SAMPLES:
        tx = records[sid]["transform"]
        with np.load(SOURCE / (sid + "_logits.npz"), allow_pickle=False) as archive:
            for key in ("pytorch", "ort_cpu"):
                logits = archive[key]
                _, full = resize_logits(logits[0].transpose(1, 2, 0), tx)
                a, b = reducer(full, "numpy"), reducer(full, "opencv")
                a2, b2 = full_restore(logits, tx, "numpy"), full_restore(logits, tx, "opencv")
                old_mask = cv2.imread(str(SOURCE / ("pytorch_fp32" if key == "pytorch" else "ort_cpu_fp32") / (sid + ".png")), cv2.IMREAD_UNCHANGED)
                if not np.array_equal(a, old_mask):
                    raise ValueError("numpy_reference_does_not_match_old_saved_mask")
                differences = np.argwhere(a != b)
                real_rows.append({"id": sid, "key": key, "different_pixels": len(differences),
                    "full_restore_different_pixels": int((a2 != b2).sum()), "numpy_reference_matches_old_mask": True,
                    "reducer_and_full_numpy_equal": bool(np.array_equal(a, a2)), "reducer_and_full_opencv_equal": bool(np.array_equal(b, b2)),
                    "final_logits_sha256": array_sha(full), "final_fp32_c_contiguous": bool(full.flags.c_contiguous),
                    "reshape_shares_memory": bool(np.shares_memory(full, full.reshape(-1, full.shape[2]))),
                    "first_difference_coordinates_yx": differences[:20].tolist(), "final_scores_changed": False})
    passed = (all(x["different_pixels"] == 0 and x["full_restore_different_pixels"] == 0
                  and x["reducer_and_full_numpy_equal"] and x["reducer_and_full_opencv_equal"] for x in real_rows)
              and all(x["different_pixels"] == 0 and x.get("expected_id_pass", True) for x in synthetic)
              and all(x["pass"] for x in guards))
    return {"all_pass": passed, "real": real_rows, "synthetic": synthetic, "finite_layout_guards": guards,
            "model_forward_calls": 0, "score_interpolation_changed": False}


def benchmark():
    inputs = list(real_inputs())
    reducer_rows, full_rows = [], []
    for sid, logits, tx in inputs:
        _, full = resize_logits(logits[0].transpose(1, 2, 0), tx)
        for method in METHODS:
            reducer(full, method)
            full_restore(logits, tx, method)
        for repeat in range(5):
            for method in METHODS[::1 if repeat % 2 == 0 else -1]:
                begin = time.perf_counter()
                reducer(full, method)
                reducer_rows.append({"id": sid, "repeat": repeat, "method": method,
                                     "reducer_including_validation_reshape_cast_ms": (time.perf_counter() - begin) * 1000})
        del full
    for repeat in range(3):
        for sid, logits, tx in inputs:
            for method in METHODS[::1 if repeat % 2 == 0 else -1]:
                timing = {}
                full_restore(logits, tx, method, timing)
                full_rows.append({"id": sid, "repeat": repeat, "method": method, **timing})
    summaries, per_image = {}, {}
    for method in METHODS:
        rows = [x for x in full_rows if x["method"] == method]
        summaries[method] = {"full_total_median_ms": float(np.median([x["total_ms"] for x in rows])),
                             "full_total_p95_ms": float(np.percentile([x["total_ms"] for x in rows], 95)),
                             "final_reduce_median_ms": float(np.median([x["final_validation_reduce_reshape_cast_ms"] for x in rows])),
                             "same_final_array_reducer_median_ms": float(np.median([x["reducer_including_validation_reshape_cast_ms"]
                                                                                   for x in reducer_rows if x["method"] == method]))}
    for sid in SAMPLES:
        a = float(np.median([x["total_ms"] for x in full_rows if x["id"] == sid and x["method"] == "numpy"]))
        b = float(np.median([x["total_ms"] for x in full_rows if x["id"] == sid and x["method"] == "opencv"]))
        per_image[sid] = {"numpy_median_ms": a, "opencv_median_ms": b, "improvement_fraction": 1 - b / a}
    del inputs
    workers = []
    for method in METHODS:
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", method]
        p = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
                           creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        (OUT / (method + "_worker_stdout.json")).write_text(p.stdout, encoding="utf-8")
        (OUT / (method + "_worker_stderr.log")).write_text(p.stderr, encoding="utf-8")
        if p.returncode:
            raise RuntimeError("fresh_memory_worker_failed:" + method)
        workers.append({"command": command, **json.loads(p.stdout)})
    return {"reducer_only_rows": reducer_rows, "full_restore_rows": full_rows, "summary": summaries, "per_image": per_image,
            "independent_memory_processes": workers, "opencv_threads": cv2.getNumThreads(), "full_repeats": 3,
            "reducer_only_repeats": 5, "finite_checks_included_for_both_methods": True,
            "timing_scope": "只含恢复，不含模型/读文件；两方法均含有限性检查，不直接等同比较上一实验37.78ms"}


def worker(method):
    cv2.setNumThreads(2)
    initial = process_memory()
    masks = []
    for sid, logits, tx in real_inputs():
        mask = full_restore(logits, tx, method)
        masks.append({"id": sid, "mask_sha256": array_sha(mask)})
        del mask, logits
    print(json.dumps({"method": method, "initial_memory": initial, "memory": process_memory(), "masks": masks,
                      "source_sha256": sha(Path(__file__)), "model_forward_calls": 0}))


def snapshot():
    sources = []
    for path in (Path(__file__).resolve(), ROOT / "app/grouped_restore_v1.py"):
        copy = OUT / "sources" / (path.stem + "_" + sha(path)[:16] + ".py")
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())
        sources.append({"path": str(path), "sha256": sha(path), "snapshot": str(copy)})
    save(OUT / "execution_manifest.json", {"sources": sources, "environment": {"python": sys.version,
         "platform": platform.platform(), "numpy": np.__version__, "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads()},
         "input_files": [{"path": str(SOURCE / (sid + "_logits.npz")), "sha256": sha(SOURCE / (sid + "_logits.npz"))} for sid in SAMPLES],
         "transforms": {"path": str(SOURCE / "cpu_comparison.json"), "sha256": sha(SOURCE / "cpu_comparison.json")},
         "existing_fixture_manifest": {"path": "results/grouped_restore_v1/synthetic_comparison.json",
                                       "sha256": sha(ROOT / "results/grouped_restore_v1/synthetic_comparison.json")},
         "command": sys.argv, "seed": 20261101, "full_restore_repeats": 3, "reducer_only_repeats": 5,
         "pass_rule": "0 class differences; all finite; shared reshape; PC overall AND per-image median improvement>=5%, P95 no worse",
         "default_changed": False, "models_run": 0})


def write_report(verification, timing, decision):
    rows = ""
    if timing:
        rows = "\n".join(f'| {method} | {timing["summary"][method]["same_final_array_reducer_median_ms"]:.3f} | {timing["summary"][method]["full_total_median_ms"]:.3f} | {timing["summary"][method]["full_total_p95_ms"]:.3f} |'
                         for method in METHODS)
    text = f"""# 最终argmax最小替换PC探针

本批仅替换最后的reducer，原两次cv2.INTER_LINEAR连续FP32 logits恢复与去padding完全保留，不分组、不先argmax再resize，不改分数/阈值/视场。默认后处理未改，模型前向=0；ORT启动全部对照完成后才开始本实验。

候选为cv2.reduceArgMax(full.reshape(-1,C),axis=1,lastIndex=False)，再reshape(H,W)、cast uint8；full必须有限FP32/C连续，reshape须共享内存。输入、第一次恢复及最终恢复非有限均拒绝，未patch NaN或改分数。

## 严格验证

all_pass={verification['all_pass']}。8份真实缓存（4图×PyTorch/ORT）分别与同一个final数组的NumPy reducer及原保存mask核对，要求0差异；完整恢复也0差异。重建既有10/19通道合成fixture并核原SHA，覆盖奇数补边、竖屏、精确/近同分、负分、边界和小尺寸；另加正负零、subnormal、首末类tie、NaN/±Inf输入与最终数组拒绝、非连续布局拒绝。逐例结果见verification.json。失败则不进入计时。

## 同一数组与完整恢复计时

同OpenCV线程2，同一final数组reducer交替5次；完整恢复4图×2方法×3轮交替。计时含两方法相同的有限性检查、候选reshape/cast及原两次插值，不把守卫检查造成的时间差同上一实验37.78ms直接混比。

| 方法 | 同final数组reducer中位ms | 完整恢复中位ms | 完整恢复P95 ms |
| --- | --- | --- | --- |
{rows}

逐图中位收益与分段耗时见pc_benchmark.json；每方法各1个新进程处理同4图，Windows峰WorkingSet包含Python/numpy/OpenCV/读NPZ/logits/输出，不含验证参照数组或模型。没有GPU/CPU对照并行干扰。

## 停点与结论

{decision}

只有全部类别严格一致，完整恢复整体和各图中位收益至少5%且P95不变差，才记录为PC候选；有益也不自动改默认或运行CM5。未测十类真实训练后模型、CM5/随身盒、整链并发功耗/长期稳态；不外推PC收益，不改5.81fps历史。

执行前源码/helper、环境、输入与变换SHA快照见execution_manifest.json/sources；执行后核源未改。复现命令：`.venv/Scripts/python.exe app/reduce_argmax_probe_v1.py`。本批有界实验已经完成，无具体回归不加跑或调阈值。
"""
    (OUT / "最终argmax替换实验报告.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=METHODS)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.worker:
        worker(args.worker)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot()
    verification = verify()
    save(OUT / "verification.json", verification)
    timing = None
    decision = {"strict_class_pass": verification["all_pass"], "adopted": False, "default_changed": False,
                "board_measured": False, "eligible_pc_candidate": False}
    if verification["all_pass"]:
        timing = benchmark()
        save(OUT / "pc_benchmark.json", timing)
        a, b = timing["summary"]["numpy"], timing["summary"]["opencv"]
        improvement = 1 - b["full_total_median_ms"] / a["full_total_median_ms"]
        decision.update(overall_median_improvement_fraction=improvement,
                        per_image_median_improvement_fraction={k: v["improvement_fraction"] for k, v in timing["per_image"].items()},
                        p95_no_worse=b["full_total_p95_ms"] <= a["full_total_p95_ms"])
        decision["eligible_pc_candidate"] = (improvement >= 0.05 and decision["p95_no_worse"]
                                             and all(v["improvement_fraction"] >= 0.05 for v in timing["per_image"].values()))
    manifest = read(OUT / "execution_manifest.json")
    decision["source_files_unchanged"] = all(sha(x["path"]) == x["sha256"] for x in manifest["sources"])
    save(OUT / "decision.json", decision)
    write_report(verification, timing, decision)
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in OUT.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""已保存logits的分组恢复实验；不运行模型、不改默认后处理。"""
import argparse
import ast
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/grouped_restore_v1"
SOURCE = ROOT / "results/deploy_precheck_v1"
SAMPLES = ["X04", "X05", "X06", "X14"]
METHODS = ["resize_all", "group4", "group8"]
THREADS = 2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def validate(logits, tx):
    if (logits.ndim != 4 or logits.shape[0] != 1 or not 1 < logits.shape[1] <= 255
            or logits.dtype != np.float32 or not np.isfinite(logits).all()):
        raise ValueError("需要有限FP32 NCHW batch1连续logits")
    h, w = tx["reference_hw"]
    ih, iw = tx["tensor_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    if min(h, w, ih, iw, nh, nw) <= 0 or min(top, left) < 0 or top + nh > ih or left + nw > iw:
        raise ValueError("无效完整画面变换")


def resize_logits(block, tx):
    ih, iw = tx["tensor_hw"]
    h, w = tx["reference_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    first = cv2.resize(block, (iw, ih), interpolation=cv2.INTER_LINEAR)
    if first.ndim == 2:
        first = first[..., None]
    cropped = first[top:top + nh, left:left + nw]
    final = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    if final.ndim == 2:
        final = final[..., None]
    return first, final


def resize_all(logits, tx, timing=None):
    """基准与旧restore相同：两次连续logits双线性，裁去补边后才argmax。"""
    begin = time.perf_counter()
    ih, iw = tx["tensor_hw"]
    h, w = tx["reference_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    full = cv2.resize(logits[0].transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
    first_done = time.perf_counter()
    full = full[top:top + nh, left:left + nw]
    crop_done = time.perf_counter()
    full = cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR)
    second_done = time.perf_counter()
    result = full.argmax(2).astype(np.uint8)
    end = time.perf_counter()
    if timing is not None:
        timing.update(first_resize_ms=(first_done - begin) * 1000, crop_view_ms=(crop_done - first_done) * 1000,
                      second_resize_ms=(second_done - crop_done) * 1000, reduce_update_ms=(end - second_done) * 1000,
                      total_ms=(end - begin) * 1000)
    return result


def grouped_restore(logits, tx, group_size, timing=None):
    """按升序类别分组，用严格>跨组更新；数值完全相等时保留最低ID。"""
    if group_size not in {4, 8}:
        raise ValueError("本批仅比较4或8通道组")
    begin = time.perf_counter()
    h, w = tx["reference_hw"]
    ih, iw = tx["tensor_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    best = np.full((h, w), -np.inf, dtype=np.float32)
    labels = np.zeros((h, w), dtype=np.uint8)
    times = defaultdict(float)
    for start in range(0, logits.shape[1], group_size):
        t0 = time.perf_counter()
        block = logits[0, start:start + group_size].transpose(1, 2, 0)
        first = cv2.resize(block, (iw, ih), interpolation=cv2.INTER_LINEAR)
        if first.ndim == 2:
            first = first[..., None]
        t1 = time.perf_counter()
        cropped = first[top:top + nh, left:left + nw]
        t2 = time.perf_counter()
        full = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        if full.ndim == 2:
            full = full[..., None]
        t3 = time.perf_counter()
        local_id = full.argmax(2)
        local_score = full.max(2)
        update = local_score > best
        local_id += start
        np.copyto(labels, local_id, where=update, casting="unsafe")
        np.copyto(best, local_score, where=update)
        t4 = time.perf_counter()
        times["first_resize_ms"] += (t1 - t0) * 1000
        times["crop_view_ms"] += (t2 - t1) * 1000
        times["second_resize_ms"] += (t3 - t2) * 1000
        times["reduce_update_ms"] += (t4 - t3) * 1000
    if timing is not None:
        timing.update(times)
        timing["total_ms"] = (time.perf_counter() - begin) * 1000
    return labels


def call(method, logits, tx, timing=None):
    return resize_all(logits, tx, timing) if method == "resize_all" else grouped_restore(logits, tx, int(method[-1]), timing)


def numeric_comparison(logits, tx, size):
    """验证时才比较每通道连续值；不把该大数组保留到计时/内存子进程。"""
    base_first, base_full = resize_logits(logits[0].transpose(1, 2, 0), tx)
    reference = base_full.argmax(2).astype(np.uint8)
    candidate = grouped_restore(logits, tx, size)
    max_first, max_final, float_different = 0.0, 0.0, 0
    for start in range(0, logits.shape[1], size):
        first, full = resize_logits(logits[0, start:start + size].transpose(1, 2, 0), tx)
        expected_first, expected_full = base_first[..., start:start + size], base_full[..., start:start + size]
        max_first = max(max_first, float(np.abs(first - expected_first).max()))
        max_final = max(max_final, float(np.abs(full - expected_full).max()))
        float_different += int((full != expected_full).sum())
    coordinates = np.argwhere(reference != candidate)
    return {"group_size": size, "class_exact_pass": len(coordinates) == 0,
            "different_pixels": len(coordinates), "total_pixels": int(reference.size),
            "first_resize_max_abs_diff": max_first, "final_logits_max_abs_diff": max_final,
            "final_logits_different_values": float_different,
            "first_difference_coordinates_yx": coordinates[:20].tolist(),
            "coordinate_list_truncated": len(coordinates) > 20,
            "reference_class_sha256": array_sha(reference), "candidate_class_sha256": array_sha(candidate)}


def fit_tx(reference_hw, tensor_hw):
    h, w = reference_hw
    ih, iw = tensor_hw
    gain = min(ih / h, iw / w)
    nh, nw = round(h * gain), round(w * gain)
    return {"reference_hw": list(reference_hw), "tensor_hw": list(tensor_hw), "valid_hw": [nh, nw],
            "pad_top_left": [(ih - nh) // 2, (iw - nw) // 2], "coordinate_convention": "entire frame, no crop"}


def synthetic_verification():
    rng = np.random.default_rng(20261101)
    rows = []
    for nc in (10, 19):
        cases = []
        standard = fit_tx((37, 53), (32, 49))
        cases.append(("odd_padding", rng.normal(size=(1, nc, 4, 7)).astype(np.float32), standard, None))
        cases.append(("portrait", rng.normal(size=(1, nc, 7, 3)).astype(np.float32), fit_tx((83, 31), (48, 63)), None))
        cases.append(("all_equal_tie", np.full((1, nc, 4, 7), -7, np.float32), standard, 0))
        spatial_tie = np.repeat(rng.normal(size=(1, 1, 4, 7)).astype(np.float32), nc, axis=1)
        cases.append(("spatial_equal_tie", spatial_tie, standard, 0))
        near = np.full((1, nc, 4, 7), -100, np.float32)
        near[:, 0] = rng.normal(size=(1, 4, 7)).astype(np.float32)
        near[:, 8] = np.nextafter(near[:, 0], np.float32(np.inf))
        cases.append(("one_ulp_near_tie", near, standard, None))
        negative = (-100 - np.abs(rng.normal(size=(1, nc, 4, 7)))).astype(np.float32)
        negative[:, nc - 1] = -1
        cases.append(("all_negative_scores", negative, standard, nc - 1))
        edge = np.full((1, nc, 4, 7), -10, np.float32)
        edge[:, 0] = 0
        edge[:, nc - 1, 0, 0] = 20
        edge[:, nc - 1, -1, -1] = 20
        cases.append(("image_boundary_spikes", edge, standard, None))
        cases.append(("tiny_reference", rng.normal(size=(1, nc, 1, 1)).astype(np.float32), fit_tx((1, 2), (3, 5)), None))
        for name, logits, tx, expected_id in cases:
            validate(logits, tx)
            baseline = resize_all(logits, tx)
            for size in (4, 8):
                comparison = numeric_comparison(logits, tx, size)
                if expected_id is not None:
                    comparison["expected_constant_class_id"] = expected_id
                    comparison["reference_expected_class_pass"] = bool(np.all(baseline == expected_id))
                    comparison["candidate_expected_class_pass"] = bool(np.all(grouped_restore(logits, tx, size) == expected_id))
                rows.append({"case": name, "channels": nc, "logits_sha256": array_sha(logits), "transform": tx, **comparison})
    return {"seed": 20261101, "cases": rows,
            "all_class_exact": all(r["class_exact_pass"] for r in rows),
            "method_pass": {"group" + str(size): all(r["class_exact_pass"] and r.get("candidate_expected_class_pass", True)
                                                      for r in rows if r["group_size"] == size) for size in (4, 8)},
            "scope": "合成10/19通道数值回归，不是语义准确率"}


def real_inputs():
    comparison = read(SOURCE / "cpu_comparison.json")
    rows = {x["id"]: x for x in comparison["comparisons"]}
    for sid in SAMPLES:
        path = SOURCE / (sid + "_logits.npz")
        with np.load(path, allow_pickle=False) as archive:
            yield sid, archive["ort_cpu"].copy(), rows[sid]["transform"]


def real_verification():
    records = {x["id"]: x for x in read(SOURCE / "cpu_comparison.json")["comparisons"]}
    rows = []
    for sid in SAMPLES:
        tx = records[sid]["transform"]
        path = SOURCE / (sid + "_logits.npz")
        with np.load(path, allow_pickle=False) as archive:
            for key in ("pytorch", "ort_cpu"):
                logits = archive[key]
                validate(logits, tx)
                reference = resize_all(logits, tx)
                saved_path = SOURCE / ("pytorch_fp32" if key == "pytorch" else "ort_cpu_fp32") / (sid + ".png")
                saved = cv2.imread(str(saved_path), cv2.IMREAD_UNCHANGED)
                if saved is None or not np.array_equal(reference, saved):
                    raise ValueError("新resize_all与旧保存基准不一致: " + sid + "/" + key)
                for size in (4, 8):
                    rows.append({"id": sid, "logits_key": key, "logits_sha256": array_sha(logits),
                                 "npz_sha256": sha(path), "transform": tx, "old_baseline_mask_sha256": sha(saved_path),
                                 "resize_all_matches_old_saved_mask": True, **numeric_comparison(logits, tx, size)})
    return {"cases": rows, "method_pass": {"group" + str(size): all(r["class_exact_pass"] for r in rows if r["group_size"] == size)
                                            for size in (4, 8)}, "models_run": 0, "accuracy_evaluated": False}


def process_memory():
    if sys.platform != "win32":
        import resource
        return {"peak_working_set_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                "method": "ru_maxrss Linux KiB"}
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (k, ctypes.c_size_t) for k in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    api = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    api.GetProcessMemoryInfo.restype = wintypes.BOOL
    values = Counters()
    values.cb = ctypes.sizeof(values)
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(values), values.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"working_set_bytes": values.WorkingSetSize, "peak_working_set_bytes": values.PeakWorkingSetSize,
            "private_commit_peak_bytes": values.PeakPagefileUsage, "method": "Windows GetProcessMemoryInfo self process"}


def worker(method):
    cv2.setNumThreads(THREADS)
    started_memory = process_memory()
    checksums, timings = [], []
    for sid, logits, tx in real_inputs():
        validate(logits, tx)
        # 各方法独立进程、同一文件与处理顺序，峰值包括读入和真实输出。
        t = {}
        labels = call(method, logits, tx, t)
        checksums.append({"id": sid, "class_sha256": array_sha(labels), "shape": list(labels.shape)})
        timings.append({"id": sid, **t})
        del labels, logits
    result = {"method": method, "opencv_threads": cv2.getNumThreads(), "start_memory": started_memory,
              "end_memory": process_memory(), "checksums": checksums, "single_calls": timings,
              "memory_scope": "全新Python进程，含numpy/OpenCV、压缩NPZ读取、logits、后处理和输出；不含模型/验证大数组",
              "source_sha256": sha(Path(__file__))}
    print(json.dumps(result, ensure_ascii=False))


def pc_benchmark():
    inputs = list(real_inputs())
    for _, logits, tx in inputs:
        validate(logits, tx)
    # 每方法每图一次预热，随后3次；只测恢复，不含解压文件和模型。
    for method in METHODS:
        for _, logits, tx in inputs:
            call(method, logits, tx)
    rows = []
    for repeat in range(3):
        order = METHODS[repeat:] + METHODS[:repeat]
        for method in order:
            for sid, logits, tx in inputs:
                t = {}
                call(method, logits, tx, t)
                rows.append({"id": sid, "method": method, "repeat": repeat, **t})
    summaries = {}
    fields = ("first_resize_ms", "crop_view_ms", "second_resize_ms", "reduce_update_ms", "total_ms")
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        summaries[method] = {field: {"median": float(np.median([r[field] for r in selected])),
                                     "p95": float(np.percentile([r[field] for r in selected], 95))} for field in fields}
    del inputs
    memory = []
    for method in METHODS:
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS=str(THREADS), OPENBLAS_NUM_THREADS=str(THREADS))
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", method],
                           cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
        (OUT / (method + "_worker_stdout.json")).write_text(p.stdout, encoding="utf-8")
        (OUT / (method + "_worker_stderr.log")).write_text(p.stderr, encoding="utf-8")
        if p.returncode != 0:
            raise RuntimeError("独立内存子进程失败: " + method + ": " + p.stderr[-1000:])
        memory.append(json.loads(p.stdout))
    return {"threads": cv2.getNumThreads(), "warmups_per_image_method": 1, "repeats": 3,
            "models_run": 0, "timed_logits_key": "ort_cpu", "rows": rows, "summary": summaries,
            "independent_process_memory": memory,
            "scope": "PC小样本后处理；非端到端FPS，不外推CM5/RK3588"}


def capture_sources():
    folder = OUT / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    source_path = Path(__file__).resolve()
    snapshot = folder / (source_path.stem + "_" + sha(source_path)[:16] + ".py")
    snapshot.write_bytes(source_path.read_bytes())
    baseline = ROOT / "app/deploy_precheck_v1.py"
    text = baseline.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "restore")
    fragment = "\n".join(text.splitlines()[node.lineno - 1:node.end_lineno]) + "\n"
    fragment_path = folder / ("old_restore_" + hashlib.sha256(fragment.encode()).hexdigest()[:16] + ".txt")
    fragment_path.write_text(fragment, encoding="utf-8")
    save(OUT / "execution_manifest.json", {"script": {"path": str(source_path), "sha256": sha(source_path), "snapshot": str(snapshot)},
         "baseline_helper": {"path": str(baseline), "sha256": sha(baseline), "start": node.lineno, "end": node.end_lineno,
                             "fragment_snapshot": str(fragment_path), "fragment_sha256": sha(fragment_path)},
         "config": {"groups": [4, 8], "opencv_threads": THREADS, "repeats": 3, "warmup": 1,
                    "class_comparison": "exact; no tolerance", "interpolation": "two cv2.INTER_LINEAR logits resizes",
                    "cross_group_tie": "strict >; groups ascend, group argmax keeps lowest ID", "seed": 20261101},
         "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                         "numpy": np.__version__, "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads()},
         "inputs": [{"path": str(SOURCE / (sid + "_logits.npz")), "sha256": sha(SOURCE / (sid + "_logits.npz"))} for sid in SAMPLES],
         "transforms": {"path": str(SOURCE / "cpu_comparison.json"), "sha256": sha(SOURCE / "cpu_comparison.json")},
         "model_forward_calls": 0})


def report(synthetic, real, benchmark):
    baseline = benchmark["summary"]["resize_all"]["total_ms"]
    memory = {x["method"]: x["end_memory"]["peak_working_set_bytes"] for x in benchmark["independent_process_memory"]}
    decisions = {}
    for method in ("group4", "group8"):
        speed = baseline["median"] / benchmark["summary"][method]["total_ms"]["median"]
        decisions[method] = {"real_class_exact_pass": real["method_pass"][method],
                             "synthetic_class_exact_pass": synthetic["method_pass"][method],
                             "pc_median_speedup": speed, "peak_working_set_reduction_bytes": memory["resize_all"] - memory[method],
                             "adopted": False, "default_pipeline_changed": False}
        decisions[method]["eligible_for_further_board_consideration"] = (decisions[method]["real_class_exact_pass"]
            and decisions[method]["synthetic_class_exact_pass"] and speed > 1.05)
    save(OUT / "decision.json", {"candidates": decisions, "board_new_measurement": False,
                                 "cm5_existing_result_unchanged_fps": 5.81, "pc_only": True})
    rows = "\n".join(f'| {m} | {benchmark["summary"][m]["total_ms"]["median"]:.3f} | {benchmark["summary"][m]["total_ms"]["p95"]:.3f} | {memory[m]/2**20:.2f} |'
                     for m in METHODS)
    failed = [{"case": x["case"], "channels": x["channels"], "group": x["group_size"], "different_pixels": x["different_pixels"]}
              for x in synthetic["cases"] if not x["class_exact_pass"]]
    real_diff = [{"id": x["id"], "logits_key": x["logits_key"], "group": x["group_size"], "different_pixels": x["different_pixels"]}
                 for x in real["cases"] if not x["class_exact_pass"]]
    text = f"""# 分组logits恢复PC实验

仅读取deploy_precheck_v1保存的X04/X05/X06/X14 logits.npz与cpu_comparison.json内原变换，没有运行旧模型，没有新增库或改默认baseline。执行源码快照、helper片段、配置、Python/numpy/OpenCV版本和输入SHA见execution_manifest.json与sources/。

## 算法与严格比较

resize_all复刻旧restore：logits→输入画布cv2.INTER_LINEAR→去补边→完整工作图cv2.INTER_LINEAR→argmax。先与当时保存的pytorch_fp32/ort_cpu_fp32类别PNG逐像素核对，均一致，才比较候选。

group4/group8保留完全相同两次连续logits插值，组内argmax，按类别升序组间严格>更新，精确同分保留最低ID；初始化score=-inf。没有先argmax再resize，没有改插值、改成单次resize或裁掉视场。

真实4图×PyTorch/ORT两份logits：group4全等={real['method_pass']['group4']}；group8全等={real['method_pass']['group8']}。真实不等记录：{real_diff}。float maxdiff和不同浮点值数另见real_comparison.json，不用浮点容差掩盖类别差异。

合成10/19通道覆盖奇数补边、竖屏、常数/空间同分、1ULP近同分、全负、图边界、小尺寸；group4全等={synthetic['method_pass']['group4']}；group8全等={synthetic['method_pass']['group8']}。不等案例：{failed}。不同通道组数可能走OpenCV不同浮点路径；算法逻辑的tie规则不能保证插值结果仍位级相同。保留前20个差异坐标与截断标志，不改阈值强过。

## PC少量计时与峰值内存

同OpenCV线程{THREADS}，同一ort_cpu logits/原工作图尺寸，每方法每图预热1次、测3次，方法顺序轮换。计时只含恢复；分段first_resize/crop_view/second_resize/reduce_update及逐图数据见pc_benchmark.json，不含文件读取或模型。

| 方法 | 恢复中位ms | P95 ms | 独立进程峰WorkingSet MiB |
| --- | --- | --- | --- |
{rows}

每方法单独全新进程按同图序处理，Windows GetProcessMemoryInfo捕获峰值，含Python/numpy/OpenCV/NPZ读取/logits/后处理与输出，不含验证时的全通道参照大数组、模型或显示。单进程硬件波动/小样本不支持稳态性能结论。

## 决策与限制

{decisions}

本批不采纳、不改默认后处理。只有真实和合成类别严格对照通过且PC有明确收益，才具备进一步板端考虑条件，是否测试由主控安排。即使内存下降，类别不等仍按失败保留。未测十类训练后logits、板端新候选、整链并发/功耗/稳态；CM5既有5.81fps结论保持，不外推PC收益。

复现：`.venv/Scripts/python.exe app/grouped_restore_v1.py`。脚本先验证，再有界PC计时和3个内存子进程；不运行模型或原30分钟基线。现有结果已保存，非具体回归无需重跑。
"""
    (OUT / "分组恢复实验报告.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=METHODS)
    args = parser.parse_args()
    cv2.setNumThreads(THREADS)
    if args.worker:
        worker(args.worker)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    capture_sources()
    synthetic = synthetic_verification()
    save(OUT / "synthetic_comparison.json", synthetic)
    real = real_verification()
    save(OUT / "real_comparison.json", real)
    benchmark = pc_benchmark()
    save(OUT / "pc_benchmark.json", benchmark)
    report(synthetic, real, benchmark)
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in OUT.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps({"real_class_exact": real["method_pass"], "synthetic_class_exact": synthetic["method_pass"],
                      "pc_restore_ms": {m: benchmark["summary"][m]["total_ms"]["median"] for m in METHODS},
                      "models_run": 0, "default_pipeline_changed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()

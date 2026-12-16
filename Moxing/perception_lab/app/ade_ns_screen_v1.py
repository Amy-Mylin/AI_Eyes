"""一次性ADE n/s筛选：复用R1输入/恢复，只新增s八图及规定的短测。"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import pretrain_source_R1_v1 as r1
import cv2
import numpy as np
from PIL import Image
import torch

ROOT = r1.ROOT
OUT = ROOT / "results/ade_ns_screen_v1"
R1 = ROOT / "results/pretrain_source_R1_v1"
r1.OUT = OUT  # 仅把已验证restore的临时输出目录切到本轮，算法原样复用。
SOURCES = {"n": (ROOT / "models/ade20k_candidate_v1/yolo26n-sem-ade20k.pt", "68ac71bef2868c987fff7cd7c49cb656922f6d8447ad21af3893305577435000"),
           "s": (ROOT / "models/ade_s_candidate_v1/yolo26s-sem-ade20k.pt", "feb2bd47eed6f721a4588213c670ccdad69c0ba29b4b5f97892df222b18c6c3a")}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load(role):
    path, digest = SOURCES[role]
    assert r1.sha(path) == digest
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
    assert type(model).__name__ == "SemanticSegmentationModel" and model.model[-1].nc == 150
    names = {str(k): value for k, value in model.names.items()}
    assert names == r1.read(R1 / "ADE150_model.json")["original_names"]
    model.model[-1].export = False
    model.to("cuda")
    return model, {"path": str(path.relative_to(ROOT)), "sha256": digest, "bytes": path.stat().st_size,
                   "parameter_count_unfused": sum(p.numel() for p in model.parameters()), "native_names": names}


def settings():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("固定CUDA条件不可用，不自动改测试条件")


def sample_input(sid):
    item = next(v for v in r1.read(R1 / "input_bindings.json") if v["id"] == sid)
    image_path = ROOT / item["files"]["image"]["path"]
    assert r1.sha(image_path) == item["files"]["image"]["sha256"]
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB")).copy()
    array, tx = r1.prepare(rgb)
    old = next(v for v in r1.read(R1 / "R1_result.json")["samples"] if v["source"] == "ADE150" and v["id"] == sid)
    assert r1.array_sha(array) == old["input_tensor_sha256"] and tx == old["transform"]
    return array, tx, item, old


def quality():
    with (OUT / "quality_started.json").open("x", encoding="utf-8") as stream:
        json.dump({"scope_sha256": r1.sha(OUT / "metric_scope.json"), "source_sha256": r1.sha(Path(__file__))}, stream)
    folder = OUT / "s150"
    folder.mkdir()
    records = []
    try:
        model, info = load("s")
        save(OUT / "s_model.json", info)
        for sid in r1.IDS:
            array, tx, item, old = sample_input(sid)
            # n质量结果只读复用，不重新推理，不遍历旧大保护清单。
            assert r1.sha(ROOT / old["prediction"]) == old["prediction_sha256"]
            assert r1.sha(ROOT / old["raw_file"]) == old["raw_file_sha256"]
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                raw = model(torch.from_numpy(array).to("cuda")).cpu().numpy()
            assert raw.ndim == 4 and raw.shape[1] == 150 and raw.dtype == np.float32 and np.isfinite(raw).all()
            path = folder / (sid+"_logits.npz")
            np.savez_compressed(path, logits=raw)
            prediction = r1.restore(raw, tx, OUT / "scratch" / ("s_quality_"+sid+".f32"))
            mask_path = folder / (sid+".png")
            Image.fromarray(prediction).save(mask_path)
            assert np.array_equal(np.asarray(Image.open(mask_path)), prediction)
            records.append({"id": sid, "input_sha256": r1.array_sha(array), "transform": tx,
                "logits": str(path.relative_to(ROOT)), "logits_sha256": r1.sha(path), "raw_array_sha256": r1.array_sha(raw),
                "prediction": str(mask_path.relative_to(ROOT)), "prediction_sha256": r1.sha(mask_path),
                "n_prediction": old["prediction"], "n_prediction_sha256": old["prediction_sha256"],
                "GPU_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "GPU_peak_reserved_bytes": torch.cuda.max_memory_reserved()})
            save(OUT / "quality_progress.json", {"completed": len(records), "total": 8, "last_id": sid})
            print(json.dumps({"s_quality": sid, "completed": len(records), "total": 8}), flush=True)
            del raw, prediction, array
            gc.collect()
        save(OUT / "quality_result.json", {"completed": True, "records": records, "native_names_equal": True,
            "scope_sha256": r1.sha(OUT / "metric_scope.json"), "model": info, "new_quality_forwards": 8,
            "n_quality_forwards_repeated": 0, "new_optimizer_steps": 0, "restore_source_sha256": r1.sha(Path(r1.__file__))})
    except Exception as exc:
        save(OUT / "quality_result.json", {"completed": False, "records": records, "error": repr(exc), "traceback": traceback.format_exc()})
        raise


def process_memory():
    # 从实际Python内部读峰值，避免采到Windows虚拟环境启动器。
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in
            ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
    kernel, api = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
        return {"actual_python_pid": os.getpid(), "peak_rss_bytes": None, "error": "GetProcessMemoryInfo failed"}
    return {"actual_python_pid": os.getpid(), "peak_rss_bytes": value.peak_rss, "final_rss_bytes": value.rss}


def performance(role):
    with (OUT / ("performance_"+role+"_started.json")).open("x", encoding="utf-8") as stream:
        json.dump({"model": role, "warmup_per_shape": 2, "timed_per_shape": 5}, stream)
    model, info = load(role)
    rows = []
    try:
        for sid in ("C05", "X01"):
            item = next(v for v in r1.read(R1 / "input_bindings.json") if v["id"] == sid)
            path = ROOT / item["files"]["image"]["path"]
            old = next(v for v in r1.read(R1 / "R1_result.json")["samples"] if v["source"] == "ADE150" and v["id"] == sid)
            assert r1.sha(path) == item["files"]["image"]["sha256"]
            torch.cuda.reset_peak_memory_stats()
            for index in range(7):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert("RGB")).copy()
                array, tx = r1.prepare(rgb)
                t1 = time.perf_counter()
                with torch.inference_mode():
                    raw = model(torch.from_numpy(array).to("cuda")).cpu().numpy()
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                prediction = r1.restore(raw, tx, OUT / "scratch" / f"perf_{role}_{sid}_{index}.f32")
                t3 = time.perf_counter()
                # 摘要/验证在完整流程计时外，PNG编码和页面生成完全不在本短测内。
                assert r1.array_sha(array) == old["input_tensor_sha256"] and tx == old["transform"]
                rows.append({"sample": sid, "index": index, "warmup": index < 2,
                    "preprocess_decode_ms": (t1-t0)*1000, "copy_and_forward_ms": (t2-t1)*1000,
                    "restore_with_temp_IO_ms": (t3-t2)*1000, "full_pipeline_ms": (t3-t0)*1000,
                    "prediction_sha256": r1.array_sha(prediction), "input_sha256": r1.array_sha(array),
                    "GPU_allocated_peak_bytes": torch.cuda.max_memory_allocated(), "GPU_reserved_peak_bytes": torch.cuda.max_memory_reserved()})
                del raw, prediction, array, rgb
            print(json.dumps({"performance_model": role, "sample": sid, "warmup": 2, "timed": 5}), flush=True)
        result = {"completed": True, "model": info, "rows": rows, "process_memory": process_memory(),
            "scope": "PC小样本短测，单模型常驻；每尺寸2热身+5计时；restore含150类memmap临时I/O/flush/unlink；不含PNG/页面/日志；不是13类部署或目标板性能"}
        save(OUT / ("performance_"+role+".json"), result)
    except Exception as exc:
        save(OUT / ("performance_"+role+".json"), {"completed": False, "rows": rows, "process_memory": process_memory(), "error": repr(exc), "traceback": traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["quality", "performance"])
    parser.add_argument("--model", choices=["n", "s"])
    args = parser.parse_args()
    settings()
    if args.action == "quality":
        quality()
    else:
        performance(args.model)


if __name__ == "__main__":
    main()

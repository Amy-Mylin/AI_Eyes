"""最多六个独立子进程的ORT cuDNN执行计划策略对照，不改运行器默认值。"""
import time
ENTRY = time.perf_counter()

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
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ort_startup_probe_v1"
MODEL = ROOT / "models/yolo_960_fp16.onnx"
ORDER = ["EXHAUSTIVE", "HEURISTIC"] * 3
WARMUP = 5
REPEATS = 30
TIMEOUT = 120
SEED = 20261101


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def loaded_cuda_dlls():
    """查询本进程已加载模块，不扫描或替换系统DLL。"""
    if sys.platform != "win32":
        return {"unsupported_platform": sys.platform}
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE),
                                          wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    modules = (wintypes.HMODULE * 2048)()
    needed = wintypes.DWORD()
    handle = kernel.GetCurrentProcess()
    if not psapi.EnumProcessModulesEx(handle, modules, ctypes.sizeof(modules), ctypes.byref(needed), 3):
        raise ctypes.WinError(ctypes.get_last_error())
    rows = []
    for module in modules[:min(needed.value // ctypes.sizeof(wintypes.HMODULE), len(modules))]:
        name = ctypes.create_unicode_buffer(32768)
        if psapi.GetModuleFileNameExW(handle, module, name, len(name)):
            path = Path(name.value)
            lower = path.name.lower()
            if any(x in lower for x in ("cudnn", "cublas", "cudart", "onnxruntime_providers_cuda", "torch_cuda")):
                row = {"path": str(path), "bytes": path.stat().st_size}
                if lower.startswith("cudnn64_"):
                    dll = ctypes.WinDLL(str(path))
                    dll.cudnnGetVersion.restype = ctypes.c_size_t
                    row["cudnnGetVersion"] = int(dll.cudnnGetVersion())
                rows.append(row)
    return {"modules": rows, "module_list_truncated": needed.value > ctypes.sizeof(modules),
            "scope": "实际本进程加载路径及主cuDNN DLL版本；未逐API追踪ORT调用绑定，不把Torch报告值单独当成ORT证据"}


def worker(args):
    folder = OUT / args.run_id
    folder.mkdir(parents=True, exist_ok=False)
    event_path = folder / "stages.jsonl"
    result = {"run_id": args.run_id, "policy": args.policy, "completed": False, "frames": [],
              "worker_entry_perf_counter": ENTRY, "parent_started_perf_counter": args.parent_start,
              "command": sys.argv, "nvml_initialized": False, "profile_enabled": False}

    def event(stage, **fields):
        row = {"stage": stage, "worker_elapsed_ms": (time.perf_counter() - ENTRY) * 1000, **fields}
        with event_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()

    def measured(stage, action):
        event(stage + "_begin")
        begin = time.perf_counter()
        value = action()
        duration = (time.perf_counter() - begin) * 1000
        result.setdefault("startup_stages_ms", {})[stage] = duration
        event(stage + "_done", duration_ms=duration)
        return value

    try:
        event("stdlib_ready", stdlib_import_ms=(time.perf_counter() - ENTRY) * 1000)
        begin = time.perf_counter()
        import numpy as np
        import cv2
        result.setdefault("startup_stages_ms", {})["numpy_cv2_import"] = (time.perf_counter() - begin) * 1000
        event("numpy_cv2_import_done", duration_ms=result["startup_stages_ms"]["numpy_cv2_import"])
        begin = time.perf_counter()
        event("torch_import_begin")
        import torch
        import torch.nn.functional as F
        result["startup_stages_ms"]["torch_import"] = (time.perf_counter() - begin) * 1000
        event("torch_import_done", duration_ms=result["startup_stages_ms"]["torch_import"])
        begin = time.perf_counter()
        event("ort_import_begin")
        import onnxruntime as ort
        result["startup_stages_ms"]["ort_import"] = (time.perf_counter() - begin) * 1000
        event("ort_import_done", duration_ms=result["startup_stages_ms"]["ort_import"])
        measured("dll_preload", ort.preload_dlls)
        cv2.setNumThreads(2)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        def initialize_cuda():
            torch.cuda.init()
            torch.cuda.synchronize()
        measured("cuda_context_init_sync", initialize_cuda)
        # 复用旧预处理/读写函数；不调用会创建默认session的Segmentor.__init__。
        begin = time.perf_counter()
        from runtime import Segmentor, imread, imwrite
        result["startup_stages_ms"]["runtime_helpers_import"] = (time.perf_counter() - begin) * 1000
        options = ort.SessionOptions()
        options.enable_profiling = False
        options.intra_op_num_threads = 4
        requested = {"cudnn_conv_algo_search": args.policy}
        session = measured("session_load", lambda: ort.InferenceSession(str(MODEL), sess_options=options,
                            providers=[("CUDAExecutionProvider", requested)]))
        session.disable_fallback()
        providers = session.get_providers()
        actual = session.get_provider_options()
        if not providers or providers[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA EP未实际启用")
        expected_options = {"EXHAUSTIVE": {"EXHAUSTIVE", "0"}, "HEURISTIC": {"HEURISTIC", "1"}}
        if actual.get("CUDAExecutionProvider", {}).get("cudnn_conv_algo_search") not in expected_options[args.policy]:
            raise RuntimeError("实际provider策略未匹配请求")
        result.update(requested_provider_options=requested, providers=providers, actual_provider_options=actual,
                      torch_version=torch.__version__, ort_version=ort.__version__, numpy_version=np.__version__,
                      opencv_version=cv2.__version__, torch_reported_cudnn_version=torch.backends.cudnn.version(),
                      gpu=torch.cuda.get_device_name(0), gpu_capability=list(torch.cuda.get_device_capability(0)),
                      torch_cudnn_benchmark=torch.backends.cudnn.benchmark,
                      torch_tf32_flags={"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
                      ort_input={"name": session.get_inputs()[0].name, "shape": session.get_inputs()[0].shape,
                                 "type": session.get_inputs()[0].type},
                      ort_output={"name": session.get_outputs()[0].name, "shape": session.get_outputs()[0].shape,
                                  "type": session.get_outputs()[0].type})
        config = read(OUT / "config.json")
        source = ROOT / config["entry"]["image"]
        image = measured("read_decode_image", lambda: imread(source))
        helper = object.__new__(Segmentor)
        helper.size = 960
        expected_shape = session.get_inputs()[0].shape
        output_shape = session.get_outputs()[0].shape
        if expected_shape != [1, 3, 544, 960] or output_shape != [1, 19, 68, 120]:
            raise RuntimeError("固定旧960 FP16模型接口不符")
        first_raw, last_raw, first_mask = None, None, None
        expected_array_sha = None

        @torch.inference_mode()
        def frame(index):
            nonlocal first_raw, last_raw, first_mask, expected_array_sha
            stage = "first" if index == 0 else ("warmup" if index <= WARMUP else "measure")
            begin = time.perf_counter()
            torch.cuda.synchronize()
            pre_start = time.perf_counter()
            array, tx = helper.prepare(image)
            pre_done = time.perf_counter()
            tensor = torch.from_numpy(array).to("cuda:0", dtype=torch.float16).div_(255)
            enqueue_done = time.perf_counter()
            torch.cuda.synchronize()
            sync_done = time.perf_counter()
            if list(tensor.shape) != expected_shape:
                raise ValueError("完整视场变换不匹配固定ONNX")
            output = torch.empty(output_shape, device="cuda:0", dtype=torch.float16)
            binding = session.io_binding()
            binding.bind_input(session.get_inputs()[0].name, "cuda", 0, np.float16, tuple(tensor.shape), tensor.data_ptr())
            binding.bind_output(session.get_outputs()[0].name, "cuda", 0, np.float16, tuple(output.shape), output.data_ptr())
            binding_done = time.perf_counter()
            if index == 0:
                event("first_run_with_iobinding_begin", completed_pre_model_stages_ms={
                    "preprocess": (pre_done - pre_start) * 1000, "h2d_normalize_enqueue": (enqueue_done - pre_done) * 1000,
                    "pre_model_sync": (sync_done - enqueue_done) * 1000, "io_binding_prepare": (binding_done - sync_done) * 1000})
            run_start = time.perf_counter()
            session.run_with_iobinding(binding)
            run_return = time.perf_counter()
            torch.cuda.synchronize()
            complete = time.perf_counter()
            if index == 0:
                event("first_run_with_iobinding_done", run_return_ms=(run_return - run_start) * 1000,
                      completion_sync_ms=(complete - run_return) * 1000)
            restore_start = time.perf_counter()
            # 与旧GPU后处理一致，连续FP16 logits两次bilinear，再argmax和CPU copy。
            restored = F.interpolate(output, size=tx["tensor_hw"], mode="bilinear", align_corners=False)
            top, left = tx["pad_top_left"]
            nh, nw = tx["resized_hw"]
            restored = restored[:, :, top:top + nh, left:left + nw]
            restored = F.interpolate(restored, size=tx["original_hw"], mode="bilinear", align_corners=False)
            gpu_mask = restored.argmax(1)[0].to(torch.uint8)
            restore_enqueue = time.perf_counter()
            mask = gpu_mask.cpu().numpy()
            cpu_done = time.perf_counter()
            torch.cuda.synchronize()
            post_sync = time.perf_counter()
            row = {"index": index, "kind": stage, "initial_sync_ms": (pre_start - begin) * 1000,
                   "preprocess_ms": (pre_done - pre_start) * 1000, "h2d_normalize_enqueue_ms": (enqueue_done - pre_done) * 1000,
                   "pre_model_sync_ms": (sync_done - enqueue_done) * 1000, "io_binding_prepare_ms": (binding_done - sync_done) * 1000,
                   "run_with_iobinding_return_ms": (run_return - run_start) * 1000,
                   "model_completion_sync_ms": (complete - run_return) * 1000,
                   "model_call_and_sync_ms": (complete - run_start) * 1000,
                   "restore_argmax_enqueue_ms": (restore_enqueue - restore_start) * 1000,
                   "mask_cpu_copy_ms": (cpu_done - restore_enqueue) * 1000,
                   "post_sync_ms": (post_sync - cpu_done) * 1000,
                   "restore_argmax_copy_ms": (post_sync - restore_start) * 1000,
                   "pipeline_including_stage_log_gaps_ms": (post_sync - begin) * 1000}
            # 证据校验放在计时之后，不把额外raw复制与SHA算进model或恢复耗时。
            verify_start = time.perf_counter()
            raw = output.cpu().numpy()
            if not np.isfinite(raw).all():
                raise RuntimeError("输出logits存在非有限值")
            array_sha = hashlib.sha256(array.tobytes()).hexdigest()
            if expected_array_sha is None:
                expected_array_sha = array_sha
            elif array_sha != expected_array_sha:
                raise RuntimeError("重复输入预处理不一致")
            row.update(logits_finite=True, raw_logits_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                       mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(), verification_ms=(time.perf_counter() - verify_start) * 1000)
            if first_raw is None:
                first_raw, first_mask = raw.copy(), mask.copy()
                result["transform"] = tx
                result["input_uint8_tensor_sha256"] = array_sha
                result["input_normalized_fp16_tensor_sha256"] = hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()
                result["first_cpu_mask_ready_parent_ms"] = (cpu_done - args.parent_start) * 1000
                begin_save = time.perf_counter()
                imwrite(folder / "first_mask.png", mask)
                row["save_mask_ms"] = (time.perf_counter() - begin_save) * 1000
                result["first_saved_mask_parent_ms"] = (time.perf_counter() - args.parent_start) * 1000
                np.savez_compressed(folder / "first_logits.npz", logits=raw)
                result["first_frame"] = row
                save(folder / "first_result.json", {"first_saved_mask_parent_ms": result["first_saved_mask_parent_ms"],
                    "first_cpu_mask_ready_parent_ms": result["first_cpu_mask_ready_parent_ms"], "frame": row, "transform": tx})
                event("first_result_saved", parent_to_first_saved_mask_ms=result["first_saved_mask_parent_ms"])
            row["versus_first_max_abs_logits"] = float(np.abs(raw.astype(np.float32) - first_raw.astype(np.float32)).max())
            row["versus_first_different_mask_pixels"] = int((mask != first_mask).sum())
            last_raw = raw.copy()
            result["frames"].append(row)
            event("frame_completed", index=index, kind=stage, model_call_and_sync_ms=row["model_call_and_sync_ms"],
                  finite=True, different_mask_pixels=row["versus_first_different_mask_pixels"])

        frame(0)
        # 查询DLL在首结果之后，单列；不加入任何计时帧，不初始化NVML。
        result["loaded_cuda_dlls"] = measured("loaded_dll_inspection", loaded_cuda_dlls)
        for index in range(1, 1 + WARMUP + REPEATS):
            frame(index)
        np.savez_compressed(folder / "last_logits.npz", logits=last_raw)
        result.update(completed=True, all_logits_finite=all(x["logits_finite"] for x in result["frames"]),
                      repeated_input_mask_stable=all(x["versus_first_different_mask_pixels"] == 0 for x in result["frames"]),
                      model_sha256=sha(MODEL), image_sha256=sha(source), source_file_sha256=sha(Path(__file__)),
                      total_worker_wall_ms=(time.perf_counter() - ENTRY) * 1000)
        save(folder / "result.json", result)
        event("completed", frame_count=len(result["frames"]))
    except Exception as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc(), total_worker_wall_ms=(time.perf_counter() - ENTRY) * 1000)
        save(folder / "result.json", result)
        event("failed", error=repr(exc))
        raise


def snapshot_execution(entry):
    paths = [Path(__file__).resolve(), ROOT / "app/runtime.py", ROOT / "configs/evaluation.json",
             ROOT / ".venv/Lib/site-packages/onnxruntime/__init__.py"]
    snapshots = []
    for path in paths:
        snapshot = OUT / "sources" / (path.stem + "_" + sha(path)[:16] + path.suffix)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
        snapshots.append({"path": str(path), "sha256": sha(path), "snapshot": str(snapshot)})
    config = {"entry": entry, "order": ORDER, "warmup": WARMUP, "repeats": REPEATS, "timeout_seconds": TIMEOUT,
              "precision": "fp16", "torch_threads": 4, "opencv_threads": 2, "ort_intra_op_threads": 4,
              "seed": SEED, "model": str(MODEL), "model_sha256": sha(MODEL),
              "image_sha256": sha(ROOT / entry["image"]), "manifest_sha256": sha(ROOT / "data/manifest.json"),
              "changed_provider_option_only": "cudnn_conv_algo_search", "input_output": "CUDA tensor pointer IObinding",
              "numeric_tolerance": {"rtol": 1e-3, "atol": 1e-4,
                  "scope": "沿既有deploy_precheck工程logits容差，不新增FP16放宽；逐像素差异另列"},
              "existing_fp16_quality_protocol": {"path": "configs/evaluation.json", "miou_loss_pp": 0.5,
                                                "boundary_f1_loss_pp": 1.0, "full_quality_regression_executed": False},
              "timing_scope": "新Python进程冷启动；不清OS/驱动全局缓存；显式拆开CUDA context与session初始化",
              "sources": snapshots, "commands": [], "parent_command": sys.argv,
              "environment": {"python": sys.version, "platform": platform.platform(),
                              "packages": {name: importlib.metadata.version(name) for name in (
                                  "torch", "onnxruntime-gpu", "numpy", "opencv-python")}},
              "official_sources": ["https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#cudnn_conv_algo_search",
                  "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/onnxruntime/core/providers/cuda/nn/conv.cc"]}
    save(OUT / "config.json", config)
    return config


def summarize(results):
    import numpy as np
    import cv2
    rows, summaries = [], {}
    for parent_record in results:
        p = OUT / parent_record["run_id"] / "result.json"
        if p.exists():
            value = read(p)
            rows.append({**parent_record, "result": value})
        else:
            rows.append(parent_record)
    for policy in ("EXHAUSTIVE", "HEURISTIC"):
        valid = [r for r in rows if r["policy"] == policy and r.get("result", {}).get("completed")]
        warm = [f for r in valid for f in r["result"]["frames"] if f["kind"] == "measure"]
        fields = ("model_call_and_sync_ms", "pre_model_sync_ms", "h2d_normalize_enqueue_ms",
                  "restore_argmax_copy_ms", "pipeline_including_stage_log_gaps_ms")
        summaries[policy] = {"completed_processes": len(valid),
            "first_saved_mask_parent_ms": [r["result"]["first_saved_mask_parent_ms"] for r in valid],
            "first_model_ms": [r["result"]["first_frame"]["model_call_and_sync_ms"] for r in valid],
            "warm_30_per_process": {field: {"median": float(np.median([f[field] for f in warm])),
                                           "p95": float(np.percentile([f[field] for f in warm], 95)),
                                           "max": float(max(f[field] for f in warm))} for field in fields} if warm else {}}
    comparisons = []
    reference_run = next((r for r in rows if r.get("result", {}).get("completed")), None)
    if reference_run:
        reference_folder = OUT / reference_run["run_id"]
        with np.load(reference_folder / "first_logits.npz", allow_pickle=False) as archive:
            reference = archive["logits"].astype(np.float32)
        ref_mask = cv2.imread(str(reference_folder / "first_mask.png"), cv2.IMREAD_UNCHANGED)
        config = read(OUT / "config.json")
        tolerance = config["numeric_tolerance"]
        for row in rows:
            if not row.get("result", {}).get("completed"):
                continue
            folder = OUT / row["run_id"]
            with np.load(folder / "first_logits.npz", allow_pickle=False) as archive:
                value = archive["logits"].astype(np.float32)
            mask = cv2.imread(str(folder / "first_mask.png"), cv2.IMREAD_UNCHANGED)
            delta = np.abs(value - reference)
            comparisons.append({"run_id": row["run_id"], "policy": row["policy"], "reference_run": reference_run["run_id"],
                "shape_exact": value.shape == reference.shape, "max_abs_logits": float(delta.max()), "mean_abs_logits": float(delta.mean()),
                "allclose": value.shape == reference.shape and bool(np.allclose(value, reference, rtol=tolerance["rtol"], atol=tolerance["atol"])),
                "different_logits_values": int((value != reference).sum()), "different_mask_pixels": int((mask != ref_mask).sum()),
                "total_mask_pixels": int(ref_mask.size), "mask_class_agreement_not_accuracy": float((mask == ref_mask).mean())})
    old_reproduced = any(r.get("result", {}).get("first_frame", {}).get("model_call_and_sync_ms", 0) >= 60000 for r in rows)
    source = read(OUT / "config.json")["sources"]
    result = {"processes": rows, "summary": summaries, "numerical_comparisons": comparisons,
              "old_76_second_level_reproduced": old_reproduced, "default_runtime_changed": False,
              "source_files_unchanged_after_execution": all(sha(x["path"]) == x["sha256"] for x in source),
              "all_finite": all(r.get("result", {}).get("all_logits_finite", False) for r in rows),
              "profiles_run": 0, "legacy_630ms_copy_normalize_anomaly_resolved": False}
    save(OUT / "comparison.json", result)
    write_report(result)
    return result


def write_report(result):
    lines = []
    for row in result["processes"]:
        value = row.get("result", {})
        stages = value.get("startup_stages_ms", {})
        first = value.get("first_frame", {})
        lines.append(f'| {row["run_id"]} | {row["policy"]} | {value.get("completed", False)} | {stages.get("session_load")} | {first.get("model_call_and_sync_ms")} | {value.get("first_saved_mask_parent_ms")} |')
    table = "\n".join(lines)
    text = f"""# ORT cuDNN执行计划策略启动对照

固定旧19类models/yolo_960_fp16.onnx与data/manifest.json中首个holdout图。6个全新Python子进程按EXHAUSTIVE/HEURISTIC交替各3次，串行，每个120秒上限；首帧单列，5次warmup＋30次同图有限重复。CUDA tensor指针IObinding和旧960全视场预处理、GPU连续logits两次bilinear恢复保持一致。未改旧runtime/default、全局缓存、驱动或用户服务。

## 逐进程首结果

| 进程 | 策略 | 完成 | session load ms | 首model调用＋完成同步ms | 父进程至首mask保存ms |
| --- | --- | --- | --- | --- | --- |
{table}

完整阶段见每个进程stages.jsonl/result.json：stdlib、numpy/cv2、Torch、ORT导入，DLL预载，CUDA context初始化，session load，读图，预处理，H2D/normalize enqueue，pre-model sync，IObinding prepare，run_with_iobinding返回，完成同步，GPU恢复/argmax enqueue，mask CPU copy、post sync及保存。异步enqueue与同步等待分开，不能把等待漏掉。首帧阶段日志I/O空隙包含于总wall但不混进model调用计时；额外raw校验/证据保存另计，未把它当模型时间。首mask wall包含Python启动/导入及首图保存。

暖态30次/进程汇总：{result['summary']}。

## 策略含义、实际DLL与数值

实际providers与get_provider_options逐进程保存并核请求策略，拒绝CUDA未启用的静默回退。Torch报告cuDNN版本与本进程实际加载的cuDNN/CUDA/ORT DLL路径、cudnnGetVersion分开记录；模块查询在首结果后单列，没有初始化NVML，也没有逐API跟踪ORT DLL绑定。

官方CUDA EP页面写EXHAUSTIVE默认值，但固定ORT1.23.2 conv.cc在cuDNN9路径将0/1映射到cudnn_frontend HeurMode B/A并创建执行计划。因此本实验称执行计划策略对照，不预称已经做旧版cudnnFind穷举benchmark。来源：[CUDA EP说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#cudnn_conv_algo_search)、[ORT v1.23.2 conv.cc](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/onnxruntime/core/providers/cuda/nn/conv.cc)。

所有低分辨率logits finite={result['all_finite']}；跨进程/策略logits差、r1e-3/a1e-4工程数值门槛与原尺寸类别差见numerical_comparisons。该logits门槛沿既有deploy_precheck，不为本批放宽FP16；旧FP16质量回归门槛mIoU0.5pp/边界1pp仍保留但本批没有重跑完整质量集，不能由单图一致率代替准确率或完整质量通过。

## 结论与限制

旧76秒级首model异常本批复现={result['old_76_second_level_reproduced']}。若未复现，只能记“旧异常未复现，未证根治”；若策略表现稳定不同，也只能归当前硬件、版本、模型、首图和执行计划策略，不把单因果扩大到其他情况。torch.cudnn.benchmark不直接控制ORT。

旧630ms异常位于copy_normalize同步等待（约622.21ms，model约3.71ms）；本批没有据此宣布该异常修复。未清全局缓存，所以新进程不等于整机/驱动/文件缓存冷启动。没有额外profile，profiles_run=0，不把profile开销混入测速。源码执行前快照并核执行后未变={result['source_files_unchanged_after_execution']}；模型/输入/配置/命令/seed/版本见config.json和sources/。

是否采用建议需结合逐次结果和数值差异，本批不擅自更改默认策略。未测完整FP16质量回归、长时稳态、其他输入尺寸/模型、CM5或随身盒。

复现：`.venv/Scripts/python.exe app/ort_startup_probe_v1.py`。execution_lock.json限制本批一次6进程计划；当前结果已完成，不删除锁无界加跑。
"""
    (OUT / "ORT启动分段对照报告.md").write_text(text, encoding="utf-8")


def parent():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "execution_lock.json").open("x", encoding="utf-8") as stream:
        json.dump({"max_fresh_children": 6, "order": ORDER, "timeout_seconds": TIMEOUT}, stream)
    entry = next(x for x in read(ROOT / "data/manifest.json") if x["split"] == "holdout")
    config = snapshot_execution(entry)
    results = []
    for index, policy in enumerate(ORDER, 1):
        run_id = f"{index:02d}_{policy.lower()}"
        begin = time.perf_counter()
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--policy", policy,
                   "--run-id", run_id, "--parent-start", str(begin)]
        config["commands"].append(command)
        save(OUT / "config.json", config)
        parent_record = {"run_id": run_id, "policy": policy, "command": command}
        with (OUT / (run_id + "_stdout.log")).open("w", encoding="utf-8") as stdout, (OUT / (run_id + "_stderr.log")).open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                       creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
            parent_record["pid"] = process.pid
            save(OUT / "parent_progress.json", {"active": parent_record, "completed": results})
            try:
                parent_record["returncode"] = process.wait(timeout=TIMEOUT)
                parent_record["timed_out"] = False
            except subprocess.TimeoutExpired:
                # 只结束本次Popen返回的具体子进程；不按进程名或全局PID集合杀进程。
                process.kill()
                parent_record["returncode"] = process.wait(timeout=10)
                parent_record["timed_out"] = True
        parent_record["total_parent_wall_ms"] = (time.perf_counter() - begin) * 1000
        results.append(parent_record)
        save(OUT / "parent_progress.json", {"active": None, "completed": results})
        print(json.dumps({"finished": run_id, "returncode": parent_record["returncode"], "timed_out": parent_record["timed_out"],
                          "parent_wall_ms": parent_record["total_parent_wall_ms"]}), flush=True)
    result = summarize(results)
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in OUT.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps({"completed_processes": sum(r.get("result", {}).get("completed", False) for r in result["processes"]),
                      "old_76s_reproduced": result["old_76_second_level_reproduced"], "default_runtime_changed": False}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--policy", choices=["EXHAUSTIVE", "HEURISTIC"])
    parser.add_argument("--run-id")
    parser.add_argument("--parent-start", type=float)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        parent()


if __name__ == "__main__":
    main()

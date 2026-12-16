"""十类debug-only离线CPU入口：只用stdlib/ORT/NumPy/OpenCV，不导入Torch。"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

NAMES = ["步行硬质表面候选", "车行道路", "自然地面", "台阶结构", "路沿或地面突变边缘候选",
         "静态实体", "人", "车辆", "植被物体", "其他明确背景"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def checked(base, record):
    path = (base / record["path"]).resolve()
    if not path.is_relative_to(base.resolve()) or sha(path) != record["sha256"]:
        raise ValueError("离线包文件摘要不一致:" + record["path"])
    return path


def schema_check(schema):
    if (schema.get("version") != "pilot-v0.2" or schema.get("ignore_id") != 255
            or schema.get("allowed_values") != list(range(10)) + [255]
            or [(x.get("id"), x.get("name")) for x in schema.get("classes", [])] != list(enumerate(NAMES))):
        raise ValueError("需要pilot-v0.2精确十类语义")


def prepare(image, hw=(480, 640)):
    h, w = image.shape[:2]
    ih, iw = hw
    gain = min(ih / h, iw / w)
    nh, nw = round(h * gain), round(w * gain)
    top, left = (ih - nh) // 2, (iw - nw) // 2
    rgb = cv2.cvtColor(cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    rgb = cv2.copyMakeBorder(rgb, top, ih - nh - top, left, iw - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    array = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return array, {"reference_hw": [h, w], "tensor_hw": list(hw), "valid_hw": [nh, nw], "pad_top_left": [top, left],
                   "reference_to_input": [[nw / w, 0, left], [0, nh / h, top], [0, 0, 1]], "crop": False}


def restore(logits, tx):
    if logits.shape != (1, 10, 60, 80) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("需要有限[1,10,60,80] FP32连续logits")
    ih, iw = tx["tensor_hw"]
    h, w = tx["reference_hw"]
    nh, nw = tx["valid_hw"]
    top, left = tx["pad_top_left"]
    full = cv2.resize(logits[0].transpose(1, 2, 0), (iw, ih), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(full).all():
        raise ValueError("第一次恢复出现非有限logits")
    full = full[top:top + nh, left:left + nw]
    full = cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(full).all():
        raise ValueError("第二次恢复出现非有限logits")
    return full.argmax(2).astype(np.uint8)


def validate_session_metadata(metadata, config):
    checkpoint = config.get("source_checkpoint_sha256", "")
    if (len(checkpoint) != 64 or any(c not in "0123456789abcdef" for c in checkpoint)
            or config.get("trained_optimizer_steps") != 8
            or metadata.get("source_checkpoint_sha256") != checkpoint
            or metadata.get("trained_checkpoint_sha256") != checkpoint
            or metadata.get("trained_optimizer_steps") != "8"):
        raise ValueError("实际ONNX与配置的8步checkpoint来源不匹配")
    if (metadata.get("artifact_role") != "engineering_debug_only" or metadata.get("schema_version") != "pilot-v0.2"
            or json.loads(metadata.get("class_names_json", "null")) != NAMES
            or metadata.get("protocol") != "semantic10_continuous_logits_fp32"):
        raise ValueError("实际ONNX类别/角色元数据不匹配")


def check_saved_mask(path, mask, wh):
    saved = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if (saved is None or saved.ndim != 2 or saved.dtype != np.uint8
            or [saved.shape[1], saved.shape[0]] != list(wh) or set(np.unique(saved)) - set(range(10))
            or not np.array_equal(saved, mask)):
        raise ValueError("保存PNG尺寸/类别/逐值往返不一致")
    return True


def process_memory():
    if sys.platform.startswith("linux"):
        import resource
        fields = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, value = line.split(":", 1)
                fields[k + "_bytes"] = int(value.split()[0]) * 1024
        return {**fields, "ru_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
                "peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
        kernel, api = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        value = Counters()
        value.cb = ctypes.sizeof(value)
        if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
            raise OSError("读取本进程内存失败")
        return {"rss_bytes": value.rss, "peak_rss_bytes": value.peak_rss}
    return {"unavailable": platform.system()}


def run(config_path, output):
    begin = time.perf_counter()
    base = config_path.resolve().parent
    config = read(config_path)
    if (config.get("artifact_role") != "engineering_debug_only" or config.get("input_shape") != [1, 3, 480, 640]
            or config.get("output_shape") != [1, 10, 60, 80] or config.get("input_name") != "images"
            or config.get("output_name") != "logits" or config.get("dtype") != "float32"
            or config.get("preprocess") != "RGB/255; aspect-fit; pad114; no crop"
            or config.get("restore") != "two cv2.INTER_LINEAR logits resizes; crop padding; numpy argmax"
            or [s["id"] for s in config.get("samples", [])] != ["X01", "X14"]):
        raise ValueError("固定十类debug协议不匹配")
    schema = read(checked(base, config["schema"]))
    schema_check(schema)
    model = checked(base, config["model"])
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    load = time.perf_counter()
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    load_ms = (time.perf_counter() - load) * 1000
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("只允许CPUExecutionProvider")
    if (len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1
            or session.get_inputs()[0].shape != config["input_shape"] or session.get_outputs()[0].shape != config["output_shape"]
            or session.get_inputs()[0].type != "tensor(float)" or session.get_outputs()[0].type != "tensor(float)"
            or session.get_inputs()[0].name != "images" or session.get_outputs()[0].name != "logits"):
        raise ValueError("实际session shape/dtype/names不匹配")
    metadata = session.get_modelmeta().custom_metadata_map
    validate_session_metadata(metadata, config)
    rows = []
    for item in config["samples"]:
        path = checked(base, item["image"])
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or [image.shape[1], image.shape[0]] != item["wh"]:
            raise ValueError("图像尺寸或解码不匹配")
        array, tx = prepare(image)
        digest = hashlib.sha256(array.tobytes()).hexdigest()
        if digest != item["input_tensor_sha256"]:
            raise ValueError("预处理输入摘要与PC冻结输入不一致")
        t = time.perf_counter()
        raw = session.run(["logits"], {"images": array})[0]
        forward_ms = (time.perf_counter() - t) * 1000
        mask = restore(raw, tx)
        target = output / item["id"]
        np.savez_compressed(target.with_suffix(".npz"), logits=raw)
        ok, encoded = cv2.imencode(".png", mask)
        if not ok:
            raise ValueError("mask PNG编码失败")
        encoded.tofile(str(target.with_suffix(".png")))
        roundtrip = check_saved_mask(target.with_suffix(".png"), mask, item["wh"])
        rows.append({"id": item["id"], "image_sha256": sha(path), "input_tensor_sha256": digest,
                     "transform": tx, "raw_shape": list(raw.shape), "dtype": str(raw.dtype), "finite": bool(np.isfinite(raw).all()),
                     "raw_sha256": hashlib.sha256(raw.tobytes()).hexdigest(), "raw_file_sha256": sha(target.with_suffix(".npz")),
                     "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(), "mask_file_sha256": sha(target.with_suffix(".png")),
                     "mask_wh": [mask.shape[1], mask.shape[0]], "output_ids": np.unique(mask).tolist(),
                     "roundtrip_pass": roundtrip,
                     "single_forward_ms_not_benchmark": forward_ms})
    forbidden = [name for name in sys.modules if name == "torch" or name.startswith(("torch.", "cupy", "pycuda", "numba.cuda"))]
    if forbidden:
        raise RuntimeError("CPU入口意外导入Torch/CUDA Python模块")
    mapped_gpu_libraries = []
    if sys.platform.startswith("linux"):
        mapped_gpu_libraries = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                                       if any(s in line.lower() for s in ("libcuda", "libcudnn", "libcublas"))})
    result = {"artifact_role": "engineering_debug_only", "protocol": "semantic10_continuous_logits_fp32",
              "source_checkpoint_sha256": config["source_checkpoint_sha256"], "trained_optimizer_steps": 8,
              "config_sha256": sha(config_path), "model_sha256": sha(model), "schema_sha256": sha(checked(base, config["schema"])),
              "entry_source_sha256": sha(Path(__file__).resolve()), "providers": session.get_providers(),
              "actual_provider_options": session.get_provider_options(), "metadata": metadata,
              "samples": rows, "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
              "ort_version": ort.__version__, "numpy_version": np.__version__, "opencv_version": cv2.__version__,
              "forbidden_python_modules": forbidden, "torch_imported": "torch" in sys.modules,
              "cuda_python_imported": bool(forbidden), "mapped_gpu_libraries_linux": mapped_gpu_libraries,
              "process_memory": process_memory(), "session_load_ms": load_ms,
              "elapsed_ms_not_benchmark": (time.perf_counter() - begin) * 1000,
              "accuracy_evaluated": False, "background_services_controlled": False,
              "scope": "一次两图CPU通路，不给FPS/P95/10Hz或整机并行结论"}
    save(output / "result.json", result)
    print(json.dumps({"samples": len(rows), "torch_imported": False, "providers": session.get_providers(),
                      "output": str(output)}, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()

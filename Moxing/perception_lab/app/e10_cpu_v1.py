"""E末轮单档development_pilot_only离线CPU入口：只用stdlib/ORT/NumPy/OpenCV，不导入Torch。"""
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


PROFILES = {
    "h960_w544": ([1, 3, 960, 544], [1, 10, 120, 68]),
}
CHECKPOINT_SHA = "202c739f050442052dee588ee700e433df4203f09e77cc7439c55672686d4cdc"


def restore(logits, tx):
    shape = [1, 10, tx["tensor_hw"][0] // 8, tx["tensor_hw"][1] // 8]
    if list(logits.shape) != shape or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("需要该固定profile的有限十类FP32连续logits")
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


def validate_session_metadata(metadata, config, profile):
    expected = {
        "artifact_role": "development_pilot_only", "schema_version": "pilot-v0.2",
        "class_names_json": json.dumps(NAMES, ensure_ascii=False),
        "protocol": "semantic10_continuous_logits_fp32",
        "source_checkpoint_sha256": CHECKPOINT_SHA, "trained_optimizer_steps": "520",
        "source_checkpoint_path": config["source_checkpoint"]["path"],
        "training_contract_sha256": config["training_contract"]["sha256"],
        "training_contract_body_sha256": config["training_contract_body_sha256"],
        "schema_sha256": config["schema"]["sha256"], "profile": profile["id"],
        "training_stage": "E", "checkpoint_epoch": "20",
        "training_loss_variant": "head_warmup2_unweighted_CE_Dice", "inference_inputs": "images_only_RGB",
        "input_shape_json": json.dumps(profile["input_shape"]),
        "output_shape_json": json.dumps(profile["output_shape"]),
        "bundle_model_path": profile["model"]["path"],
    }
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("ONNX来源/合同/schema/520步/profile/路径元数据不匹配")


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
    if (config.get("artifact_role") != "development_pilot_only"
            or config.get("source_checkpoint", {}).get("sha256") != CHECKPOINT_SHA
            or config.get("trained_optimizer_steps") != 520
            or config.get("training_stage") != "E" or config.get("checkpoint_epoch") != 20
            or config.get("training_loss_variant") != "head_warmup2_unweighted_CE_Dice"
            or config.get("training_contract_body_sha256") != "d64c660d06fa6a0523b3e83a5af9fe8333872d8c3bde243b1c0ba70d521d552d"
            or config.get("preprocess") != "RGB/255; B long960 stride32; aspect-fit; pad114; no crop"
            or config.get("restore") != "two cv2.INTER_LINEAR logits resizes; crop padding; numpy argmax"
            or [p["id"] for p in config.get("profiles", [])] != list(PROFILES)
            or [s["id"] for s in config.get("samples", [])] != ["C05", "C17"]):
        raise ValueError("固定E末轮单档协议不匹配")
    schema_check(read(checked(base, config["schema"])))
    checked(base, config["training_contract"])
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    rows, session_rows = [], []
    for profile in config["profiles"]:
        expected_input, expected_output = PROFILES[profile["id"]]
        if profile["input_shape"] != expected_input or profile["output_shape"] != expected_output:
            raise ValueError("未验证profile或shape，拒绝运行")
        model = checked(base, profile["model"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        load = time.perf_counter()
        session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        session.disable_fallback()
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("只允许CPUExecutionProvider")
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].shape != expected_input
                or outputs[0].shape != expected_output or inputs[0].name != "images"
                or outputs[0].name != "logits" or inputs[0].type != "tensor(float)"
                or outputs[0].type != "tensor(float)"):
            raise ValueError("实际session shape/dtype/name不匹配")
        metadata = session.get_modelmeta().custom_metadata_map
        validate_session_metadata(metadata, config, profile)
        session_rows.append({"id": profile["id"], "model_sha256": sha(model), "metadata": metadata,
                             "providers": session.get_providers(), "load_ms": (time.perf_counter()-load)*1000})
        for item in [s for s in config["samples"] if s["profile"] == profile["id"]]:
            path = checked(base, item["image"])
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or [image.shape[1], image.shape[0]] != item["wh"]:
                raise ValueError("输入解码或尺寸不匹配")
            h, w = image.shape[:2]
            nh, nw = round(h * 960 / max(h, w)), round(w * 960 / max(h, w))
            if [(nh+31)//32*32, (nw+31)//32*32] != expected_input[2:]:
                raise ValueError("输入不属于固定C profile")
            array, tx = prepare(image, expected_input[2:])
            digest = hashlib.sha256(array.tobytes()).hexdigest()
            if digest != item["input_tensor_sha256"] or tx != item["transform"]:
                raise ValueError("输入SHA或变换不匹配")
            start = time.perf_counter()
            raw = session.run(["logits"], {"images": array})[0]
            forward_ms = (time.perf_counter()-start)*1000
            mask = restore(raw, tx)
            target = output / item["id"]
            np.savez_compressed(target.with_suffix(".npz"), logits=raw)
            ok, encoded = cv2.imencode(".png", mask)
            if not ok:
                raise ValueError("PNG编码失败")
            encoded.tofile(str(target.with_suffix(".png")))
            rows.append({"id": item["id"], "profile": profile["id"], "input_tensor_sha256": digest,
                         "transform": tx, "raw_shape": list(raw.shape), "dtype": str(raw.dtype),
                         "finite": bool(np.isfinite(raw).all()), "mask_file_sha256": sha(target.with_suffix(".png")),
                         "output_ids": np.unique(mask).tolist(),
                         "roundtrip_pass": check_saved_mask(target.with_suffix(".png"), mask, item["wh"]),
                         "single_forward_ms_not_benchmark": forward_ms})
        del session
    forbidden = [n for n in sys.modules if n == "torch" or n.startswith(("torch.", "cupy", "pycuda", "numba.cuda"))]
    if forbidden:
        raise RuntimeError("纯CPU子进程意外导入Torch/CUDA Python模块")
    result = {"artifact_role": "development_pilot_only", "source_checkpoint": config["source_checkpoint"],
              "trained_optimizer_steps": 520, "training_stage": "E", "checkpoint_epoch": 20,
              "training_loss_variant": "head_warmup2_unweighted_CE_Dice", "inference_inputs": "images_only_RGB",
              "config_sha256": sha(config_path), "entry_sha256": sha(Path(__file__)),
              "profiles": session_rows, "samples": rows, "torch_imported": "torch" in sys.modules,
              "forbidden_python_modules": forbidden, "providers": ["CPUExecutionProvider"],
              "python": sys.version, "platform": platform.platform(), "ort_version": ort.__version__,
              "numpy_version": np.__version__, "opencv_version": cv2.__version__, "process_memory": process_memory(),
              "elapsed_ms_not_benchmark": (time.perf_counter()-begin)*1000,
              "accuracy_pass": False, "board_executed": False, "new_optimizer_steps": 0}
    save(output / "result.json", result)
    print(json.dumps({"samples": len(rows), "torch_imported": False, "output": str(output)}, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()

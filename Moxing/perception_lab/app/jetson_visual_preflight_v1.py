"""迁移准备检查：ONNX静态检查与目标环境采样分开，不自动安装/构建引擎。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time


def command(arguments):
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=4)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": repr(exc)}


def inspect_model(path):
    import onnx
    model = onnx.load(path)
    onnx.checker.check_model(model)
    operators = dict(Counter(n.op_type for n in model.graph.node))
    domains = sorted({n.domain for n in model.graph.node})
    def tensors(values):
        return [{"name": v.name, "shape": [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim],
                 "onnx_element_type": v.type.tensor_type.elem_type} for v in values]
    inputs, outputs = tensors(model.graph.input), tensors(model.graph.output)
    assert len(inputs) == len(outputs) == 1
    assert inputs[0] == {"name": "images", "shape": [1, 3, 960, 544], "onnx_element_type": 1}
    assert outputs[0] == {"name": "logits", "shape": [1, 10, 120, 68], "onnx_element_type": 1}
    assert not (set(operators) & {"ArgMax", "NonMaxSuppression", "Loop", "Scan"})
    assert domains == [""]
    metadata = {x.key: x.value for x in model.metadata_props}
    assert metadata["source_checkpoint_sha256"] == "202c739f050442052dee588ee700e433df4203f09e77cc7439c55672686d4cdc"
    assert metadata["training_stage"] == "E" and metadata["checkpoint_epoch"] == "20"
    assert metadata["trained_optimizer_steps"] == "520"
    return {"scope": "onnx_static_audit_only", "model_path": str(path.resolve()),
            "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            "checker_passed": True, "inputs": inputs, "outputs": outputs,
            "opset": [{"domain": x.domain, "version": x.version} for x in model.opset_import],
            "operators": operators, "domains": domains, "model_metadata": metadata,
            "tensorrt_parser_tested": False, "engine_built": False, "jetson_executed": False,
            "precision_change_tested": False, "quality_accepted": False,
            "meaning": "原ONNX和语义可复用；算子清单正常不等于TensorRT解析或目标板通过"}


def inspect_target():
    result = {"scope": "target_environment_metadata_only", "machine": platform.machine(),
              "system": platform.system(), "python": platform.python_version(),
              "target_model": None, "target_eligible": False, "engine_built": False,
              "model_forward_calls": 0, "camera_started": False, "system_modified": False}
    path = Path("/proc/device-tree/model")
    if path.exists():
        result["target_model"] = path.read_text().rstrip("\x00")
    if (platform.system() != "Linux" or platform.machine() != "aarch64"
            or not result["target_model"] or "NVIDIA" not in result["target_model"]
            or "Jetson" not in result["target_model"]):
        result["status"] = "not_a_verified_jetson_target"
        return result
    result["target_eligible"] = True
    release = Path("/etc/nv_tegra_release")
    result["L4T_release"] = release.read_text().strip() if release.exists() else None
    result["installed_packages"] = command(["dpkg-query", "-W", "-f=${Package}\t${Version}\n",
                                            "nvidia-l4t-core", "nvidia-jetpack", "libnvinfer10", "libnvinfer-bin"])
    candidates = [shutil.which("trtexec"), "/usr/src/tensorrt/bin/trtexec"]
    result["trtexec"] = next((str(p) for p in candidates if p and Path(p).is_file()), None)
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            mem[key + "_bytes"] = int(value.split()[0]) * 1024
    result["memory"] = mem
    result["status"] = "environment_recorded_engine_and_parallel_validation_pending"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-model", type=Path)
    parser.add_argument("--inspect-target", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.inspect_model) == args.inspect_target:
        parser.error("只选择静态模型或目标环境其中一种检查")
    if args.out.exists():
        raise FileExistsError(args.out)
    result = inspect_model(args.inspect_model) if args.inspect_model else inspect_target()
    result["recorded_unix_s"] = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["scope", "checker_passed", "status", "target_eligible", "engine_built", "jetson_executed"] if k in result}, ensure_ascii=False))


if __name__ == "__main__":
    main()

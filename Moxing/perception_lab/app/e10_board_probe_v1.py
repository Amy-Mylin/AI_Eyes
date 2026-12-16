"""CM5 E两图六前向局部探针；守卫只结束本次子进程，不改服务或其他进程。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import time

GiB = 1024**3
MiB = 1024**2


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def system_sample(pid=None):
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemAvailable", "SwapTotal", "SwapFree"):
            mem[key+"_bytes"] = int(value.split()[0])*1024
    vm = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        key, value = line.split()
        if key in ("pswpin", "pswpout"):
            vm[key] = int(value)
    temperature = float(Path("/sys/class/thermal/thermal_zone0/temp").read_text())/1000
    result = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1)
    if result.returncode or "throttled=" not in result.stdout:
        raise RuntimeError("不能读取throttled，不绕过守卫")
    throttle = int(result.stdout.strip().split("=")[-1], 16)
    proc = {"pid": pid, "RSS_bytes": 0, "peak_RSS_bytes": 0}
    if pid:
        path = Path(f"/proc/{pid}/status")
        if path.exists():
            for line in path.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    proc["RSS_bytes"] = int(line.split()[1])*1024
                if line.startswith("VmHWM:"):
                    proc["peak_RSS_bytes"] = int(line.split()[1])*1024
    return {"monotonic_s": time.monotonic(), **mem, **vm, "temperature_c": temperature,
            "throttled_hex": hex(throttle), "throttled_bits": throttle, "process": proc,
            "loadavg": Path("/proc/loadavg").read_text().strip()}


def guard_reasons(current, initial):
    reasons = []
    if current["MemAvailable_bytes"] < 768*MiB:
        reasons.append("MemAvailable_below_768MiB")
    if max(current["process"]["RSS_bytes"], current["process"]["peak_RSS_bytes"]) > 768*MiB:
        reasons.append("own_inference_RSS_above_768MiB")
    if current["temperature_c"] >= 75:
        reasons.append("temperature_at_or_above_75C")
    if current["throttled_bits"] & ~initial["throttled_bits"]:
        reasons.append("new_throttle_or_power_warning_bits")
    if current["pswpin"] > initial["pswpin"] or current["pswpout"] > initial["pswpout"] or current["SwapFree_bytes"] < initial["SwapFree_bytes"]:
        reasons.append("new_system_swap_pressure")
    return reasons


def worker(config_path, out):
    import_started = time.perf_counter()
    import cv2
    import numpy as np
    import onnxruntime as ort
    from e10_cpu_v1 import checked, schema_check, prepare, restore, check_saved_mask, validate_session_metadata
    import_ms = (time.perf_counter()-import_started)*1000
    base = config_path.resolve().parent
    config = read(config_path)
    assert config["training_stage"] == "E" and config["checkpoint_epoch"] == 20 and config["trained_optimizer_steps"] == 520
    assert [s["id"] for s in config["samples"]] == ["C05", "C17"] and len(config["profiles"]) == 1
    schema_check(read(checked(base, config["schema"])))
    checked(base, config["training_contract"])
    profile = config["profiles"][0]
    assert profile["input_shape"] == [1, 3, 960, 544] and profile["output_shape"] == [1, 10, 120, 68]
    cv2.setNumThreads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    started = time.perf_counter()
    session = ort.InferenceSession(str(checked(base, profile["model"])), sess_options=options, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    load_ms = (time.perf_counter()-started)*1000
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert len(session.get_inputs()) == len(session.get_outputs()) == 1
    assert session.get_inputs()[0].shape == profile["input_shape"] and session.get_outputs()[0].shape == profile["output_shape"]
    assert session.get_inputs()[0].name == "images" and session.get_outputs()[0].name == "logits"
    assert session.get_inputs()[0].type == session.get_outputs()[0].type == "tensor(float)"
    validate_session_metadata(session.get_modelmeta().custom_metadata_map, config, profile)
    results = []
    for repeat in range(3):
        for item in config["samples"]:
            start = time.perf_counter()
            path = checked(base, item["image"])
            image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            array, tx = prepare(image, (960, 544))
            assert hashlib.sha256(array.tobytes()).hexdigest() == item["input_tensor_sha256"] and tx == item["transform"]
            prepared = time.perf_counter()
            raw = session.run(["logits"], {"images": array})[0]
            forwarded = time.perf_counter()
            mask = restore(raw, tx)
            ended = time.perf_counter()
            reference = np.load(base/"pc_reference"/(item["id"]+".npz"), allow_pickle=False)["logits"]
            reference_mask = cv2.imread(str(base/"pc_reference"/(item["id"]+".png")), cv2.IMREAD_UNCHANGED)
            assert raw.shape == reference.shape and np.isfinite(raw).all()
            close = bool(np.allclose(raw, reference, rtol=1e-3, atol=1e-4))
            coords = np.argwhere(mask != reference_mask)
            name = item["id"]+f"_r{repeat}"
            target = out/(name+".png")
            ok, encoded = cv2.imencode(".png", mask)
            assert ok
            encoded.tofile(str(target))
            check_saved_mask(target, mask, item["wh"])
            if repeat == 0:
                np.savez_compressed(out/(name+"_logits.npz"), logits=raw)
                np.savez_compressed(out/(name+"_differences.npz"), yx=coords,
                    board_class=mask[mask!=reference_mask], PC_class=reference_mask[mask!=reference_mask])
            process = system_sample(os.getpid())["process"]
            row = {"id":item["id"],"repeat":repeat,"first_pass_for_sample":repeat==0,"actual_inference_pid":os.getpid(),
                "preprocess_ms":(prepared-start)*1000,"forward_ms":(forwarded-prepared)*1000,
                "restore_ms":(ended-forwarded)*1000,"pipeline_ms_not_saving":(ended-start)*1000,
                "raw_allclose_rtol1e3_atol1e4":close,"max_abs_logits":float(np.abs(raw-reference).max()),
                "raw_array_sha256":hashlib.sha256(raw.tobytes()).hexdigest(),"input_array_sha256":item["input_tensor_sha256"],
                "pixel_differences":len(coords),"difference_yx_first20":coords[:20].tolist(),"PNG_roundtrip":True,"process_memory":process}
            results.append(row)
            save(out/"progress.json", {"completed_forwards":len(results),"last":row})
            if not close:
                raise RuntimeError("板端连续logits不在PC容差内，停止，不重试")
    assert "torch" not in sys.modules and len(results) == 6
    save(out/"worker_result.json", {"completed":True,"forwards":6,"samples":results,"import_ms":import_ms,
        "session_load_ms":load_ms,"actual_inference_pid":os.getpid(),"process_memory":system_sample(os.getpid())["process"],
        "ORT":ort.__version__,"NumPy":np.__version__,"OpenCV":cv2.__version__,"torch_imported":False,
        "providers":session.get_providers(),"threads":{"intra":2,"inter":1,"spin":0,"OpenCV":2},
        "scope":"两图6前向CPU文件回放；非隔离背景，非稳定P95/10Hz/热稳态/联合或相机深度验证"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            worker(args.config, args.out)
        except Exception as exc:
            save(args.out/"worker_error.json", {"error":repr(exc),"actual_inference_pid":os.getpid()})
            raise
        return
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    identity = {"hostname":socket.gethostname(),"machine":platform.machine(),"platform":platform.platform()}
    if sys.platform != "linux" or platform.machine() != "aarch64" or socket.gethostname().lower() != "eyes":
        save(out/"board_result.json", {"status":"blocked_identity","identity":identity,"forwards":0})
        raise SystemExit(2)
    try:
        initial = system_sample()
        reasons = guard_reasons(initial, initial)
        if initial["MemAvailable_bytes"] < 1.25*GiB:
            reasons.append("start_MemAvailable_below_1.25GiB")
        if initial["throttled_bits"] & 0xF:
            reasons.append("already_active_throttle_or_power_warning")
        if reasons:
            save(out/"board_result.json", {"status":"blocked_resources","identity":identity,"initial":initial,"reasons":reasons,"forwards":0})
            raise SystemExit(3)
        base = args.config.resolve().parent
        for record in read(base/"bundle_manifest.json"):
            path = (base/record["path"]).resolve()
            if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise RuntimeError("包文件SHA不一致:"+record["path"])
        top = subprocess.run(["ps","-eo","pid,comm,rss","--sort=-rss"],capture_output=True,text=True,timeout=1).stdout.splitlines()[:9]
        save(out/"start_resources.json", {"identity":identity,"initial":initial,"background_top_process_name_RSS":top,
            "other_processes_or_services_modified":False,"wall_cap_s":60,"internal_stop_s":58})
        command = [sys.executable,str(Path(__file__).resolve()),"--worker","--config",str(args.config.resolve()),"--out",str(out)]
        with (out/"worker_stdout.log").open("w",encoding="utf-8") as stdout, (out/"worker_stderr.log").open("w",encoding="utf-8") as stderr:
            child = subprocess.Popen(command,stdout=stdout,stderr=stderr,
                env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2"))
            stopped = []
            samples = []
            with (out/"resource_samples.jsonl").open("w",encoding="utf-8") as log:
                while child.poll() is None:
                    try:
                        sample = system_sample(child.pid)
                        samples.append(sample)
                        log.write(json.dumps(sample)+"\n");log.flush()
                        stopped = guard_reasons(sample, initial)
                    except Exception as exc:
                        stopped = ["guard_read_failure:"+repr(exc)]
                    if time.monotonic()-start >= 58:
                        stopped.append("wall_deadline_reserve_before_60s")
                    if stopped:
                        # 只杀由本探针创建、尚未退出的推理子进程，不触碰任何其他PID。
                        child.kill()
                        child.wait(timeout=1)
                        break
                    time.sleep(.1)
            child.wait(timeout=1)
        final = system_sample()
        result = read(out/"worker_result.json") if (out/"worker_result.json").exists() else None
        completed = child.returncode == 0 and result is not None and not stopped
        save(out/"board_result.json", {"status":"completed_local_probe" if completed else "stopped_or_failed",
            "identity":identity,"worker_pid":child.pid,"returncode":child.returncode,"stop_reasons":stopped,
            "wall_seconds_including_import":time.monotonic()-start,"wall_cap_s":60,"initial":initial,"final":final,
            "max_sampled_own_RSS_bytes":max((s["process"]["RSS_bytes"] for s in samples),default=0),
            "max_observed_own_peak_RSS_bytes":max((s["process"]["peak_RSS_bytes"] for s in samples),default=0),
            "min_MemAvailable_bytes":min((s["MemAvailable_bytes"] for s in samples),default=initial["MemAvailable_bytes"]),
            "worker_result":result,"background_isolated":False,"other_processes_killed":False,
            "camera_depth_joint_test":False,"two_workday_window_started":False})
        print(json.dumps({"completed":completed,"worker_pid":child.pid,"forwards":result["forwards"] if result else None,"stop_reasons":stopped},ensure_ascii=False))
        raise SystemExit(0 if completed else 4)
    except Exception as exc:
        save(out/"board_result.json", {"status":"preflight_or_guard_error","identity":identity,"error":repr(exc),"wall_seconds":time.monotonic()-start})
        raise


if __name__ == "__main__":
    main()

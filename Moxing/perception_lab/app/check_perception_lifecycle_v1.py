"""生命周期故障注入；假帧/假模型不代表任何真实感知、质量或性能结果。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/perception_lifecycle_v1"


def worker(case, output):
    sys.path.insert(0, str(ROOT/"app"))
    import numpy as np
    import cv2
    import video
    import e10_candidate_runtime_v1 as candidate
    from perception_result_v1 import validate_result
    # 不调用真实权重构造、不碰CUDA上下文；只测试主程序的生命周期分支。
    for name in ("reset_peak_memory_stats", "synchronize"):
        setattr(video.torch.cuda, name, lambda: None)
    for name in ("max_memory_allocated", "max_memory_reserved", "memory_allocated", "memory_reserved"):
        setattr(video.torch.cuda, name, lambda: 0)
    opened = []
    writers = []
    monitors = []
    first_infer_done = threading.Event()

    class FakeCapture:
        def __init__(self, source):
            self.position = 0
            self.released = False
            self.read_after_release = 0
            opened.append(self)
        def isOpened(self):
            return case != "open_failure"
        def get(self, key):
            return {cv2.CAP_PROP_FPS: 100, cv2.CAP_PROP_FRAME_COUNT: 8,
                    cv2.CAP_PROP_POS_FRAMES: self.position,
                    cv2.CAP_PROP_POS_MSEC: max(0, self.position-1)*10}.get(key, 0)
        def getBackendName(self):
            return "SYNTHETIC_LIFECYCLE_ONLY"
        def set(self, key, value):
            self.position = 0
            return True
        def read(self):
            if self.released:
                self.read_after_release += 1
                raise RuntimeError("capture used after release")
            if case == "producer_failure" and self.position == 2:
                first_infer_done.wait(1)
                raise RuntimeError("synthetic_producer_failure")
            if case == "early_decode_false" and self.position == 2:
                return False, None
            if case == "first_decode_failure":
                return False, None
            if self.position >= 8:
                return False, None
            self.position += 1
            return True, np.zeros((24, 32, 3), dtype=np.uint8)
        def release(self):
            self.released = True

    class FakeWriter:
        def __init__(self, *a, **k):
            self.released = False
            self.writes_after_failure = 0
            writers.append(self)
        def isOpened(self):
            return case != "writer_open_failure"
        def write(self, image):
            if case == "writer_write_failure":
                raise RuntimeError("synthetic_writer_write_failure")
            if self.released:
                raise RuntimeError("writer used after release")
        def release(self):
            self.released = True

    class FakeMonitor:
        def __init__(self, path):
            self.file = Path(path).open("w", encoding="utf-8")
            monitors.append(self)
            if case == "monitor_initialization_failure":
                raise RuntimeError("synthetic_monitor_partial_initialization_failure")
            self.stop = threading.Event()
            self.thread = threading.Thread(target=self._sample, name="synthetic-resource-monitor", daemon=True)
            self.thread.start()
        def _sample(self):
            if case == "monitor_thread_failure":
                first_infer_done.wait(1)
                raise RuntimeError("synthetic_monitor_sampling_thread_failure")
            self.stop.wait()
        def finish(self):
            self.stop.set()
            self.thread.join(timeout=1)
            self.file.close()
            if case == "monitor_finish_failure":
                raise RuntimeError("synthetic_monitor_finish_failure")
            return {"scope": "synthetic_resource_monitor_only", "samples": []}

    schema = json.loads((ROOT/"configs/head_warmup_development_v1/admission.json").read_text(encoding="utf-8"))["taxonomy"]
    fake_model_calls = []
    class FakeModel:
        def __init__(self, **kwargs):
            if case == "model_load_failure":
                raise RuntimeError("synthetic_model_load_failure")
            self.label = "SYNTHETIC LIFECYCLE MODEL — NOT PERCEPTION"
            self.load_ms = 0
            self.colors = np.array([r["rgb"] for r in schema["classes"]], np.uint8)
            self.info = {"model_id":"synthetic_lifecycle_only", "weight_sha256":"0"*64,
                         "names":{r["id"]:r["name"] for r in schema["classes"]}}
        def infer(self, image):
            fake_model_calls.append(time.monotonic_ns())
            if case == "warmup_failure":
                raise RuntimeError("synthetic_warmup_failure")
            if case == "inference_failure" and len(fake_model_calls) == 2:
                raise RuntimeError("synthetic_inference_failure")
            if case in ("keyboard_interrupt", "startup_keyboard_interrupt"):
                raise KeyboardInterrupt()
            # 稍作调度让 producer/consumer 有机会真正交叉运行，不测速度。
            time.sleep(.008)
            first_infer_done.set()
            return np.zeros(image.shape[:2], np.uint8), {key:1.0 for key in
                ("preprocess_ms","copy_normalize_ms","model_ms","postprocess_ms","pipeline_ms")}, {"original_hw":list(image.shape[:2]),"tensor_hw":[32,32]}

    video.cv2.VideoCapture = FakeCapture
    video.cv2.VideoWriter = FakeWriter
    video.cv2.imshow = lambda *a: None
    video.cv2.destroyAllWindows = lambda: None
    video.cv2.waitKey = lambda *a: ord("q") if case == "user_Q" else (27 if case == "user_Esc" else -1)
    video.ResourceMonitor = FakeMonitor
    candidate.Semantic10E = FakeModel
    def render(image, lines, **kwargs):
        if case == "consumer_failure":
            raise RuntimeError("synthetic_consumer_render_failure")
        return image
    video.annotate = render
    source = output.parent/"synthetic_local_file.bin"
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        source.write_bytes(b"LIFECYCLE TEST ONLY; NOT VIDEO OR PERCEPTION")
    argv = ["video.py", str(source), "--profile", "e10-dev", "--model", "yolo", "--precision", "fp32",
            "--mode", "sequential", "--diagnostics", "sampled", "--out", str(output)]
    if case in ("consumer_failure","writer_open_failure","writer_write_failure","user_Q","user_Esc"):
        argv += ["--record"]
    if case in ("user_Q","user_Esc"):
        argv += ["--show"]
    if case in ("warmup_failure","startup_keyboard_interrupt"):
        argv += ["--warmup-frames","1"]
    sys.argv = argv
    started = time.perf_counter()
    code = video.main()
    state = json.loads((output/"startup_status.json").read_text(encoding="utf-8"))
    terminal = json.loads((output/"terminal_event.json").read_text(encoding="utf-8"))
    records = [json.loads(x) for x in (output/"perception_results.jsonl").read_text(encoding="utf-8").splitlines()] if (output/"perception_results.jsonl").exists() else []
    for record in records:
        validate_result(record)
    failures = terminal["errors"]
    if failures:
        first_error_ns = min(r["monotonic_ns"] for r in failures)
        assert all(r["completed_monotonic_ns"] <= first_error_ns for r in records if r["computed_valid"])
        if any(r["computed_valid"] for r in records):
            assert records[-1]["status"] == "error" and records[-1]["mask"] is None
    live = [t.name for t in threading.enumerate() if t.name.startswith(("video-","synthetic-resource"))]
    assert not live, live
    assert all(c.released and not c.read_after_release for c in opened)
    assert all(w.released for w in writers)
    assert all(m.file.closed for m in monitors)
    assert not terminal["output_available"] and not state["replay_ready"] and not state["latest_result_usable"]
    evidence = {"case":case,"scope":"synthetic lifecycle fault injection; no real model loaded",
        "returncode":code,"state":state["current_state"],"reason":terminal["reason"],
        "elapsed_inside_main_s":time.perf_counter()-started,"state_events":[r["state"] for r in state["events"]],
        "cleanup":terminal["cleanup"],"cleanup_complete":terminal["cleanup_complete"],
        "all_capture_writer_monitor_closed":True,"live_test_threads":live,
        "no_computed_valid_after_failure":True,"terminal_invalidates_previous_result":True,
        "fake_infer_calls":len(fake_model_calls),"real_model_weight_loads":0,"real_model_forwards":0,
        "protocol_statuses":[r["status"] for r in records],"run_id":state["run_id"]}
    if case == "reentry_state":
        original_bytes = (output/"startup_status.json").read_bytes()
        try:
            video.main()
        except FileExistsError:
            pass
        else:
            raise RuntimeError("existing run directory was not refused")
        assert (output/"startup_status.json").read_bytes() == original_bytes
        assert video._candidate_startup is None
        second = output/"next_missing_input"
        sys.argv = ["video.py",str(OUT/"does_not_exist.mp4"),"--profile","e10-dev",
                    "--precision","fp32","--out",str(second)]
        assert video.main() == 1
        next_state = json.loads((second/"startup_status.json").read_text(encoding="utf-8"))
        assert next_state["current_state"] == "error" and not next_state["replay_ready"]
        assert next_state["run_id"] != state["run_id"]
        assert all(e["state"] != "replay_ready" for e in next_state["events"])
        evidence["existing_directory_unchanged_and_next_run_never_reuses_ready"] = True
    (output/"lifecycle_test.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    # 真实CLI同样根据main的返回码退出，不把error状态仅留在JSON里。
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.case:
        return worker(args.case, args.out)
    cases = [("normal_EOF","completed",0),("open_failure","error",1),("first_decode_failure","error",1),
        ("monitor_initialization_failure","error",1),("model_load_failure","error",1),("warmup_failure","error",1),
        ("producer_failure","error",1),("early_decode_false","error",1),("inference_failure","error",1),
        ("consumer_failure","error",1),("writer_open_failure","error",1),("writer_write_failure","error",1),
        ("user_Q","stopped",0),("user_Esc","stopped",0),("keyboard_interrupt","stopped",0),
        ("startup_keyboard_interrupt","stopped",0),("monitor_finish_failure","error",1)]
    (OUT/"synthetic_local_file.bin").write_bytes(b"LIFECYCLE TEST ONLY; NOT VIDEO OR PERCEPTION")
    rows = []
    for case, state, expected_code in cases:
        output = OUT/case
        if output.exists():
            raise RuntimeError("测试输出已存在，不覆盖："+case)
        command = [sys.executable,str(Path(__file__).resolve()),"--case",case,"--out",str(output)]
        started = time.perf_counter()
        process = subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding="utf-8",timeout=25,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        (OUT/(case+"_stdout.log")).write_text(process.stdout,encoding="utf-8")
        (OUT/(case+"_stderr.log")).write_text(process.stderr,encoding="utf-8")
        if not (output/"lifecycle_test.json").exists():
            raise RuntimeError(f"{case}测试中断：{process.stderr[-1500:]}")
        record = json.loads((output/"lifecycle_test.json").read_text(encoding="utf-8"))
        assert process.returncode == record["returncode"] == expected_code, (case,process.returncode,record)
        assert record["state"] == state, (case,record)
        record.update(command=command, subprocess_wall_s=time.perf_counter()-started, passed=True)
        rows.append(record)
        (OUT/"checks.json").write_text(json.dumps({"passed_so_far":len(rows),"rows":rows,"real_model_forwards":0},ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({"case":case,"state":state,"exitcode":process.returncode,"passed":True}),flush=True)
    assert len({r["run_id"] for r in rows}) == len(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

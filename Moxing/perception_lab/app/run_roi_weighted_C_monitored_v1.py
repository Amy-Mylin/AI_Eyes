"""一次运行已放行C；外层仅记录子进程日志和Windows内存，不改训练条件。"""
import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/roi_weighted_development_v1"


class Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]


def main():
    marker = OUT / "monitored_execution_lock.json"
    command = [sys.executable, "-u", str(ROOT / "app/roi_weighted_development_v1.py"), "execute"]
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"command": command, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, stream)
    api = ctypes.WinDLL("psapi")
    api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    samples, peak_rss, maximum_rss = 0, 0, 0
    errors = []
    start = time.perf_counter()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with (OUT / "C_execution_stdout.log").open("w", encoding="utf-8") as stdout:
        with (OUT / "C_execution_stderr.log").open("w", encoding="utf-8") as stderr:
            child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, env=env,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            while child.poll() is None:
                value = Counters()
                value.cb = ctypes.sizeof(value)
                if api.GetProcessMemoryInfo(wintypes.HANDLE(int(child._handle)), ctypes.byref(value), value.cb):
                    samples += 1
                    peak_rss = max(peak_rss, value.peak_rss)
                    maximum_rss = max(maximum_rss, value.rss)
                else:
                    errors.append(ctypes.get_last_error())
                time.sleep(1)
    result = {"command": command, "returncode": child.returncode, "child_pid": child.pid,
              "wrapper_elapsed_seconds": time.perf_counter() - start, "sample_interval_seconds": 1,
              "memory_samples": samples, "windows_reported_peak_process_rss_bytes": peak_rss,
              "max_sampled_process_rss_bytes": maximum_rss, "memory_errors": errors,
              "scope": "子进程实际内存；GPU分配峰值由训练器记录；非整机总内存/随身盒负载"}
    (OUT / "C_process_resource_monitor.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    raise SystemExit(child.returncode)


if __name__ == "__main__":
    main()

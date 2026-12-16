"""只读记录板端系统与背景负载；不停止服务、不采集音视频。"""

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def command(args):
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=10)
        return {"returncode": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def main():
    packages = {}
    for name in ("onnxruntime", "numpy", "opencv-python-headless"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(), "machine": platform.machine(),
        "kernel": platform.release(), "python": platform.python_version(),
        "model": Path("/proc/device-tree/model").read_text().rstrip("\x00"),
        "os_release": Path("/etc/os-release").read_text(),
        "packages": packages, "cpu_count": os.cpu_count(), "load_average": os.getloadavg(),
        "meminfo": {k: mem[k].strip() for k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Cached", "Shmem")},
        "vmstat_swap_pages": {k: int(vm[k]) for k in ("pswpin", "pswpout")},
        "home_free_bytes": shutil.disk_usage(Path.home()).free,
        "cpu_governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
        "temperature": command(["vcgencmd", "measure_temp"]),
        "throttled": command(["vcgencmd", "get_throttled"]),
        "cpu_clock": command(["vcgencmd", "measure_clock", "arm"]),
        "existing_user_services": command(["systemctl", "--user", "show", "llama-vlm.service", "edge-ai.service",
                                           "-p", "Id", "-p", "ActiveState", "-p", "SubState", "-p", "MainPID"]),
        "top_memory_processes": command(["ps", "-eo", "pid,comm,pcpu,rss", "--sort=-rss"]),
        "scope": "背景负载快照；RSS不能相加代替整机实际已用内存；未修改服务",
    }
    if "stdout" in result["top_memory_processes"]:
        result["top_memory_processes"]["stdout"] = "\n".join(result["top_memory_processes"]["stdout"].splitlines()[:15])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

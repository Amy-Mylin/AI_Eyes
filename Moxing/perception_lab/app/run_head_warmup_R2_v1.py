"""按授权串行执行D/E，每阶段独立Python进程，CPU峰值由真实训练进程内采集。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/head_warmup_development_v1"


def main():
    with (OUT / "R2_execution_lock.json").open("x", encoding="utf-8") as stream:
        json.dump({"stages": ["D", "E"], "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, stream)
    rows = []
    for stage in ("D", "E"):
        command = [sys.executable, "-u", str(ROOT / "app/head_warmup_development_v1.py"), "execute", "--stage", stage]
        started = time.perf_counter()
        with (OUT / (stage + "_stdout.log")).open("w", encoding="utf-8") as stdout:
            with (OUT / (stage + "_stderr.log")).open("w", encoding="utf-8") as stderr:
                process = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                    env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=subprocess.CREATE_NO_WINDOW)
        record = {"stage": stage, "command": command, "returncode": process.returncode,
                  "wrapper_elapsed_seconds": time.perf_counter()-started}
        rows.append(record)
        (OUT / "R2_process_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if process.returncode:
            raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()

"""用户已允许的隔离测试；临时停两项既有服务，退出时恢复原活动状态。"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNITS = ("edge-ai.service", "llama-vlm.service")
child = None


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def unit_state(unit):
    result = subprocess.run(["systemctl", "--user", "show", unit,
                             "-p", "LoadState", "-p", "ActiveState", "-p", "SubState", "-p", "MainPID"],
                            check=True, capture_output=True, text=True, timeout=15)
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def service_action(action, unit):
    result = subprocess.run(["systemctl", "--user", action, unit], capture_output=True, text=True, timeout=45)
    return {"action": action, "unit": unit, "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr, "state_after": unit_state(unit)}


def probe(path):
    result = subprocess.run([sys.executable, str(ROOT / "app/cm5_system_probe_v1.py")],
                            capture_output=True, text=True, check=True, timeout=25)
    path.write_text(result.stdout, encoding="utf-8")


def interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def stop_owned_child():
    global child
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)


def main():
    global child
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["quick", "sustain"], required=True)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--threads", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--restore", choices=["baseline", "per_class"], default="baseline")
    parser.add_argument("--overlay-impl", choices=["numpy", "opencv_lut"], default="numpy")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 10 <= args.seconds <= 1800:
        parser.error("每次限定10～1800秒")
    if not sys.platform.startswith("linux") or "Compute Module 5" not in Path("/proc/device-tree/model").read_text():
        raise RuntimeError("本入口仅允许在已确认的CM5运行")
    args.out.mkdir(parents=True, exist_ok=False)
    original = {unit: unit_state(unit) for unit in UNITS}
    if any(s.get("LoadState") != "loaded" or s.get("ActiveState") not in {"active", "inactive"} for s in original.values()):
        raise RuntimeError("服务状态不明确，未执行暂停")
    ledger = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "authorization": "用户恢复测试：现在可以弄了；发现服务被重新启动后再次明确：你可以把那两个服务关闭了。测试期间阻止启动，结束后按此前约定恢复。",
              "before": original, "actions": [], "runs": [], "stage": args.stage,
              "scope": "仅暂停两项已知用户AI服务；系统桌面和其他系统后台保留，不等于整机并行验收"}
    save(args.out / "service_control.json", ledger)
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    guard_files = []
    guard_marker = Path(f"/run/user/{os.getuid()}/ai-eyes-perception-benchmark-block")
    try:
        probe(args.out / "system_before.json")
        # 运行时条件阻止其他程序重启这两项服务；原服务文件、开机启用状态不变。
        destinations = [Path(f"/run/user/{os.getuid()}/systemd/user/{unit}.d/90-ai-eyes-perception-test.conf") for unit in UNITS]
        if guard_marker.exists() or any(p.exists() for p in destinations):
            raise RuntimeError("发现已有测试保护文件，不覆盖其他运行")
        guard_marker.write_text(str(args.out), encoding="utf-8")
        for path in destinations:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"[Unit]\nConditionPathExists=!{guard_marker}\n", encoding="utf-8")
            guard_files.append(path)
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True, timeout=20)
        ledger["runtime_guard_files"] = [str(p) for p in guard_files]
        ledger["runtime_guard_marker"] = str(guard_marker)
        save(args.out / "service_control.json", ledger)
        for unit in UNITS:
            if original[unit]["ActiveState"] == "active":
                action = service_action("stop", unit)
                ledger["actions"].append(action)
                save(args.out / "service_control.json", ledger)
                if action["returncode"] or action["state_after"]["ActiveState"] != "inactive":
                    raise RuntimeError(f"未能确认停止{unit}")
        probe(args.out / "system_isolated.json")
        print(json.dumps({"stage": args.stage, "services": "known AI services inactive", "seconds_per_run": args.seconds}), flush=True)
        cases = [("baseline", 2), ("per_class", 2), ("baseline", 4), ("per_class", 4)] if args.stage == "quick" else [(args.restore, args.threads)]
        for method, threads in cases:
            name = f"{method}_t{threads}"
            cmd = [sys.executable, str(ROOT / "app/cm5_pipeline_benchmark_v1.py"),
                   "--threads", str(threads), "--restore", method, "--seconds", str(args.seconds),
                   "--warmup", "8", "--overlay", "--overlay-impl", args.overlay_impl,
                   "--compare-pc-masks", "--save-first", "--out", str(args.out / name)]
            with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic() + args.seconds + 90
                guard_checks = 0
                while True:
                    try:
                        code = child.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("测试超时")
                        states = {u: unit_state(u) for u in UNITS}
                        if any(s["ActiveState"] != "inactive" or s["MainPID"] != "0" for s in states.values()):
                            ledger["isolation_lost"] = states
                            raise RuntimeError("后台AI服务重新运行，中止受干扰测试")
                        guard_checks += 1
            final_states = {u: unit_state(u) for u in UNITS}
            if any(s["ActiveState"] != "inactive" or s["MainPID"] != "0" for s in final_states.values()):
                raise RuntimeError("测试结束时隔离已失效")
            ledger["runs"].append({"name": name, "command": cmd, "returncode": code, "isolation_checks": guard_checks, "final_service_states": final_states})
            save(args.out / "service_control.json", ledger)
            if code:
                raise RuntimeError(f"测试失败，保留日志：{name}")
            summary = json.loads((args.out / name / "summary.json").read_text())
            print(json.dumps({"run": name, "frames": summary["frames"],
                              "p95_ms": summary["latency"]["frame_ms"]["p95"],
                              "fps": summary["throughput_file_replay_fps"],
                              "peak_mib": summary["peak_process_memory"]["ru_maxrss"] / 1024}), flush=True)
        ledger["test_completed"] = True
    except BaseException as error:
        ledger["test_completed"] = False
        ledger["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        stop_owned_child()
        for path in guard_files:
            path.unlink(missing_ok=True)
        if guard_files:
            guard_marker.unlink(missing_ok=True)
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True, timeout=20)
        ledger["runtime_guards_removed"] = bool(guard_files) and all(not p.exists() for p in guard_files) and not guard_marker.exists()
        # 先恢复模型服务，再恢复原先活动的前端；不启用原先没有运行的服务。
        for unit in reversed(UNITS):
            if original[unit]["ActiveState"] == "active":
                try:
                    ledger["actions"].append(service_action("start", unit))
                except Exception as error:
                    ledger["actions"].append({"action": "start", "unit": unit, "error": repr(error)})
        ledger["after"] = {unit: unit_state(unit) for unit in UNITS}
        ledger["original_active_states_restored"] = all(ledger["after"][unit]["ActiveState"] == state["ActiveState"] for unit, state in original.items())
        ledger["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save(args.out / "service_control.json", ledger)
        probe(args.out / "system_after_restore.json")
        print(json.dumps({"original_service_states_restored": ledger["original_active_states_restored"]}), flush=True)


if __name__ == "__main__":
    main()

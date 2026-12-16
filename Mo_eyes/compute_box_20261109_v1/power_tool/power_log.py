"""被动记录和离线判定；导入本模块不会接触设备。"""
import argparse
import csv
import hashlib
import json
import math
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAMP = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})\b")
VDD = re.compile(r"\bVDD_IN (\d+)mW/(\d+)mW/(\d+)mW\b")
TJ = re.compile(r"\btj@(\d+(?:\.\d+)?)C/(\d+(?:\.\d+)?)C\b")


def digest(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def parse_time(value, tegra_offset=None):
    if not value or not value.strip():
        raise ValueError("缺少时间")
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        dt = datetime.strptime(value.strip(), "%m-%d-%Y %H:%M:%S")
    if dt.tzinfo is None:
        if tegra_offset is None:
            raise ValueError("CSV时间必须带时区偏移，如+08:00")
        sign = 1 if tegra_offset[0] == "+" else -1
        hours, minutes = map(int, tegra_offset[1:].split(":"))
        dt = dt.replace(tzinfo=timezone(sign*timedelta(hours=hours, minutes=minutes)))
    return dt.timestamp()


def number(value, label):
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{label} 非有限或负值")
    return v


def read_tegrastats(path, utc_offset):
    rows, errors = [], []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s, v, t = STAMP.search(line), VDD.search(line), TJ.search(line)
        if not (s and v and t):
            errors.append(f"{path.name}:{i}: 时间/VDD_IN/tj 格式缺失")
            continue
        try:
            rows.append({"t": parse_time(s.group(1), utc_offset), "vdd_in_W": number(v.group(1), "VDD_IN") / 1000,
                         "tj_C": number(t.group(1), "tj"), "line": i})
        except ValueError as exc:
            errors.append(f"{path.name}:{i}: {exc}")
    return rows, errors


def read_csv(path, fields):
    if path is None:
        return [], []
    rows, errors = [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or any(c not in reader.fieldnames for c in fields):
            return [], [f"{path.name}: 缺列 {fields}"]
        for i, row in enumerate(reader, 2):
            try:
                item = {"t": parse_time(row["timestamp"]), "line": i}
                for col in fields:
                    if col != "timestamp":
                        item[col] = row[col].strip() if row[col] is not None else ""
                rows.append(item)
            except (ValueError, KeyError, AttributeError) as exc:
                errors.append(f"{path.name}:{i}: {exc}")
                # 保留坏时间行的位置，防止积分跨过被丢弃的原始记录。
                rows.append({"t": None,"line": i,"invalid_timestamp": True,
                             **{col:(row.get(col) or "").strip() for col in fields if col!="timestamp"}})
    return rows, errors


def timeline(rows, name, gap_s):
    issues = []
    if len(rows) < 2:
        issues.append(f"{name}: 少于2点")
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0:
            issues.append(f"{name}:{b['line']}: 时间倒序或重复")
        elif dt > gap_s:
            issues.append(f"{name}:{b['line']}: 丢样 {dt:.1f}s")
    return issues


def grouped_timeline(rows, field, name, gap_s):
    """多测点可同时间；只在同一测点与阶段内检查时间连续性。"""
    groups = {}
    for r in rows:
        if r.get("t") is None:
            continue
        key = (r.get(field), r.get("phase"))
        groups.setdefault(key, []).append(r)
    return [issue for key, group in groups.items()
            for issue in timeline(group, f"{name}:{key[0]}:{key[1]}", gap_s)]


def evaluate(args):
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    limits = cfg["exploratory_thresholds_not_frozen"]
    files = {"config": digest(cfg_path)}
    issues, failures = [], []
    tegra = []
    if args.tegrastats:
        path = Path(args.tegrastats); files["tegrastats"] = digest(path)
        tegra, err = read_tegrastats(path, cfg["tegrastats_utc_offset"]); issues += err + timeline(tegra, "tegrastats", limits["max_sample_gap_s"])
    dc = []
    if args.dc:
        path = Path(args.dc); files["dc"] = digest(path)
        dc, err = read_csv(path, ["timestamp", "phase", "measurement_point", "voltage_V", "current_A"])
        issues += err + grouped_timeline(dc, "measurement_point", "dc", limits["max_sample_gap_s"])
        if not dc: issues.append("dc: 空数据")
        for r in dc:
            if r["t"] is None: continue
            try:
                if r["measurement_point"] not in ("USB_C1_output", "carrier_DC_input"):
                    raise ValueError("measurement_point 必须为 USB_C1_output 或 carrier_DC_input")
                if r["phase"] not in cfg["required_phases"]:
                    raise ValueError("phase 不在约定阶段")
                r["voltage_V"] = number(r["voltage_V"], "voltage_V")
                r["current_A"] = number(r["current_A"], "current_A")
                r["power_W"] = r["voltage_V"] * r["current_A"]
                r["failed"] = False
                if r["voltage_V"] < cfg["source"]["carrier_input_min_V"] or r["voltage_V"] > cfg["source"]["carrier_input_max_V"]:
                    failures.append(f"dc:{r['line']}: 超出载板9-19V输入范围")
                    r["failed"] = True
                if r["voltage_V"] < limits["input_low_V"] or r["voltage_V"] > limits["input_high_V"]:
                    failures.append(f"dc:{r['line']}: 偏离探索性15V窗口")
                    r["failed"] = True
                if r["power_W"] > limits["power_limit_W"] or r["current_A"] > cfg["source"]["pd_15V_max_A"]:
                    failures.append(f"dc:{r['line']}: 超出15V/3A/45W额度")
                    r["failed"] = True
            except ValueError as exc:
                issues.append(f"dc:{r['line']}: {exc}")
    temp = []
    if args.temperature:
        path = Path(args.temperature); files["temperature"] = digest(path)
        temp, err = read_csv(path, ["timestamp", "phase", "sensor_location", "temperature_C"])
        issues += err + grouped_timeline(temp, "sensor_location", "temperature", limits["max_sample_gap_s"])
        if not temp: issues.append("temperature: 空数据")
        for r in temp:
            if r["t"] is None: continue
            try:
                r["temperature_C"] = number(r["temperature_C"], "temperature_C")
                if not r["sensor_location"]:
                    raise ValueError("缺少探头位置")
                if r["phase"] not in cfg["required_phases"]:
                    raise ValueError("phase 不在约定阶段")
                if limits["temperature_limit_C"] is not None and r["temperature_C"] > limits["temperature_limit_C"]:
                    failures.append(f"temperature:{r['line']}: 超温")
                    r["failed"] = True
            except ValueError as exc:
                issues.append(f"temperature:{r['line']}: {exc}")
    events = []
    if args.events:
        path = Path(args.events); files["events"] = digest(path)
        events, err = read_csv(path, ["timestamp", "phase", "event", "detail"])
        issues += err
        for a,b in zip(events,events[1:]):
            if a["t"] is not None and b["t"] is not None and b["t"] < a["t"]:
                issues.append(f"events:{b['line']}: 时间倒序")
        for r in events:
            if r["t"] is None: continue
            if r["phase"] not in cfg["required_phases"]:
                issues.append(f"events:{r['line']}: phase 不在约定阶段")
            if r["event"] in ("power_loss", "overheat", "shutdown_unexpected", "function_failure"):
                failures.append(f"events:{r['line']}: {r['event']}")
    points = {r.get("measurement_point") for r in dc}
    stats = {}
    for point in sorted(x for x in points if x):
        stats[point] = {}
        for phase in cfg["required_phases"]:
            group = [r for r in dc if r.get("measurement_point") == point and r.get("phase") == phase and isinstance(r.get("power_W"), float)]
            if not group:
                continue
            watts = sorted(r["power_W"] for r in group)
            wh = 0.0
            for a,b in zip(group,group[1:]):
                dt = b["t"]-a["t"]
                intervening = [r for r in dc if a["line"]<r["line"]<b["line"] and
                               (r.get("measurement_point")==point or not isinstance(r.get("power_W"),float))]
                if 0 < dt <= limits["max_sample_gap_s"] and not intervening:
                    wh += (a["power_W"]+b["power_W"])/2*dt/3600
            stats[point][phase] = {"samples":len(group),"mean_W":round(sum(watts)/len(watts),4),
                                   "p95_W":round(watts[math.ceil(.95*len(watts))-1],4),"peak_W":round(watts[-1],4),
                                   "integrated_Wh_contiguous_only":round(wh,5)}
    phase_status = {}
    for phase in cfg["required_phases"]:
        phase_dc = [r for r in dc if r.get("phase") == phase]
        subset = [r for r in dc if r.get("phase") == phase and r.get("measurement_point") == "carrier_DC_input" and isinstance(r.get("power_W"), float)]
        phase_temp_all = [r for r in temp if r.get("phase") == phase and r.get("t") is not None]
        phase_temp = [r for r in phase_temp_all if r.get("sensor_location") == limits["thermal_sensor_location"]]
        phase_event_failure = any(r.get("phase") == phase and r.get("event") in ("power_loss", "overheat", "shutdown_unexpected", "function_failure") for r in events)
        if any(r.get("failed") for r in phase_dc+phase_temp_all) or phase_event_failure:
            phase_status[phase] = "FAIL"
        elif len(subset) < 2 or issues or timeline(subset,phase,limits["max_sample_gap_s"]) or any(
            r.get("measurement_point")=="carrier_DC_input" and r.get("phase")!=phase and
            subset[0]["line"]<r["line"]<subset[-1]["line"] for r in dc):
            phase_status[phase] = "UNKNOWN"
        elif phase == "endurance" and subset[-1]["t"] - subset[0]["t"] < limits["required_endurance_s"]:
            phase_status[phase] = "UNKNOWN"
        elif phase == "thermal" and (len(phase_temp)<2 or limits["temperature_limit_C"] is None or
                                   phase_temp[0]["t"]>subset[0]["t"] or phase_temp[-1]["t"]<subset[-1]["t"] or
                                   timeline(phase_temp,"thermal_temp",limits["max_sample_gap_s"])):
            phase_status[phase] = "UNKNOWN"
        else:
            phase_status[phase] = "PROVISIONAL_PASS"
    # 没有完整现场负载、温限和功能回执时，绝不把软件推断升格为整机通过。
    overall = "FAIL" if failures else "UNKNOWN"
    required_events = ("boot_success", "load_started", "endurance_complete", "remaining_energy_measured")
    event_presence = {e:any(r.get("event")==e and r.get("t") is not None for r in events) for e in required_events}
    result = {"schema": "compute-box-power-summary/1", "input_versions": files,
              "evidence_class": "synthetic_logic" if args.synthetic else ("historical_software_log" if not dc else "external_instrument_unverified"),
              "analysis_valid": not issues and bool(tegra or dc), "logic_status":"ANALYZED" if not issues and (tegra or dc) else "INCOMPLETE",
              "scope": {"tegrastats_VDD_IN": "Orin模组输入功率，不是DC整机功率", "dc_measurement_points": sorted(x for x in points if x),
                        "battery_15V_usable_Wh": None, "estimated_runtime_h": None},
              "observations": {"tegrastats_samples": len(tegra), "VDD_IN_mean_W": round(sum(r["vdd_in_W"] for r in tegra)/len(tegra), 6) if tegra else None,
                               "tj_max_C": max((r["tj_C"] for r in tegra), default=None), "dc_samples": sum(isinstance(r.get("power_W"),float) for r in dc), "temperature_samples": sum(isinstance(r.get("temperature_C"),float) for r in temp),
                               "dc_max_W": max((r.get("power_W") for r in dc if isinstance(r.get("power_W"), float)), default=None),
                               "dc_last_V": dc[-1].get("voltage_V") if dc and isinstance(dc[-1].get("voltage_V"),float) else None,
                               "current_recovery_seen": any(r["event"] == "recovery" for r in events)},
              "dc_stats_by_measurement_point_and_phase":stats,
              "acceptance_prerequisites": {"events_observed":event_presence,"actual_load_description_verified":False,
                                           "remaining_15V_usable_energy_Wh":None,"physical_acceptance_ready":False},
              "phase_status": phase_status, "overall": overall, "failure_latched": bool(failures),
              "failures": failures, "data_issues": issues,
              "unknown": ["15V实际可用Wh", "真实2h续航", "整机负载功能回执", "正式温度验收阈值"],
              "pending_physical": ["取电头空载/断电重连电压极性", "外部DC仪表实测启动和持续负载", "盒内及贴身温度", "真实2h佩戴运行", "线束与壳体实配"]}
    return result


def record(args):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("被动记录入口仅能在Linux本机显式运行")
    if args.seconds <= 0 or args.seconds > 10800 or args.interval_ms < 100:
        raise ValueError("记录时间须在1-10800秒，间隔至少100ms")
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = None; interrupted=False; start=datetime.now(timezone.utc).isoformat()
    stderr_path=out.with_suffix(out.suffix+".stderr.txt")
    if stderr_path.exists():
        raise FileExistsError(stderr_path)
    try:
        with out.open("x", encoding="utf-8") as f, stderr_path.open("x",encoding="utf-8") as errf:
            proc = subprocess.Popen(["tegrastats", "--interval", str(args.interval_ms)], stdout=f, stderr=errf, start_new_session=True)
            deadline = time.monotonic() + args.seconds
            while time.monotonic() < deadline and proc.poll() is None:
                time.sleep(max(0, min(0.25, deadline - time.monotonic())))
    except KeyboardInterrupt:
        interrupted=True
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        out.with_suffix(out.suffix+".metadata.json").write_text(json.dumps({"schema":"tegrastats-record/1","source":"local_tegrastats",
            "start_utc":start,"end_utc":datetime.now(timezone.utc).isoformat(),"interrupted":interrupted,
            "child_exit_code":proc.returncode if proc else None,"file":digest(out),
            "stderr_file":digest(stderr_path)},ensure_ascii=False,indent=2),encoding="utf-8")
    if proc and proc.returncode not in (0, -signal.SIGTERM):
        raise RuntimeError(f"tegrastats退出码 {proc.returncode}")


def main():
    parser = argparse.ArgumentParser(description="计算盒供电证据离线判定和被动记录")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    for name in ("tegrastats", "dc", "temperature", "events"):
        a.add_argument("--"+name)
    a.add_argument("--config", default=str(HERE/"config.json")); a.add_argument("--out", required=True); a.add_argument("--synthetic", action="store_true")
    b = sub.add_parser("record-tegrastats"); b.add_argument("--seconds", type=int, required=True); b.add_argument("--interval-ms", type=int, default=1000); b.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.cmd == "record-tegrastats":
        record(args); return
    inputs=[Path(p).resolve() for p in (args.tegrastats,args.dc,args.temperature,args.events,args.config) if p]
    if Path(args.out).resolve() in inputs:
        parser.error("--out 不得覆盖任何输入或配置文件")
    result = evaluate(args)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result['overall']} | VDD_IN样本 {result['observations']['tegrastats_samples']} | DC样本 {result['observations']['dc_samples']} | 失效 {len(result['failures'])} | 数据问题 {len(result['data_issues'])}")
    print("软件VDD_IN不代表DC整机功率；现场验收仍待完成。")


if __name__ == "__main__":
    main()

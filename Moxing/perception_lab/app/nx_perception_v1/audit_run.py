"""只读复算用户启动后的 NX 感知结果；输出写到独立新目录。"""

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path

MAX_AGE_MS = 300.0
TARGET_UPDATE_HZ = 10
TARGET_P95_MS = 200.0
TARGET_SECONDS = 600


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile95(values):
    ordered = sorted(values)
    if not ordered:
        return None
    index = 0.95 * (len(ordered) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def audit(run, execution=None):
    """缺证据返回未完成；数值均从逐帧记录复算，不把 summary 当逐帧真值。"""
    checks = {}

    def mark(name, status, detail):
        checks[name] = {"status": status, "detail": detail}

    required = ("startup.json", "ready.json", "frames.jsonl", "summary.json")
    missing = [name for name in required if not (run / name).is_file()]
    if missing:
        mark("files", "incomplete", "缺少 " + ", ".join(missing))
        return {"kind": "read_only_run_audit_v1", "run": str(run),
                "verdict": "incomplete", "checks": checks, "metrics": {}}
    try:
        startup = read_json(run / "startup.json")
        ready = read_json(run / "ready.json")
        summary = read_json(run / "summary.json")
        rows = [json.loads(line) for line in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        first_nonempty = read_json(run / "first_nonempty.json") if (run / "first_nonempty.json").is_file() else None
    except (OSError, ValueError, TypeError) as exc:
        mark("files", "fail", f"结果文件无法解析：{type(exc).__name__}: {exc}")
        return {"kind": "read_only_run_audit_v1", "run": str(run),
                "verdict": "fail", "checks": checks, "metrics": {}}
    if (not all(isinstance(item, dict) for item in (startup, ready, summary))
            or not all(isinstance(row, dict) for row in rows)
            or (first_nonempty is not None and not isinstance(first_nonempty, dict))):
        mark("files", "fail", "JSON 顶层结构不符合运行记录格式")
        return {"kind": "read_only_run_audit_v1", "run": str(run),
                "verdict": "fail", "checks": checks, "metrics": {}}
    mark("files", "pass", f"读取 {len(rows)} 条逐帧记录")
    fixture_type = "synthetic" if startup.get("synthetic") or summary.get("synthetic") else "unverified_run"
    if fixture_type == "synthetic":
        mark("provenance", "insufficient", "明确标记 synthetic；仅检查审计逻辑，不能计 NX 证据")
    started_ns = startup.get("started_ns")
    ready_ns = ready.get("ready_ns")
    if (startup.get("state") != "starting" or ready.get("state") != "ready"
            or type(started_ns) is not int or type(ready_ns) is not int or ready_ns < started_ns):
        mark("lifecycle", "fail", "starting/ready 状态或单调时间无效")
        return {"kind": "read_only_run_audit_v1", "run": str(run),
                "verdict": "fail", "checks": checks, "metrics": {}}
    mark("lifecycle", "pass", f"starting→ready {(ready_ns - started_ns) / 1e6:.2f} ms")

    errors = []
    frame_ids = set()
    previous_id = -1
    previous_received = -1
    previous_dropped = 0
    accepted_rows = []
    valid_rows = []
    after_ready = []
    process_ms = []
    ages = []
    resource_samples = []
    for index, row in enumerate(rows):
        frame_id = row.get("frame_id")
        received = row.get("received_ns")
        published = row.get("published_ns")
        dropped = row.get("dropped_schedule_total")
        available = row.get("read_available")
        age = row.get("read_age_ms")
        count = row.get("candidate_count")
        if (type(frame_id) is not int or frame_id <= previous_id or frame_id in frame_ids
                or type(received) is not int or type(published) is not int or published < received
                or received < previous_received or type(available) is not bool
                or type(count) is not int or count < 0 or (not available and count != 0)
                or type(dropped) is not int or dropped < previous_dropped):
            errors.append(f"行 {index + 1} 的帧号/时间/候选/丢帧字段无效")
            continue
        previous_id, previous_received, previous_dropped = frame_id, received, dropped
        accepted_rows.append(row)
        frame_ids.add(frame_id)
        if available:
            valid_rows.append(row)
            if not number(age) or age < 0 or age > MAX_AGE_MS:
                errors.append(f"帧 {frame_id} 可读但帧龄不在 0–300 ms")
            else:
                ages.append(age)
        if received >= ready_ns:
            after_ready.append(row)
            process_ms.append((published - received) / 1e6)
        if isinstance(row.get("memory_sample"), dict):
            resource_samples.append(row["memory_sample"])
        if not number(row.get("gpu_allocated_mib")) or not number(row.get("gpu_reserved_mib")):
            errors.append(f"帧 {frame_id} 缺 GPU 显存记录")
    if not rows:
        errors.append("逐帧记录为空")
    mark("frame_integrity", "fail" if errors else "pass",
         errors[:8] if errors else "帧号唯一递增，时间和丢帧计数可复算，已核可读帧龄")

    first_valid = valid_rows[0] if valid_rows else None
    first_nonempty_row = next((r for r in valid_rows if r.get("candidate_count", 0) > 0), None)
    if first_valid is None:
        mark("first_valid", "fail", "没有有效可读帧")
    elif (ready.get("first_valid_frame_id") != first_valid["frame_id"]
          or ready_ns < first_valid["published_ns"]):
        mark("first_valid", "fail", "ready 首帧号与逐帧首个有效帧不一致")
    else:
        mark("first_valid", "pass", f"帧 {first_valid['frame_id']}")
    if first_nonempty_row is None:
        mark("first_nonempty", "insufficient", "没有有效非空候选，不能证明目标被检出")
    elif first_nonempty is None or first_nonempty.get("frame_id") != first_nonempty_row["frame_id"]:
        mark("first_nonempty", "insufficient", "逐帧有非空候选，但首次非空记录缺失或不一致")
    else:
        mark("first_nonempty", "pass", f"帧 {first_nonempty_row['frame_id']}")

    window_s = summary.get("requested_duration_s")
    measured_s = summary.get("measured_after_ready_s")
    source_type = summary.get("source_type")
    if source_type == "looped_fixed_file":
        mark("source_scope", "pass", "循环固定文件；不代表真实相机现场或空间判断")
    elif source_type == "live_capture":
        mark("source_scope", "insufficient", "声明现场输入，仍需独立采集/同步证据")
    else:
        mark("source_scope", "insufficient", "来源类型缺失或未知")
    span_s = ((accepted_rows[-1]["published_ns"] - ready_ns) / 1e9) if accepted_rows else 0
    teardown_gap_s = measured_s - span_s if number(measured_s) else None
    if not number(window_s) or not number(measured_s) or window_s <= 0 or measured_s < 0:
        mark("duration", "insufficient", "请求时长或完成后时长缺失")
        seconds = 0
    elif window_s < TARGET_SECONDS:
        mark("duration", "short_only", f"仅短测 {window_s:g} 秒；最后发布距 ready {span_s:.2f} 秒；600 秒长测未完成")
        seconds = int(min(window_s, measured_s))
    else:
        if (summary.get("state") == "completed" and measured_s >= TARGET_SECONDS
                and span_s >= TARGET_SECONDS - 1 and 0 <= teardown_gap_s <= 1.0):
            mark("duration", "pass", f"摘要 {measured_s:.2f} 秒；最后发布距 ready {span_s:.2f} 秒；收尾差 {teardown_gap_s:.2f} 秒")
        elif summary.get("state") == "completed" and measured_s >= TARGET_SECONDS and span_s >= TARGET_SECONDS - 1:
            mark("duration", "insufficient", f"收尾差 {teardown_gap_s:.2f} 秒过大；不能仅据摘要声称持续 600 秒")
        else:
            mark("duration", "fail", f"600 秒未证实：state={summary.get('state')}，摘要={measured_s}，最后发布跨度={span_s:.2f}")
        seconds = TARGET_SECONDS

    valid_after = [r for r in after_ready if r.get("read_available")]
    counts = [0] * seconds
    for row in valid_after:
        second = int((row["published_ns"] - ready_ns) / 1e9)
        if 0 <= second < seconds:
            counts[second] += 1
    p95 = percentile95(process_ms)
    if not seconds or not counts:
        mark("update_rate", "insufficient", "没有可比较的完整秒")
    else:
        low = sum(count < TARGET_UPDATE_HZ for count in counts)
        mark("update_rate", "pass" if low == 0 else "fail",
             f"{seconds} 个完整秒，低于 10 次的秒数 {low}；最低 {min(counts)} 次/秒")
    mark("processing_p95", "pass" if p95 is not None and p95 <= TARGET_P95_MS else "fail",
         f"接收→发布 P95 {p95:.2f} ms" if p95 is not None else "无可复算处理时间")
    if summary.get("terminal_cleared") is True and summary.get("state") == "completed":
        mark("terminal", "pass", "runner 汇总记录完成并撤销；独立消费端终态需另证")
    elif summary.get("state") in ("error", "stopped"):
        mark("terminal", "incomplete", f"运行终态 {summary.get('state')}，撤销标志={summary.get('terminal_cleared')}")
    else:
        mark("terminal", "fail", "完成状态或终态撤销标志不符")
    if resource_samples and len(resource_samples) >= max(1, seconds // 2):
        mark("resources", "pass", f"{len(resource_samples)} 次 /proc 内存采样；GPU 显存逐帧记录")
    else:
        mark("resources", "insufficient", f"/proc 内存采样不足：{len(resource_samples)} 次，比较窗口 {seconds} 秒")
    gpu = ready.get("gpu")
    if not isinstance(gpu, str) or not gpu.strip():
        mark("gpu_identity", "insufficient", "ready 缺 GPU 名称")
    elif execution is None:
        mark("gpu_identity", "insufficient", f"ready 声明 {gpu}；缺同次执行主机/架构记录，不能确认为 NX")
    else:
        try:
            record = read_json(execution)
            if not isinstance(record, dict):
                raise ValueError("执行记录顶层不是对象")
            required_hashes = (record.get("ready_sha256"), record.get("summary_sha256"))
            captured = record.get("captured_at_utc")
            if (not all(isinstance(value, str) and len(value) == 64 for value in required_hashes)
                    or not isinstance(captured, str)):
                mark("gpu_identity", "insufficient", "旧来源记录缺 ready/summary 摘要或读取时 UTC")
            else:
                captured_time = datetime.fromisoformat(captured.replace("Z", "+00:00"))
                if captured_time.utcoffset() != timedelta(0):
                    mark("gpu_identity", "insufficient", "来源记录读取时间不是 UTC")
                else:
                    matching = (isinstance(summary.get("run_id"), str) and bool(summary["run_id"])
                                and record.get("run_id") == summary.get("run_id")
                                and record.get("gpu") == gpu
                                and record.get("hostname") == "ai-eyes"
                                and record.get("arch") == "aarch64"
                                and record["ready_sha256"].lower() == sha256(run / "ready.json")
                                and record["summary_sha256"].lower() == sha256(run / "summary.json"))
                    mark("gpu_identity", "pass" if matching else "fail",
                         "已知 SSH 主机和本地文件摘要匹配；GPU 名来自 ready，非独立认证" if matching
                         else "来源记录与 run ID/GPU/主机/文件摘要不符")
        except (OSError, ValueError, TypeError) as exc:
            mark("gpu_identity", "insufficient", f"执行记录不可读：{exc}")

    if (not number(summary.get("processed_frames"))
            or not number(summary.get("receive_to_publish_p95_ms"))
            or not number(summary.get("valid_unique_frames_after_ready"))
            or not number(summary.get("dropped_schedule_frames"))):
        mark("summary_consistency", "insufficient", "汇总帧数/P95/有效帧/丢帧字段缺失")
    elif summary["processed_frames"] != len(rows):
        mark("summary_consistency", "fail", "汇总帧数与逐帧行数不同")
    elif summary["valid_unique_frames_after_ready"] != len(valid_after):
        mark("summary_consistency", "fail", "汇总有效帧数与逐帧复算不同")
    elif summary["dropped_schedule_frames"] != previous_dropped + summary.get("dropped_after_last_processed", 0):
        mark("summary_consistency", "fail", "汇总丢帧数与逐帧复算不同")
    elif p95 is not None and abs(summary["receive_to_publish_p95_ms"] - p95) > 1:
        mark("summary_consistency", "fail", "汇总 P95 与重算值相差超过 1 ms")
    else:
        mark("summary_consistency", "pass", "帧数和 P95 与汇总没有明显矛盾")
    metrics = {"rows": len(rows), "run_id": summary.get("run_id"),
               "source_type": source_type, "ready_gpu": gpu,
               "ready_torch": ready.get("torch"),
               "first_valid_frame_id": first_valid["frame_id"] if first_valid else None,
               "first_nonempty_frame_id": first_nonempty_row["frame_id"] if first_nonempty_row else None,
               "last_publish_after_ready_s": span_s,
               "summary_minus_last_publish_s": teardown_gap_s,
               "valid_unique_after_ready": len(valid_after), "valid_per_second": counts,
               "seconds_below_10": sum(count < TARGET_UPDATE_HZ for count in counts),
               "receive_to_publish_p95_ms": p95, "max_read_age_ms": max(ages) if ages else None,
               "dropped_schedule_frames": previous_dropped,
               "max_schedule_late_ms": max((r.get("schedule_late_ms", 0) for r in accepted_rows
                                            if number(r.get("schedule_late_ms"))), default=None),
               "gpu_max_allocated_mib": max((r.get("gpu_allocated_mib", 0) for r in accepted_rows
                                             if number(r.get("gpu_allocated_mib"))), default=None),
               "process_vm_hwm_mib": max((m.get("VmHWM_mib", 0) for m in resource_samples), default=None),
               "min_mem_available_mib": min((m.get("MemAvailable_mib", 0) for m in resource_samples), default=None)}
    statuses = {item["status"] for item in checks.values()}
    if "fail" in statuses:
        verdict = "fail"
    elif "incomplete" in statuses or "short_only" in statuses:
        verdict = "incomplete"
    elif "insufficient" in statuses:
        verdict = "evidence_insufficient"
    else:
        verdict = "file_10min_metrics_pass" if source_type == "looped_fixed_file" else "limited_metrics_pass"
    return {"kind": "read_only_run_audit_v1", "fixture_type": fixture_type,
            "run": str(run), "verdict": verdict,
            "checks": checks, "metrics": metrics,
            "boundary": "文件循环仅证明盒端离线文件条件；现场相机、深度/空间和大屏另验"}


def save_report(out, result):
    source = Path(result["run"]).resolve()
    target = out.resolve()
    if target == source or source in target.parents:
        raise ValueError("审计输出不得放在原运行目录内")
    if out.exists():
        raise FileExistsError(f"拒绝覆盖现有审计结果：{out}")
    out.mkdir(parents=True)
    (out / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 感知运行只读审计", "", f"- 结论：{result['verdict']}",
             f"- 输入：`{result['run']}`", "- 范围：" + result.get("boundary", "结果未完整")]
    for name, item in result["checks"].items():
        lines.append(f"- {name}: {item['status']}；{item['detail']}")
    lines.extend(["", "逐项数值见 `audit.json`。原运行目录没有被修改。", ""])
    (out / "说明.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="只读用户运行结果目录")
    parser.add_argument("--out", required=True, type=Path, help="全新审计结果目录")
    parser.add_argument("--execution", type=Path, help="可选同次执行主机/GPU记录 JSON")
    args = parser.parse_args()
    save_report(args.out, audit(args.run, args.execution))
    print((args.out / "说明.md").resolve())

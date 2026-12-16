"""临时 synthetic 数据核审计分支；不生成 NX 实测记录。"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_run import audit, sha256


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def build_case(path, *, stale=False, slow=False, empty=False, omit_summary=False):
    path.mkdir()
    started = 1_000_000_000
    first_received = started + 10_000_000
    first_published = first_received + 10_000_000
    ready = first_published + 1_000_000
    rows = []
    for frame_id in range(31):
        received = (first_received if frame_id == 0
                    else ready + 50_000_000 + (frame_id - 1) * 66_666_667)
        delay = 250_000_000 if slow and frame_id in (2, 3, 4) else 10_000_000
        available = not (slow and frame_id in (2, 3, 4))
        rows.append({"frame_id": frame_id, "source_cycle": 0,
                     "source_pts_s": frame_id / 15, "received_ns": received,
                     "published_ns": received + delay,
                     "receive_to_publish_ms": delay / 1e6,
                     "schedule_late_ms": 0, "dropped_schedule_total": 0,
                     "read_available": available, "read_state": "valid" if available else "stale",
                     "read_reason": "current_frame" if available else "age_exceeded",
                     "read_age_ms": 301 if stale and frame_id == 5 else 10,
                     "candidate_count": 0 if empty or not available else 1,
                     "gpu_allocated_mib": 0, "gpu_reserved_mib": 0,
                     "memory_sample": {"VmRSS_mib": 100, "VmHWM_mib": 110,
                                       "MemAvailable_mib": 1000} if frame_id in (0, 15, 30) else None})
    write_json(path / "startup.json", {"state": "starting", "started_ns": started, "synthetic": True})
    write_json(path / "ready.json", {"state": "ready", "ready_ns": ready,
                                     "first_valid_frame_id": 0, "gpu": "SYNTHETIC GPU"})
    if not empty:
        write_json(path / "first_nonempty.json", {"frame_id": 0, "first_nonempty_ns": ready})
    (path / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if not omit_summary:
        write_json(path / "summary.json", {"synthetic": True, "state": "completed",
                                           "run_id": "synthetic_only", "source_type": "looped_fixed_file",
                                           "requested_duration_s": 2, "measured_after_ready_s": 2.02,
                                           "processed_frames": 31,
                                           "valid_unique_frames_after_ready": 27 if slow else 30,
                                           "receive_to_publish_p95_ms": 250 if slow else 10,
                                           "dropped_schedule_frames": 0,
                                           "terminal_cleared": True})


def run(out):
    if out.exists():
        raise FileExistsError(f"拒绝覆盖 synthetic 检查结果：{out}")
    with TemporaryDirectory(prefix="ai_eyes_audit_synthetic_") as scratch:
        root = Path(scratch)
        cases = {}
        for name, options in (
            ("short_good", {}), ("stale_fail", {"stale": True}),
            ("slow_invalid_fail", {"slow": True}),
            ("empty_only", {"empty": True}),
            ("missing_summary", {"omit_summary": True}),
        ):
            case = root / name
            build_case(case, **options)
            result = audit(case)
            cases[name] = {"verdict": result["verdict"],
                           "checks": {key: value["status"] for key, value in result["checks"].items()},
                           "p95_ms": result["metrics"].get("receive_to_publish_p95_ms")}
        assert cases["short_good"]["checks"]["update_rate"] == "pass"
        assert cases["short_good"]["checks"]["processing_p95"] == "pass"
        assert cases["short_good"]["checks"]["duration"] == "short_only"
        assert cases["stale_fail"]["checks"]["frame_integrity"] == "fail"
        assert cases["slow_invalid_fail"]["checks"]["processing_p95"] == "fail"
        assert cases["empty_only"]["checks"]["first_nonempty"] == "insufficient"
        assert cases["missing_summary"]["verdict"] == "incomplete"
        good = root / "short_good"
        source_record = {"run_id": "synthetic_only", "gpu": "SYNTHETIC GPU",
                         "hostname": "ai-eyes", "arch": "aarch64",
                         "captured_at_utc": "2026-11-09T00:00:00+00:00"}
        record_path = root / "synthetic_source_record.json"
        write_json(record_path, source_record)
        cases["legacy_source"] = {"gpu_identity": audit(good, record_path)["checks"]["gpu_identity"]["status"]}
        source_record.update(ready_sha256=sha256(good / "ready.json"),
                             summary_sha256=sha256(good / "summary.json"))
        write_json(record_path, source_record)
        cases["matching_source"] = {"gpu_identity": audit(good, record_path)["checks"]["gpu_identity"]["status"]}
        source_record["ready_sha256"] = "0" * 64
        write_json(record_path, source_record)
        cases["mismatched_source"] = {"gpu_identity": audit(good, record_path)["checks"]["gpu_identity"]["status"]}
        assert cases["legacy_source"]["gpu_identity"] == "insufficient"
        assert cases["matching_source"]["gpu_identity"] == "pass"
        assert cases["mismatched_source"]["gpu_identity"] == "fail"
    out.mkdir(parents=True)
    write_json(out / "synthetic_checks.json", {"kind": "synthetic_logic_only", "cases": cases})
    (out / "说明.md").write_text(
        "# 审计逻辑 synthetic 检查\n\n"
        "所有输入只在系统临时目录生成并已清除；本目录只保留分支判定。"
        "这些数据不是 NX、模型、相机或真实输入证据。\n\n"
        "短测样本核通过频率与 P95 分支；超龄及慢过期帧核失败分支；"
        "缺 summary 核未完成分支；全空候选核识别证据不足。"
        "旧来源记录缺摘要为不足，匹配摘要通过来源核对，错摘要失败。\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.out)
    print((args.out / "synthetic_checks.json").resolve())

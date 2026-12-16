"""读取同进程真实文件回放结果的最小示例；不运行深度或空间决策。"""
import argparse
import hashlib
import json
from pathlib import Path
import threading
import time

from perception_feed_v1 import LatestPerception


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=2)
    args = parser.parse_args()
    if not .5 <= args.duration_seconds <= 8:
        raise ValueError("示例只回放0.5～8秒")
    if args.out.exists():
        raise FileExistsError(args.out)
    import video
    root = Path(__file__).resolve().parents[1]
    source = root / "data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_170324.mp4"
    feed = LatestPerception()
    outcome = {}
    observations = []
    finished = threading.Event()
    def consume():
        last_frame = None
        try:
            while not finished.is_set():
                current = feed.read()
                if current.available and current.record["frame_id"] != last_frame:
                    record, mask = current.record, current.mask
                    last_frame = record["frame_id"]
                    assert not mask.flags.writeable and record["quality_accepted"] is False
                    observations.append({"frame_id": last_frame, "source_timestamp_s": record["source_timestamp_s"],
                        "read_age_ms": current.age_ms, "shape_hw": list(mask.shape),
                        "diagnostics_collected": record["mask"]["diagnostics_collected"],
                        "read_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                        "capture_timestamp_ns": record["capture_timestamp_ns"], "quality_accepted": False})
                finished.wait(.005)
        except Exception as exc:
            outcome["reader_error"] = repr(exc)
    reader = threading.Thread(target=consume, name="latest-perception-reader", daemon=True)
    reader.start()
    # 生产者留在主线程，Ctrl+C继续由既有video生命周期处理。
    try:
        outcome["exit_code"] = video.main([
            str(source), "--profile", "e10-dev", "--model", "yolo", "--precision", "fp32",
            "--backend", "torch", "--mode", "realtime", "--start-seconds", "35",
            "--duration-seconds", str(args.duration_seconds), "--diagnostics", "sampled",
            "--postprocess", "cuda", "--warmup-frames", "1", "--out", str(args.out)], result_feed=feed)
    except BaseException as exc:
        feed.lifecycle("error", repr(exc))
        outcome.update(exit_code=1, error=repr(exc))
    finally:
        finished.set()
        reader.join(timeout=2)
    if reader.is_alive() or "reader_error" in outcome:
        outcome["exit_code"] = 1
    final = feed.read()
    assert not final.available and final.mask is None
    if not args.out.exists():
        raise RuntimeError(outcome.get("error", "生产者未创建运行目录"))
    summary = {"source": "real_existing_local_video", "observed_new_frames": len(observations),
        "memory_only_frames_observed": sum(not r["diagnostics_collected"] for r in observations),
        "final_state": final.state, "final_mask_unavailable": True, **outcome,
        "reader_scope": "same_process_host_monotonic_clock; read_age is not exposure age",
        "quality_accepted": False, "depth_available": False, "passability_available": False,
        "new_training_steps": 0, "not_a_performance_benchmark": True}
    (args.out / "reader_observations.json").write_text(json.dumps(observations, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "reader_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return outcome["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())

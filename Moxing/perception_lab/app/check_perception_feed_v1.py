"""最新结果接口的定向检查；合成数据明确区分于真实模型质量。"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from perception_feed_v1 import LatestPerception
from perception_result_v1 import result_record

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/perception_feed_v1"


def unit_checks():
    now = [1_000_000_000]
    checks = []
    def new_feed(run="run1"):
        feed = LatestPerception(clock_ns=lambda: now[0])
        feed.begin_run(run)
        return feed
    def packet(frame=0, run="run1", stale=False):
        mask = np.array([[0, 5, 5], [0, 0, 6]], np.uint8)
        model = SimpleNamespace(info={"model_id": "synthetic_test_only", "weight_sha256": "0" * 64,
                                      "names": {0: "地面候选", 5: "实体", 6: "人"}})
        record = result_record(model, {"source_id": "synthetic", "sha256": "0" * 64}, run, frame,
            now[0] - 10_000_000, now[0] - 5_000_000,
            {"source_pts_valid": False, "reason": "synthetic_test"}, {"pipeline_ms": 5},
            {"original_hw": [2, 3]}, mask, expired=stale, diagnostics_collected=False)
        return record, mask
    feed = new_feed()
    assert not feed.read().available
    checks.append("no_output_before_first_frame")
    record, mask = packet()
    feed.publish(record, mask)
    mask[0, 1] = 0
    record["classes"][5] = "wrong_mutation"
    snapshot = feed.read()
    assert snapshot.available and snapshot.mask[0, 1] == 5 and snapshot.record["classes"][5] == "实体"
    assert snapshot.record["mask"]["path"] is None
    checks.append("unsaved_mask_available_and_producer_mutation_isolated")
    try:
        snapshot.mask.setflags(write=True)
    except ValueError:
        checks.append("reader_mask_cannot_be_made_writeable")
    else:
        raise AssertionError("不可变mask保护失效")
    snapshot.record["classes"][5] = "reader_mutation"
    assert feed.read().record["classes"][5] == "实体"
    checks.append("reader_metadata_mutation_isolated")
    now[0] += 301_000_000
    stale = feed.read()
    assert not stale.available and stale.state == "stale" and stale.mask is None
    checks.append("age_rechecked_when_producer_stops_publishing")
    feed.publish(*packet(frame=1))
    assert feed.read().available
    checks.append("new_fresh_frame_recovers_after_expiry")
    feed.publish(*packet(frame=2, stale=True))
    assert feed.read().state == "stale" and feed.read().mask is None
    checks.append("producer_stale_flag_not_overridden")
    for terminal in ["completed", "stopped", "error"]:
        feed = new_feed()
        feed.publish(*packet())
        feed.lifecycle(terminal, run_id="run1")
        assert feed.read().state == terminal and feed.read().mask is None
        try:
            feed.publish(*packet(frame=1))
        except ValueError:
            pass
        else:
            raise AssertionError("终止后重新发布")
    checks.append("all_terminal_states_revoke_mask_and_reject_republication")
    feed = new_feed()
    feed.publish(*packet())
    feed.begin_run("run2")
    assert not feed.read().available
    feed.lifecycle("completed", run_id="run1")
    try:
        feed.publish(*packet(frame=9, run="run1"))
    except ValueError:
        pass
    assert feed.read().run_id == "run2" and feed.read().state == "starting"
    checks.append("old_run_frame_and_terminal_cannot_affect_new_run")
    for case in ["duplicate", "clock", "future", "bad_id", "shape", "state"]:
        feed = new_feed()
        feed.publish(*packet())
        row, pixels = packet(frame=1)
        if case == "duplicate": row["frame_id"] = 0
        if case == "clock": row["clock_id"] = "another_run"
        if case == "future": row["completed_monotonic_ns"] = now[0] + 1
        if case == "bad_id": pixels[0, 0] = 13
        if case == "shape": pixels = pixels[:, :2]
        if case == "state": row["display_eligible"] = False
        try:
            feed.publish(row, pixels)
        except ValueError:
            assert feed.read().state == "error" and feed.read().mask is None
        else:
            raise AssertionError("未拒绝坏发布：" + case)
        checks.append("reject_and_clear_" + case)
    feed = new_feed()
    for i in range(100):
        feed.publish(*packet(frame=i))
    assert feed.read().record["frame_id"] == 99
    checks.append("latest_frame_replaces_previous_without_queue")
    return {"passed": True, "checks": checks, "scope": "synthetic_interface_only", "real_model_forwards": 0}


def integration(case, output):
    # 复用旧生命周期故障夹具，仅检查新增feed接点，不运行完整旧用例集。
    import video
    from check_perception_lifecycle_v1 import worker
    class ObservedFeed(LatestPerception):
        def __init__(self):
            super().__init__()
            self.publications = 0
        def publish(self, record, mask):
            super().publish(record, mask)
            self.publications += 1
    feed = ObservedFeed()
    original_main = video.main
    video.main = lambda *a, **k: original_main(*a, result_feed=feed, **k)
    code = worker(case, output)
    snap = feed.read()
    expected = {"normal_EOF": "completed", "producer_failure": "error", "user_Q": "stopped"}[case]
    assert snap.state == expected and not snap.available and snap.mask is None
    result = {"case": case, "exit_code": code, "final_state": snap.state,
              "terminal_mask_unavailable": True, "published_frames": feed.publications,
              "real_model_forwards": 0, "scope": "synthetic_video_integration_only"}
    (output / "feed_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["normal_EOF", "producer_failure", "user_Q"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.case:
        integration(args.case, args.out)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    unit = unit_checks()
    (args.out / "interface_checks.json").write_text(json.dumps(unit, indent=2), encoding="utf-8")
    results = []
    for case in ["normal_EOF", "producer_failure", "user_Q"]:
        with (args.out / (case + ".log")).open("w", encoding="utf-8") as stream:
            run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case", case,
                                  "--out", str(args.out / case)], cwd=ROOT, stdout=stream,
                                 stderr=subprocess.STDOUT, timeout=25)
        if run.returncode:
            raise RuntimeError("新增feed集成检查失败，见日志：" + case)
        results.append(json.loads((args.out / case / "feed_test.json").read_text(encoding="utf-8")))
    summary = {"interface": unit, "integration": results, "passed": True, "new_training_steps": 0}
    (args.out / "checks.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"passed": True, "interface_cases": len(unit["checks"]), "integration_cases": len(results)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

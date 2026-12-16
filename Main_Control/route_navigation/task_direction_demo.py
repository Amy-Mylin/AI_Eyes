"""真实回放无声明与显式合成声明分开保存，供主控审计provider合同。"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

from task_direction import TaskDirectionProvider
from navigation import load_route


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
OUTPUT = EVIDENCE / "task_direction_dynamic_v1" / "task_direction_result.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    moving_path = EVIDENCE / "replay_result.json"
    dynamic_path = EVIDENCE / "dynamic_candidate_round2_safety_result.json"
    moving = json.loads(moving_path.read_text(encoding="utf-8"))
    dynamic = json.loads(dynamic_path.read_text(encoding="utf-8"))
    groups = [("20261109_165408", moving["local_rows"])] + [
        (item["capture_id"], item["rows"]) for item in dynamic["captures"]]
    real = []
    for name, rows in groups:
        provider = TaskDirectionProvider()
        outputs = [provider.observe(row) for row in rows]
        real.append({"capture_id": name, "count": len(outputs),
                     "task_status_counts": dict(Counter(x["task_status"] for x in outputs)),
                     "camera_forward_observed_count": sum(x["camera_forward_anchor"] is not None for x in outputs),
                     "camera_motion_trend_observed_count": sum(x["camera_motion_trend_anchor"] is not None for x in outputs),
                     "body_direction_observed_count": sum(x["body_forward_anchor"] is not None for x in outputs),
                     "task_confirmed_count": sum(x["task_status"] == "confirmed_by_upstream_event" for x in outputs),
                     "first": outputs[0], "last": outputs[-1]})
    route = load_route(EVIDENCE / "development_route.json")
    route_candidate = TaskDirectionProvider(route=route).observe(moving["local_rows"][76],
                                                                moving["route_queries"][0]["route_location"])
    initial = moving["local_rows"][0]
    event = {"event_type": "task_reference_declared", "vector_source": "explicit_initial_task_reference",
             "source_category": "existing_task_initialization_reference", "is_explicit": True,
             "evidence_mode": "synthetic_state", "event_id": "synthetic-reference-1",
             "source_evidence_id": "synthetic-fixture-not-real-recording", "vector_anchor": [1, 0, 0],
             "valid_until_ms": initial["rgb_timestamp_ms"] + 1600,
             **{key: initial[key] for key in ("source_capture", "run_id", "session_id", "stream_id",
                                                 "frame_id", "rgb_frame_id", "depth_frame_id",
                                                 "rgb_timestamp_ms", "clock", "coordinate_frame", "reference_epoch")}}
    provider = TaskDirectionProvider()
    accepted = provider.declare_initial(initial, [1, 0, 0], event)
    first = provider.observe(initial)
    next_frame = provider.observe(moving["local_rows"][1])
    loss = copy.deepcopy(moving["local_rows"][1])
    loss.update(frame_id="injected_synthetic_lost", rgb_timestamp_ms=moving["local_rows"][1]["rgb_timestamp_ms"] + 100,
                tracking="lost", T_anchor_camera=None, valid_until_ms=None)
    lost = provider.observe(loss)
    restored = provider.observe(moving["local_rows"][2])
    later = copy.deepcopy(moving["local_rows"][2])
    later.update(frame_id="injected_synthetic_new_epoch", rgb_timestamp_ms=moving["local_rows"][2]["rgb_timestamp_ms"] + 100,
                 reference_epoch=initial["reference_epoch"] + 1)
    changed_epoch = provider.observe(later)
    expiry_provider = TaskDirectionProvider()
    expiry_provider.declare_initial(initial, [1, 0, 0], event)
    expiry_provider.observe(initial)
    expired = expiry_provider.observe(moving["local_rows"][4])
    result = {"schema": "task-direction-demo.v1", "scope": "real records have no task declaration; explicit declaration lifecycle is synthetic",
              "input_sha256": {str(moving_path.relative_to(HERE)): sha(moving_path),
                                str(dynamic_path.relative_to(HERE)): sha(dynamic_path),
                                "evidence/development_route.json": sha(EVIDENCE / "development_route.json")},
              "source_sha256": {"task_direction.py": sha(HERE / "task_direction.py"),
                                "task_direction_demo.py": sha(HERE / "task_direction_demo.py")},
              "real_no_declaration": real, "development_route_candidate": route_candidate,
              "synthetic_initial_declaration": {"event": event, "accepted": accepted,
                                                 "events": [{"label": label, "result": value} for label, value in (
                                                     ("original_anchor", first), ("next_real_rgbd_frame", next_frame),
                                                     ("injected_lost", lost), ("same_epoch_real_recovery", restored),
                                                     ("injected_epoch_change", changed_epoch),
                                                     ("original_deadline_expired", expired))]}}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({"real": [(x["capture_id"], x["task_status_counts"]) for x in result["real_no_declaration"]],
                      "route": result["development_route_candidate"]["task_status"],
                      "synthetic": [(x["label"], x["result"]["task_status"])
                                    for x in result["synthetic_initial_declaration"]["events"]]}, ensure_ascii=False))

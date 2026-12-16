"""用集成包冻结的旧定位源码重新运行原112帧；不修改已接纳路线包。"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from navigation import LocalTracker, RouteNavigator, RouteRecorder, load_capture_frame, load_route, save_route_atomic


HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[1]
ROOT = HERE.parents[3]
CAPTURE = ROOT / "Scene_Capture/captures/20261109_165408"
REFERENCE = {72, 73, 74, 75}
EXPECTED_REVISION = "e4727c6dcaf94ebae77afbdb9bb6a6ada059eb5633f19d9fa69db4909767ed38"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    tracker = LocalTracker()
    recorder = RouteRecorder("development_camera_motion_20261109")
    local_rows = []
    for index in range(112):
        frame = load_capture_frame(CAPTURE, index)
        result = tracker.update(frame)
        local_rows.append(result)
        if index in REFERENCE:
            recorder.add(frame, result)
    generated_route = HERE / "generated_development_route.json"
    save_route_atomic(generated_route, recorder.package(load_capture_frame(CAPTURE, 72).calibration))
    route = load_route(generated_route)
    accepted = load_route(MODULE / "evidence/development_route.json")
    if route["route_revision"] != EXPECTED_REVISION or accepted["route_revision"] != EXPECTED_REVISION:
        raise ValueError("old_route_revision_not_reproduced")
    navigator = RouteNavigator(route)
    queries = []
    for index in range(76, 112):
        frame = load_capture_frame(CAPTURE, index)
        location = navigator.localize(frame)
        status = navigator.step(location)
        queries.append({"frame_id": frame.frame_id, "route_status": location["route_status"],
                        "reason": location["reason"], "quality": location.get("quality"),
                        "reference_frame_id": location.get("reference_frame_id"),
                        "T_route_camera": location.get("T_route_camera"),
                        "route_location": location, "navigation": status})
    hashes = hashlib.sha256()
    for index in range(112):
        for stream in ("rgb", "depth"):
            file = CAPTURE / stream / f"f{index:05d}.png"
            hashes.update(f"{stream}/f{index:05d}.png\n".encode())
            hashes.update(file.read_bytes())
    result = {"schema": "route-v1-reproduced-20261110", "provenance": "reproduced_from_frozen_v1/20261110",
              "original_replay_result_status": "original_json_overwritten_unavailable; this is a new real rerun, not a restored original file",
              "source_bundle": "Main_Control/integration/bundles/control_stack_replay_20261109.zip",
              "source_member": "app/Main_Control/route_navigation/navigation.py",
              "source_sha256": {"frozen_navigation.py": sha(HERE / "navigation.py"),
                                "reproduce_v1.py": sha(HERE / "reproduce_v1.py")},
              "input_sha256": {"capture_json": sha(CAPTURE / "capture.json"),
                                "ordered_112_rgb_depth_png": hashes.hexdigest()},
              "source_capture": "20261109_165408", "clock": "timestamp_domain.system_time",
              "reference_frame_ids": [f"f{i:05d}" for i in sorted(REFERENCE)],
              "query_frame_ids": [f"f{i:05d}" for i in range(76, 112)],
              "route_revision": route["route_revision"], "accepted_route_revision": accepted["route_revision"],
              "local_tracking_count": sum(x["tracking"] == "tracking" for x in local_rows),
              "local_lost_count": sum(x["tracking"] == "lost" for x in local_rows),
              "local_reason_counts": dict(Counter(x["reason"] for x in local_rows)),
              "route_localized_count": sum(x["route_status"] == "localized" for x in queries),
              "route_reason_counts": dict(Counter(x["reason"] for x in queries)),
              "local_rows": local_rows, "route_queries": queries,
              "scope": "same original capture; no independent rewalk or absolute pose ground truth"}
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    (HERE / "reproduced_replay_result.json").write_text(encoded, encoding="utf-8")
    (MODULE / "evidence/replay_result.json").write_text(encoded, encoding="utf-8")
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: result[k] for k in ("route_revision", "local_tracking_count",
                                                 "local_lost_count", "route_localized_count")}, ensure_ascii=False))

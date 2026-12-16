"""只读采集回放：记录开发路线，原子保存加载，再用未入包帧查询。"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from navigation import LocalTracker, RouteNavigator, RouteRecorder, load_capture_frame, load_route, save_route_atomic


def run(capture: Path, output: Path) -> dict:
    started = time.perf_counter()
    tracker = LocalTracker()
    recorder = RouteRecorder("development_camera_motion_20261109")
    local_rows = []
    reference_ids = {72, 73, 74, 75}
    for index in range(112):
        frame = load_capture_frame(capture, index)
        pose = tracker.update(frame)
        local_rows.append(pose)
        if index in reference_ids:
            recorder.add(frame, pose)
    route_path = output / "development_route.json"
    save_route_atomic(route_path, recorder.package(load_capture_frame(capture, 72).calibration))
    navigator = RouteNavigator(load_route(route_path))
    queries = []
    for index in list(range(76, 112)):
        frame = load_capture_frame(capture, index)
        location = navigator.localize(frame)
        status = navigator.step(location)
        queries.append({"frame_id": frame.frame_id, "route_status": location["route_status"],
                        "reason": location["reason"], "quality": location.get("quality"),
                        "reference_frame_id": location.get("reference_frame_id"),
                        "T_route_camera": location.get("T_route_camera"),
                        "route_location": location, "navigation": status})
    # 异场景只有已对齐到彩色的深度，不能二次按原始 depth_to_color 投影。
    # 此处仅检参考特征到异场景 RGB 的几何匹配，不调用完整时序定位入口。
    negative = None
    dynamic = capture.parent / "20261109_213545_dynamic" / "samples"
    if (dynamic / "f00001.npz").exists():
        image = cv2.imread(str(dynamic / "f00001.jpg"))
        with np.load(dynamic / "f00001.npz") as data:
            aligned = data["depth"].copy()
        keypoints, des = navigator.visual.orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        uv = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)
        ij = np.rint(uv).astype(int)
        z = aligned[np.clip(ij[:, 1], 0, aligned.shape[0] - 1),
                    np.clip(ij[:, 0], 0, aligned.shape[1] - 1)] * navigator.route["calibration"]["depth_scale_m"]
        query_features = {"uv": uv, "des": des, "z": z}
        negative = {"scope": "injected_feature_only; aligned_color_depth; timestamp_pair_unavailable",
                    "source": "20261109_213545_dynamic/samples/f00001",
                    "reference_results": []}
        for node, ref in zip(navigator.route["nodes"], navigator.features):
            pose, quality = navigator.visual.estimate(ref, query_features, navigator.route["calibration"])
            negative["reference_results"].append({"reference_frame_id": node["frame_id"],
                                                  "qualified": pose is not None, **quality})
    result = {"capture": str(capture), "reference_frame_ids": [f"f{i:05d}" for i in sorted(reference_ids)],
              "query_frame_ids": [f"f{i:05d}" for i in range(76, 112)],
              "local_tracking_count": sum(row["tracking"] == "tracking" for row in local_rows),
              "local_lost_count": sum(row["tracking"] == "lost" for row in local_rows),
              "local_rows": local_rows, "route_localized_count": sum(q["route_status"] == "localized" for q in queries),
              "route_queries": queries, "route_file": str(route_path),
              "dynamic_negative": negative,
              "scope": "same_capture_development_replay; no_independent_rewalk_or_body_heading"}
    ordered_sha = hashlib.sha256()
    for index in range(112):
        for stream in ("rgb", "depth"):
            file = capture / stream / f"f{index:05d}.png"
            ordered_sha.update(f"{stream}/f{index:05d}.png\n".encode())
            ordered_sha.update(file.read_bytes())
    result["input_sha256"] = {"capture_json": hashlib.sha256((capture / "capture.json").read_bytes()).hexdigest(),
                              "ordered_112_rgb_depth_png": ordered_sha.hexdigest()}
    if negative is not None:
        result["input_sha256"]["dynamic_f00001_jpg"] = hashlib.sha256((dynamic / "f00001.jpg").read_bytes()).hexdigest()
        result["input_sha256"]["dynamic_f00001_npz"] = hashlib.sha256((dynamic / "f00001.npz").read_bytes()).hexdigest()
    code_sha = hashlib.sha256()
    result["source_sha256"] = {}
    for name in ("navigation.py", "replay.py", "failure_replay.py", "test_navigation.py", "verify.py"):
        contents = (Path(__file__).parent / name).read_bytes()
        result["source_sha256"][name] = hashlib.sha256(contents).hexdigest()
        code_sha.update(name.encode() + b"\n" + contents)
    result["source_sha256"]["ordered_source_bundle"] = code_sha.hexdigest()
    result["source_db3_size_bytes"] = (capture / "source.db3").stat().st_size
    result["software"] = {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}
    result["clock"] = "timestamp_domain.system_time; original RGB and depth device timestamps in ms"
    result["local_reason_counts"] = dict(Counter(row["reason"] for row in local_rows))
    result["route_reason_counts"] = dict(Counter(row["reason"] for row in queries))
    result["processing_wall_s_excluding_json_write"] = round(time.perf_counter() - started, 3)
    output.mkdir(parents=True, exist_ok=True)
    (output / "replay_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "evidence" / "task_direction_dynamic_v1")
    args = parser.parse_args()
    result = run(args.capture, args.output)
    print(json.dumps({k: result[k] for k in ("local_tracking_count", "local_lost_count", "route_localized_count", "scope")}, ensure_ascii=False))

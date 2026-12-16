"""冻结输入上的原 LocalTracker CPU 基线；不会接触设备或修改 Scene_Capture。"""
from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from navigation import Frame, LocalTracker


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "evidence" / "dynamic_input_manifest.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for part in iter(lambda: file.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def aligned_calibration(info: dict) -> dict:
    color = dict(info["camera_info"])
    depth = dict(color)
    depth["model"] = "distortion.none"
    return {"color": color, "depth": depth, "depth_scale_m": info["depth_scale_m"],
            "depth_geometry": "color_aligned",
            "depth_to_color": {"rotation": [1, 0, 0, 0, 1, 0, 0, 0, 1], "translation": [0, 0, 0]},
            "identity_meaning": "already aligned to color grid, not physical camera extrinsic",
            "raw_device_camera_info": info["raw_device_camera_info"],
            "raw_device_tf_ref_0": info["raw_device_tf_ref_0"]}


def run(variant: str = "baseline") -> dict:
    started = time.perf_counter()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if variant == "baseline" and manifest["source_code_sha256"]["navigation.py"] != sha(HERE / "navigation.py"):
        raise ValueError("frozen_locator_source_changed")
    result = {"schema": "route-dynamic-local-baseline.v1", "input_manifest_sha256": sha(MANIFEST),
              "variant": variant, "frozen_baseline_locator_sha256": manifest["source_code_sha256"]["navigation.py"],
              "locator_sha256": sha(HERE / "navigation.py"), "replay_source_sha256": sha(HERE / "dynamic_replay.py"),
              "software": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__},
              "scope": "same frozen existing recordings; source camera approximately fixed by report/background; no metric GT",
              "captures": []}
    for info in manifest["captures"]:
        capture = ROOT / "Scene_Capture" / "captures" / info["capture_id"]
        calibration = aligned_calibration(info)
        tracker = LocalTracker(mode="offline_replay")
        rows = []
        for item in info["samples"]:
            jpg = capture / "samples" / f"{item['sample_id']}.jpg"
            npz = capture / "samples" / f"{item['sample_id']}.npz"
            if sha(jpg) != item["rgb_sha256"] or sha(npz) != item["npz_sha256"]:
                raise ValueError(f"frozen_sample_hash_changed:{item['sample_id']}")
            rgb = cv2.imread(str(jpg), cv2.IMREAD_COLOR)
            with np.load(npz) as data:
                depth = data["depth"].copy()
            frame = Frame(info["capture_id"], "dynamic-cpu-replay", info["capture_id"],
                          "d435i-rgbd-color-aligned", item["sample_id"],
                          item["rgb_frame_id"], item["depth_frame_id"],
                          item["rgb_timestamp_ms"], item["depth_timestamp_ms"],
                          "timestamp_domain.system_time", "timestamp_domain.system_time",
                          rgb, depth, calibration, "color_aligned")
            pose = tracker.update(frame)
            rows.append({"sample_id": item["sample_id"], "source_elapsed_s": item["elapsed_s"],
                         "surface_status_diagnostic_only": item["surface_status"], **pose})
        tracking = [row for row in rows if row["tracking"] == "tracking"]
        by_epoch = []
        for epoch in sorted({row["reference_epoch"] for row in rows}):
            subset = [row for row in tracking if row["reference_epoch"] == epoch]
            shifts, angles = [], []
            for row in subset:
                t = np.asarray(row["T_anchor_camera"], float)
                shifts.append(float(np.linalg.norm(t[:3, 3])))
                angles.append(math.degrees(math.acos(float(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1, 1)))))
            by_epoch.append({"reference_epoch": epoch, "tracking_count": len(subset),
                             "start_sample": subset[0]["sample_id"] if subset else None,
                             "end_sample": subset[-1]["sample_id"] if subset else None,
                             "max_anchor_displacement_m": round(max(shifts), 4) if shifts else None,
                             "end_anchor_displacement_m": round(shifts[-1], 4) if shifts else None,
                             "max_anchor_rotation_deg": round(max(angles), 3) if angles else None,
                             "end_anchor_rotation_deg": round(angles[-1], 3) if angles else None})
        result["captures"].append({"capture_id": info["capture_id"], "window_elapsed_s": info["window_elapsed_s"],
                                   "sample_count": len(rows), "tracking_count": len(tracking),
                                   "status_counts": dict(Counter(row["tracking"] for row in rows)),
                                   "reason_counts": dict(Counter(row["reason"] for row in rows)),
                                   "per_epoch_estimated_motion_not_error": by_epoch,
                                   "depth_coordinate_frame": "color_aligned",
                                   "mapping_note": calibration["identity_meaning"], "rows": rows})
    result["processing_wall_s"] = round(time.perf_counter() - started, 3)
    target = HERE / "evidence" / ("dynamic_baseline_result.json" if variant == "baseline" else f"dynamic_{variant}_result.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("baseline", "candidate_round1", "candidate_round2", "candidate_round2_safety"), default="baseline")
    out = run(parser.parse_args().variant)
    print(json.dumps({item["capture_id"]: {"sample_count": item["sample_count"],
                                             "status_counts": item["status_counts"],
                                             "per_epoch": item["per_epoch_estimated_motion_not_error"]}
                      for item in out["captures"]}, ensure_ascii=False))

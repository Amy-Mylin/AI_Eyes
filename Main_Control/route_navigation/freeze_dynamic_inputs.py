"""在运行定位器前冻结动态回放输入；只读 Scene_Capture 原始记录。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE = ROOT / "Scene_Capture"
sys.path.insert(0, str(SCENE))
from replay_v1 import db3_camera_info, db3_stream_metadata, match_timestamp  # noqa: E402

WINDOWS = (
    ("20261109_185537_dynamic", 10.0, 119.0, "unstarted_stationary_baseline"),
    ("20261109_213545_dynamic", 105.0, 168.0, "last_begin_fixed_background_with_moving_objects"),
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for part in iter(lambda: file.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def freeze() -> dict:
    output = {"schema": "route-dynamic-input-freeze.v1", "frozen_before_locator_run": True,
              "selection_rule": "every existing sample NPZ and paired JPG whose result.json elapsed_s is in [lower,upper), sorted version; status and locator outcome do not filter",
              "window_basis": "operator report/BEGIN time and parent plus module read-only inspection of original RGB backgrounds; 185537 had no BEGIN and is described as static, 213545 last BEGIN at 103.765s with fixed cabinet frame and moving green object/arm in later original images",
              "interpretation": "camera approximately fixed from source report/background inspection; source LIVE/FROZEN retained as diagnosis only, not locator pose truth; no metric ground truth",
              "aligned_depth_rule": "samples.depth is 480x640 uint16 aligned to color; samples.map_depth/current are 240x320 kernel arrays; use color K at 640x480 and identity aligned-depth extrinsic; never project again with raw depth-to-color",
              "clock_rule": "only DB3 matched original depth and RGB metadata, both System Time; reject missing/mismatched pairs",
              "source_code_sha256": {name: sha(HERE / name) for name in ("navigation.py", "freeze_dynamic_inputs.py")},
              "captures": []}
    for capture_id, lower, upper, role in WINDOWS:
        folder = SCENE / "captures" / capture_id
        record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        rows = {row["version"]: row for row in record["frames"]}
        db3 = db3_stream_metadata(folder / "source.db3")
        selected = []
        for file in sorted((folder / "samples").glob("*.npz")):
            version = int(file.stem[1:])
            row = rows[version]
            if not lower <= row["elapsed_s"] < upper:
                continue
            depth_meta = match_timestamp(db3["frame_metadata"]["depth"], row["depth_timestamp_ms"], row["frame"])
            color_meta = match_timestamp(db3["frame_metadata"]["color"], row["rgb_timestamp_ms"])
            if depth_meta is None or color_meta is None or depth_meta["timestamp_domain"] != "System Time" or color_meta["timestamp_domain"] != "System Time":
                raise ValueError(f"missing_db3_metadata:{capture_id}:{version}")
            rgb_file = file.with_suffix(".jpg")
            rgb = cv2.imread(str(rgb_file))
            with np.load(file) as data:
                depth_shape = list(data["depth"].shape)
                depth_dtype = str(data["depth"].dtype)
                map_shape = list(data["map_depth"].shape)
            if rgb is None or list(rgb.shape) != [480, 640, 3] or depth_shape != [480, 640] or depth_dtype != "uint16" or map_shape != [240, 320]:
                raise ValueError(f"unexpected_sample_shape:{capture_id}:{version}")
            selected.append({"sample_id": file.stem, "version": version,
                             "elapsed_s": row["elapsed_s"], "surface_status": row["status"],
                             "depth_frame_id": depth_meta["frame_id"], "rgb_frame_id": color_meta["frame_id"],
                             "depth_timestamp_ms": depth_meta["timestamp_ms"], "rgb_timestamp_ms": color_meta["timestamp_ms"],
                             "depth_clock": depth_meta["timestamp_domain"], "rgb_clock": color_meta["timestamp_domain"],
                             "rgb_sha256": sha(rgb_file), "npz_sha256": sha(file)})
        if not selected:
            raise ValueError(f"selection_empty:{capture_id}")
        if any(b["depth_timestamp_ms"] <= a["depth_timestamp_ms"] or b["rgb_timestamp_ms"] <= a["rgb_timestamp_ms"] for a, b in zip(selected, selected[1:])):
            raise ValueError(f"non_monotonic_capture:{capture_id}")
        output["captures"].append({"capture_id": capture_id, "role": role, "window_elapsed_s": [lower, upper],
                                   "record_result_sha256": sha(folder / "result.json"),
                                   "source_db3_sha256": sha(folder / "source.db3"),
                                   "camera_info": record["intrinsics"],
                                   "raw_device_camera_info": db3_camera_info(folder / "source.db3"),
                                   "raw_device_tf_ref_0": db3["tf_ref_0"],
                                   "depth_scale_m": record["depth_scale"],
                                   "count": len(selected), "samples": selected})
    destination = HERE / "evidence" / "dynamic_input_manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    result = freeze()
    print(json.dumps({x["capture_id"]: [x["count"], x["samples"][0]["sample_id"], x["samples"][-1]["sample_id"]]
                      for x in result["captures"]}, ensure_ascii=False))

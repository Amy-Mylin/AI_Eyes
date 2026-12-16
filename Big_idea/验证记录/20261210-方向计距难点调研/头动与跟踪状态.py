# -*- coding: utf-8 -*-
"""Relate head angular motion between 15 fps IR frames to the OpenVINS tracking status.

Read-only on archived data. Usage:
  py -3.11 -B -X utf8 头动与跟踪状态.py <raw_dir> <poses.csv> <label> <out_json>
raw_dir must contain gyro.csv, accel.csv, cam0.csv and calibration.json (sensor_ns in the same Global Time domain).
"""
import csv
import json
import sys

import numpy as np


def load_xyz(path):
    t, v = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t.append(int(row["sensor_ns"]))
            v.append((float(row["x"]), float(row["y"]), float(row["z"])))
    t = np.asarray(t, dtype=np.int64)
    order = np.argsort(t, kind="stable")
    return t[order], np.asarray(v)[order]


def main(raw_dir, poses_csv, label, out_json):
    cal = json.load(open(f"{raw_dir}/calibration.json", encoding="utf-8"))
    fx = float(cal["left"]["focal"][0])
    fps = float(cal["fps"])
    gt, gw = load_xyz(f"{raw_dir}/gyro.csv")
    at, av = load_xyz(f"{raw_dir}/accel.csv")

    # gravity direction in the IMU frame from 1 s moving-average accel, interpolated to gyro times
    win = max(1, int(round(len(at) / ((at[-1] - at[0]) / 1e9))))
    kernel = np.ones(win) / win
    smooth = np.stack([np.convolve(av[:, k], kernel, mode="same") for k in range(3)], axis=1)
    up = np.stack([np.interp(gt, at, smooth[:, k]) for k in range(3)], axis=1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    speed = np.linalg.norm(gw, axis=1)                      # rad/s, all axes
    yaw_rate = np.abs(np.sum(gw * up, axis=1))              # rad/s about gravity
    dt = np.diff(gt, prepend=gt[0]) / 1e9
    dt = np.clip(dt, 0, 0.05)
    cum_rot = np.cumsum(speed * dt)
    cum_yaw = np.cumsum(yaw_rate * dt)

    frames = []
    with open(poses_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames.append((int(row["sensor_ns"]), row["status"]))
    frames.sort()

    recs = []
    for i, (t, status) in enumerate(frames):
        if i == 0:
            continue
        t0 = frames[i - 1][0]
        if t - t0 > 3e8:          # skip across long gaps
            continue
        r = np.interp([t0, t], gt, cum_rot)
        y = np.interp([t0, t], gt, cum_yaw)
        sel = (gt > t - int(5e8)) & (gt <= t)
        peak = float(np.max(speed[sel])) if np.any(sel) else float("nan")
        recs.append({
            "t": t, "status": status,
            "rot_deg": float(np.degrees(r[1] - r[0])),
            "yaw_deg": float(np.degrees(y[1] - y[0])),
            "peak_dps_prev500ms": float(np.degrees(peak)),
        })

    rot = np.array([r["rot_deg"] for r in recs])
    tracked = np.array([r["status"] == "tracked" for r in recs])
    gap = np.array([r["status"] == "input_gap" for r in recs])
    bins = [0, 1, 2, 4, 6, 8, 12, 1e9]
    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (rot >= lo) & (rot < hi) & ~gap
        n = int(m.sum())
        table.append({
            "rot_per_frame_deg": f"{lo}-{hi if hi < 1e8 else 'inf'}",
            "approx_px_shift_at_center": f"{fx*np.radians(lo):.0f}-{fx*np.radians(hi):.0f}" if hi < 1e8 else f">{fx*np.radians(lo):.0f}",
            "frames": n,
            "tracked_share": round(float(tracked[m].mean()), 3) if n else None,
        })

    # loss events: tracked -> lost/initializing/reacquiring (input gaps excluded)
    events = []
    for a, b in zip(recs[:-1], recs[1:]):
        if a["status"] == "tracked" and b["status"] in ("lost", "initializing", "reacquiring"):
            events.append(b["peak_dps_prev500ms"])
    all_peaks = np.array([r["peak_dps_prev500ms"] for r in recs if r["status"] == "tracked"])

    speed_dps = np.degrees(speed)
    out = {
        "label": label,
        "fps": fps, "fx_px": fx,
        "frames_scored": len(recs),
        "status_counts": {s: int(sum(r["status"] == s for r in recs)) for s in sorted({r["status"] for r in recs})},
        "head_angular_speed_dps_percentiles": {p: round(float(np.percentile(speed_dps, p)), 1) for p in (50, 75, 90, 95, 99)},
        "per_frame_rotation_deg_percentiles": {p: round(float(np.percentile(rot, p)), 2) for p in (50, 75, 90, 95, 99)},
        "tracked_share_by_rotation_per_frame": table,
        "loss_events": len(events),
        "loss_event_peak_dps_prev500ms_median": round(float(np.median(events)), 1) if events else None,
        "tracked_frames_peak_dps_prev500ms_median": round(float(np.median(all_peaks)), 1) if len(all_peaks) else None,
        "what_if_px_shift_P95": {
            f"{f}fps": round(float(fx * np.radians(np.percentile(speed_dps, 95)) / f), 1) for f in (15, 30, 60, 90)
        },
        "blur_px_per_ms_exposure_at_P95_speed": round(float(fx * np.radians(np.percentile(speed_dps, 95)) / 1000), 2),
        "notes": "rot_deg integrates |gyro| between consecutive IR exposures; px shift = fx*angle (image centre, small angle). Exposure time was not recorded, so blur is given per millisecond of exposure.",
    }
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])

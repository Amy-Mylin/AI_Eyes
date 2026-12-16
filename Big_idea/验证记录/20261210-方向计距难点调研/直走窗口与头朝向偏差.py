# -*- coding: utf-8 -*-
"""On labelled straight-walking windows: (1) how noisy is the travel direction taken from the camera
displacement over the past T seconds, and (2) how far does the head (camera) yaw deviate from the
travel direction. Read-only. Reuses helpers from 陀螺延续与颈部支点.py.

Usage: py -3.11 -B -X utf8 直走窗口与头朝向偏差.py <labels.json> <key> <poses.csv> <out_json>
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("base", os.path.join(here, "陀螺延续与颈部支点.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def main(labels_path, key, poses_csv, out_json):
    labels = {r["sensor_ns"]: r for r in json.load(open(labels_path, encoding="utf-8-sig"))[key]["rows"]}
    poses = base.load_poses(poses_csv)
    for p in poses:
        p["R"] = p["q"]  # body_to_world, verified by 陀螺延续与颈部支点.py
    up = int(np.argmax(np.abs(np.mean([p["R"][:, 1] for p in poses], axis=0))))
    h = [i for i in range(3) if i != up]

    def hz(v):
        return np.array([v[h[0]], v[h[1]]])

    def ang(v):
        return math.degrees(math.atan2(v[1], v[0]))

    tracked = [p for p in poses if p["t"] in labels]
    wins, cur = [], []
    for p in tracked:
        lab = labels[p["t"]]
        ok = lab["movement"] == 1 and lab["body_turn"] == 0
        if ok and (not cur or (p["epoch"] == cur[-1]["epoch"] and p["t"] - cur[-1]["t"] < 2.5e8)):
            cur.append(p)
        else:
            if cur:
                wins.append(cur)
            cur = [p] if ok else []
    if cur:
        wins.append(cur)
    wins = [w for w in wins if (w[-1]["t"] - w[0]["t"]) / 1e9 >= 2.5 and np.linalg.norm(hz(w[-1]["p"] - w[0]["p"])) >= 1.0]

    spans = (0.45, 0.9, 1.35, 1.8)
    dev = {f"{s}s": [] for s in spans}
    head = []
    speeds = []
    for w in wins:
        ref = ang(hz(w[-1]["p"] - w[0]["p"]))
        ts = np.array([p["t"] for p in w])
        speeds.append(np.linalg.norm(hz(w[-1]["p"] - w[0]["p"])) / ((ts[-1] - ts[0]) / 1e9))
        for i, p in enumerate(w):
            for s in spans:
                j = int(np.searchsorted(ts, p["t"] - int(s * 1e9)))
                if (p["t"] - ts[j]) / 1e9 < s - 0.1:
                    continue
                v = hz(p["p"] - w[j]["p"])
                if np.linalg.norm(v) > 0.03:
                    dev[f"{s}s"].append(abs(base.wrap(ang(v) - ref)))
            f = hz(p["R"][:, 2])
            head.append(base.wrap(ang(f) - ref))
    head = np.array(head)
    offset = float(np.median(head)) if len(head) else 0.0
    head_dev = np.abs([base.wrap(x - offset) for x in head])
    out = {
        "key": key,
        "straight_windows": len(wins),
        "straight_seconds": round(sum((w[-1]["t"] - w[0]["t"]) / 1e9 for w in wins), 2),
        "walking_speed_mps_median": round(float(np.median(speeds)), 3) if speeds else None,
        "displacement_direction_error_vs_window_direction": {
            k: {"n": len(v), "P50_deg": base.pct(v, 50), "P90_deg": base.pct(v, 90)} for k, v in dev.items()},
        "head_yaw_minus_travel": {"median_offset_deg": round(offset, 2), "n": int(len(head_dev)),
                                  "P50_abs_deg": base.pct(head_dev, 50), "P90_abs_deg": base.pct(head_dev, 90),
                                  "share_over_15deg": round(float(np.mean(head_dev > 15)), 3) if len(head_dev) else None},
        "note": "reference = net displacement direction of each labelled straight window (>=2.5 s, >=1 m); head yaw uses the camera forward axis after removing the median mounting offset",
    }
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])

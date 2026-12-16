# -*- coding: utf-8 -*-
"""BlindWays cane-user skeletons: if the last good travel direction is carried forward by the change
in waist (pelvis) yaw, how large is the error after T seconds? Compared with simply holding the last
direction. Pelvis yaw optionally smoothed over one second to suppress the stride oscillation.

Usage: py -3.11 -B -X utf8 盲人持杖骨架_腰转角延续走向.py <BlindWays预检目录> <out_json>
"""
import glob
import json
import os
import sys

import numpy as np

FPS = 60
PELVIS, R_HIP, L_HIP = 0, 15, 19


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def pct(v, p):
    return round(float(np.percentile(v, p)), 2) if len(v) else None


def main(folder, out_json):
    horizons = (1, 2, 3, 5)
    res = {f"{h}s": {"hold_last": [], "pelvis_raw": [], "pelvis_smooth_1s": []} for h in horizons}
    smooth_vs_raw = {"raw": [], "smooth_1s": []}
    for path in sorted(glob.glob(os.path.join(folder, "*.npy"))):
        j = np.load(path)
        xy = j[:, :, :2]
        pel = xy[:, PELVIS]
        hip = xy[:, L_HIP] - xy[:, R_HIP]
        yaw = np.unwrap(np.arctan2(hip[:, 0], -hip[:, 1]))
        k = FPS
        sm = np.convolve(yaw, np.ones(k) / k, mode="same")
        n = len(j)

        def travel(t):
            # direction of the pelvis over the previous 1 s; None if too short (standing)
            if t - FPS < 0:
                return None
            v = pel[t] - pel[t - FPS]
            if np.linalg.norm(v) < 0.25:
                return None
            return np.degrees(np.arctan2(v[1], v[0]))

        for t0 in range(FPS, n, FPS // 4):
            d0 = travel(t0)
            if d0 is None:
                continue
            for h in horizons:
                t1 = t0 + h * FPS
                if t1 >= n - FPS // 2:
                    continue
                d1 = travel(t1)
                if d1 is None:
                    continue
                res[f"{h}s"]["hold_last"].append(abs(wrap(d0 - d1)))
                res[f"{h}s"]["pelvis_raw"].append(abs(wrap(d0 + np.degrees(yaw[t1] - yaw[t0]) - d1)))
                res[f"{h}s"]["pelvis_smooth_1s"].append(abs(wrap(d0 + np.degrees(sm[t1] - sm[t0]) - d1)))
    out = {
        "propagated_travel_direction_error_deg": {
            h: {k: {"n": len(v), "P50": pct(v, 50), "P90": pct(v, 90)} for k, v in d.items()} for h, d in res.items()},
        "notes": [
            "travel direction = pelvis displacement over the previous 1 s (>= 0.25 m), sampled every 0.25 s",
            "hold_last = keep the last direction; pelvis_* = last direction + change in pelvis (hip-line) yaw",
            "BlindWays clips are short (10 s) and include stops, turns and cane probing; 7 clips, 3 participants",
        ],
    }
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])

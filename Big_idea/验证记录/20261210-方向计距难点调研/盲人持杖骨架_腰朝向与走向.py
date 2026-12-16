# -*- coding: utf-8 -*-
"""BlindWays cane-user skeletons (Xsens joint order, 60 fps, metres, z up): does the waist / chest
facing direction follow the travel direction, and how noisy is a short-window displacement direction
for the head vs the pelvis? Read-only on the 7 clips already downloaded by the project.

Usage: py -3.11 -B -X utf8 盲人持杖骨架_腰朝向与走向.py <BlindWays预检目录> <out_json>
"""
import glob
import json
import os
import sys

import numpy as np

FPS = 60
PELVIS, T8, NECK, HEAD, R_SH, L_SH, R_HIP, L_HIP = 0, 4, 5, 6, 7, 11, 15, 19


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def pct(v, p):
    return round(float(np.percentile(v, p)), 2) if len(v) else None


def main(folder, out_json):
    groups = ("straight", "turning")
    facing = {g: {"pelvis": [], "chest": [], "head_proxy_neck_to_head": []} for g in groups}
    disp = {g: {f"{name}_{w}s": [] for name in ("head", "pelvis") for w in (0.3, 0.5, 1.0)} for g in groups}
    walk_s = 0.0
    group_s = {g: 0.0 for g in groups}
    per_clip = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.npy"))):
        j = np.load(path)
        xy = j[:, :, :2]
        n = len(j)
        half = FPS  # +-1 s centred reference
        speed_win = FPS // 2
        pelvis = xy[:, PELVIS]
        clip_rows = {"pelvis": [], "chest": []}
        offsets = {}
        # facing directions: perpendicular to the right->left line, sign chosen below
        hip = xy[:, L_HIP] - xy[:, R_HIP]
        sh = xy[:, L_SH] - xy[:, R_SH]
        face = {
            "pelvis": np.degrees(np.arctan2(hip[:, 0], -hip[:, 1])),
            "chest": np.degrees(np.arctan2(sh[:, 0], -sh[:, 1])),
        }
        hd = xy[:, HEAD] - xy[:, NECK]
        face["head_proxy_neck_to_head"] = np.degrees(np.arctan2(hd[:, 1], hd[:, 0]))
        frames = []
        for t in range(half, n - half):
            v = pelvis[t] - pelvis[t - speed_win]
            if np.linalg.norm(v) / 0.5 < 0.2:
                continue
            ref_v = pelvis[t + half] - pelvis[t - half]
            if np.linalg.norm(ref_v) < 0.3:
                continue
            older = pelvis[t] - pelvis[t - half]
            newer = pelvis[t + half] - pelvis[t]
            if min(np.linalg.norm(older), np.linalg.norm(newer)) < 0.15:
                continue
            bend = abs(wrap(np.degrees(np.arctan2(newer[1], newer[0]) - np.arctan2(older[1], older[0]))))
            frames.append((t, np.degrees(np.arctan2(ref_v[1], ref_v[0])), "straight" if bend < 10 else "turning"))
        walk_s += len(frames) / FPS
        for g in groups:
            group_s[g] += sum(1 for f in frames if f[2] == g) / FPS
        for name in face:
            straight_diffs = [wrap(face[name][t] - ref) for t, ref, g in frames if g == "straight"]
            if not straight_diffs:
                continue
            off = float(np.median(straight_diffs))  # per-clip constant offset from straight walking only
            offsets[name] = round(off, 1)
            for t, ref, g in frames:
                facing[g][name].append(abs(wrap(face[name][t] - ref - off)))
            if name in clip_rows:
                clip_rows[name] = np.abs([wrap(x - off) for x in straight_diffs])
        for t, ref, g in frames:
            for w in (0.3, 0.5, 1.0):
                k = int(w * FPS)
                if t - k < 0:
                    continue
                for name, idx in (("head", HEAD), ("pelvis", PELVIS)):
                    v = xy[t, idx] - xy[t - k, idx]
                    if np.linalg.norm(v) > 0.03:
                        disp[g][f"{name}_{w}s"].append(abs(wrap(np.degrees(np.arctan2(v[1], v[0])) - ref)))
        per_clip[os.path.basename(path)] = {
            "walking_s": round(len(frames) / FPS, 2),
            "straight_pelvis_facing_P90_deg": pct(clip_rows["pelvis"], 90),
            "straight_chest_facing_P90_deg": pct(clip_rows["chest"], 90),
            "median_offsets_deg": offsets,
        }
    out = {
        "clips": len(per_clip),
        "walking_seconds": round(walk_s, 1),
        "seconds_by_group": {g: round(v, 1) for g, v in group_s.items()},
        "facing_minus_travel_abs_deg": {
            g: {k: {"P50": pct(v, 50), "P90": pct(v, 90), "share_over_15deg": round(float(np.mean(np.array(v) > 15)), 3) if v else None}
                for k, v in d.items()} for g, d in facing.items()},
        "short_window_displacement_direction_error_deg": {
            g: {k: {"n": len(v), "P50": pct(v, 50), "P90": pct(v, 90)} for k, v in d.items()} for g, d in disp.items()},
        "per_clip": per_clip,
        "notes": [
            "walking = pelvis speed over the past 0.5 s >= 0.2 m/s; travel reference = pelvis displacement over +-1 s (>= 0.3 m)",
            "straight = the +-1 s pelvis chords differ by < 10 deg; turning otherwise (the centred reference lags the body there)",
            "facing = perpendicular of the right-to-left hip / shoulder line; a per-clip constant offset estimated on straight frames is removed",
            "head_proxy uses the neck->head horizontal vector; BlindWays gives no face orientation, so this is only a rough proxy",
        ],
    }
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])

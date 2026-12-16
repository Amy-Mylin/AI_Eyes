# -*- coding: utf-8 -*-
"""Two read-only feasibility checks on archived glasses recordings.

A. How long does bias-corrected head-gyro integration keep head yaw close to the VIO yaw?
B. Does a fixed neck pivot (camera -> rotation centre offset) remove the camera displacement
   produced by head turns while standing, without removing real walking displacement?

Usage:
  py -3.11 -B -X utf8 陀螺延续与颈部支点.py <labels.json> <key> <raw_dir> <poses.csv> <out_json> [pivot_json_from_other_run]
labels.json is 联网链路测试/盒端复验/20261202_头转与行进方向/分轴训练标签.json at A_Eyes_Online commit 0e63bb9.
"""
import csv
import json
import math
import sys

import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3) + skew(v)
    k = skew(v / th)
    return np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * (k @ k)


def log_so3(r):
    c = max(-1.0, min(1.0, (np.trace(r) - 1) / 2))
    th = math.acos(c)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
    if th < 1e-9:
        return w
    return th / math.sin(th) * w


def qmat(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def pct(a, p):
    return round(float(np.percentile(a, p)), 3) if len(a) else None


def load_gyro(path):
    t, v = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t.append(int(row["sensor_ns"]))
            v.append((float(row["x"]), float(row["y"]), float(row["z"])))
    t = np.asarray(t, dtype=np.int64)
    o = np.argsort(t, kind="stable")
    return t[o], np.asarray(v)[o]


def load_poses(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["status"] != "tracked":
                continue
            vals = [float(row[k]) for k in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
            if not all(math.isfinite(v) for v in vals):
                continue
            out.append({"t": int(row["sensor_ns"]), "epoch": row["epoch"],
                        "p": np.array(vals[:3]), "q": qmat(*vals[3:])})
    out.sort(key=lambda r: r["t"])
    return out


def integrate(gt, gw, ta, tb, bias):
    """Body-frame rotation from ta to tb by zero-order hold of gyro samples."""
    r = np.eye(3)
    i = int(np.searchsorted(gt, ta, side="right"))
    prev = ta
    while i < len(gt) and gt[i] <= tb:
        dt = (gt[i] - prev) / 1e9
        if 0 < dt < 0.05:
            r = r @ exp_so3((gw[i] - bias) * dt)
        prev = gt[i]
        i += 1
    if i < len(gt):
        dt = (tb - prev) / 1e9
        if 0 < dt < 0.05:
            r = r @ exp_so3((gw[i] - bias) * dt)
    return r


def main(labels_path, key, raw_dir, poses_csv, out_json, pivot_from=None):
    labels = json.load(open(labels_path, encoding="utf-8-sig"))[key]["rows"]
    gt, gw = load_gyro(f"{raw_dir}/gyro.csv")
    poses = load_poses(poses_csv)

    # --- pose convention: pick the one whose consecutive relative rotation matches the gyro
    errs = {"body_to_world": [], "world_to_body": []}
    for a, b in zip(poses[:-1], poses[1:]):
        if a["epoch"] != b["epoch"] or b["t"] - a["t"] > 1.0e8:
            continue
        rg = integrate(gt, gw, a["t"], b["t"], np.zeros(3))
        errs["body_to_world"].append(np.linalg.norm(log_so3(rg.T @ (a["q"].T @ b["q"]))))
        errs["world_to_body"].append(np.linalg.norm(log_so3(rg.T @ (a["q"] @ b["q"].T))))
    conv = min(errs, key=lambda k: np.median(errs[k]))
    for p in poses:
        p["R"] = p["q"] if conv == "body_to_world" else p["q"].T
    up_axis = int(np.argmax(np.abs(np.mean([p["R"][:, 1] for p in poses], axis=0))))  # camera +y is down
    up_sign = -np.sign(np.mean([p["R"][up_axis, 1] for p in poses]))
    h_axes = [i for i in range(3) if i != up_axis]

    def yaw(r):
        f = r[:, 2]  # camera forward
        return math.degrees(math.atan2(f[h_axes[1]], f[h_axes[0]])) * up_sign

    def horiz(v):
        return np.array([v[h_axes[0]], v[h_axes[1]]])

    # --- A. gyro-only head yaw propagation vs VIO
    times = np.array([p["t"] for p in poses])
    epochs = [p["epoch"] for p in poses]
    horizons = (2, 5, 10, 20, 30)
    bias_window = 10.0
    res = {f"{h}s": {"window_bias": [], "no_bias": []} for h in horizons}
    start = times[0]
    while start < times[-1]:
        t0 = start
        start += int(1e9)
        i0 = int(np.searchsorted(times, t0))
        if i0 >= len(poses):
            break
        ib = int(np.searchsorted(times, poses[i0]["t"] - int(bias_window * 1e9)))
        if epochs[ib] != epochs[i0] or (poses[i0]["t"] - poses[ib]["t"]) < (bias_window - 1) * 1e9:
            continue
        samples, weights = [], []
        for a, b in zip(poses[ib:i0], poses[ib + 1:i0 + 1]):
            dt = (b["t"] - a["t"]) / 1e9
            if a["epoch"] != b["epoch"] or not 0 < dt < 0.1:
                continue
            w_vio = log_so3(a["R"].T @ b["R"]) / dt
            sel = (gt > a["t"]) & (gt <= b["t"])
            if not np.any(sel):
                continue
            samples.append(gw[sel].mean(axis=0) - w_vio)
            weights.append(dt)
        if len(samples) < 50:
            continue
        bias = np.average(np.array(samples), axis=0, weights=np.array(weights))
        for h in horizons:
            j = int(np.searchsorted(times, poses[i0]["t"] + int(h * 1e9)))
            if j >= len(poses) or epochs[j] != epochs[i0] or poses[j]["t"] - poses[i0]["t"] > (h + 0.2) * 1e9:
                continue
            ref = yaw(poses[j]["R"])
            for name, b in (("window_bias", bias), ("no_bias", np.zeros(3))):
                rp = poses[i0]["R"] @ integrate(gt, gw, poses[i0]["t"], poses[j]["t"], b)
                res[f"{h}s"][name].append(abs(wrap(yaw(rp) - ref)))
    gyro_summary = {
        h: {name: {"n": len(v), "P50_deg": pct(v, 50), "P90_deg": pct(v, 90), "max_deg": round(max(v), 2) if v else None}
            for name, v in d.items()}
        for h, d in res.items()}

    # --- B. neck pivot
    lab = {r["sensor_ns"]: r for r in labels}
    tracked = [p for p in poses if p["t"] in lab]
    for p in tracked:
        p["lab"] = lab[p["t"]]

    def windows(pred):
        out, cur = [], []
        for p in tracked:
            if pred(p["lab"]) and (not cur or (p["epoch"] == cur[-1]["epoch"] and p["t"] - cur[-1]["t"] < 2.5e8)):
                cur.append(p)
            else:
                if len(cur) >= 2:
                    out.append(cur)
                cur = [p] if pred(p["lab"]) else []
        if len(cur) >= 2:
            out.append(cur)
        return out

    stand = windows(lambda r: r["movement"] == 0)
    walk = windows(lambda r: r["movement"] == 1)

    def yaw_range(w):
        y = np.unwrap(np.radians([yaw(p["R"]) for p in w]))
        return math.degrees(float(y.max() - y.min()))

    fit_windows = [w for w in stand if len(w) >= 10 and yaw_range(w) >= 15]
    if pivot_from:
        d = np.array(json.load(open(pivot_from, encoding="utf-8"))["pivot"]["d_cam_m"])
        fit_note = f"d taken from {pivot_from}"
    elif fit_windows:
        rows, rhs = [], []
        nw = len(fit_windows)
        for wi, w in enumerate(fit_windows):
            for p in w:
                a = np.zeros((3, 3 + 3 * nw))
                a[:, 0:3] = p["R"]
                a[:, 3 + 3 * wi:6 + 3 * wi] = -np.eye(3)
                rows.append(a)
                rhs.append(-p["p"])
        a = np.vstack(rows)
        b = np.concatenate(rhs)
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        d = sol[:3]
        fit_note = f"fitted on {len(fit_windows)} standing windows with yaw range >= 15 deg"
    else:
        d = np.zeros(3)
        fit_note = "no usable standing window"

    def path_stats(w, use_neck):
        pts = [horiz(p["p"] + (p["R"] @ d if use_neck else 0)) for p in w]
        steps = [float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:])]
        c = np.mean(pts, axis=0)
        return sum(steps), max(float(np.linalg.norm(x - c)) for x in pts), float(np.linalg.norm(pts[-1] - pts[0]))

    def summarise(ws):
        cam = [path_stats(w, False) for w in ws]
        neck = [path_stats(w, True) for w in ws]
        return {
            "windows": len(ws), "frames": sum(len(w) for w in ws),
            "camera_path_m": round(sum(c[0] for c in cam), 3), "neck_path_m": round(sum(n[0] for n in neck), 3),
            "camera_net_m": round(sum(c[2] for c in cam), 3), "neck_net_m": round(sum(n[2] for n in neck), 3),
            "camera_excursion_P90_m": pct([c[1] for c in cam], 90), "neck_excursion_P90_m": pct([n[1] for n in neck], 90),
        }

    turned = [w for w in stand if yaw_range(w) >= 15]

    # heading wobble while walking straight: 0.45 s displacement direction vs 2 s direction
    straight = [p for p in tracked if p["lab"]["movement"] == 1 and p["lab"]["body_turn"] == 0]
    idx = {p["t"]: i for i, p in enumerate(poses)}

    def disp_dir(i, back_s, fwd_s, use_neck):
        t = poses[i]["t"]
        ia = int(np.searchsorted(times, t - int(back_s * 1e9)))
        ib = int(np.searchsorted(times, t + int(fwd_s * 1e9)))
        ib = min(ib, len(poses) - 1)
        if epochs[ia] != epochs[i] or epochs[ib] != epochs[i]:
            return None
        pa, pb = poses[ia], poses[ib]
        va = pa["p"] + (pa["R"] @ d if use_neck else 0)
        vb = pb["p"] + (pb["R"] @ d if use_neck else 0)
        v = horiz(vb - va)
        if np.linalg.norm(v) < 0.08:
            return None
        return math.degrees(math.atan2(v[1], v[0]))

    wobble = {"head_turn": {"camera": [], "neck": []}, "head_still": {"camera": [], "neck": []}}
    for p in straight:
        i = idx[p["t"]]
        group = "head_turn" if p["lab"]["head_yaw"] == 1 else ("head_still" if p["lab"]["head_yaw"] == 0 else None)
        if group is None:
            continue
        for name, neck in (("camera", False), ("neck", True)):
            short = disp_dir(i, 0.45, 0.0, neck)
            ref = disp_dir(i, 1.0, 1.0, True)
            if short is not None and ref is not None:
                wobble[group][name].append(abs(wrap(short - ref)))
    wobble_summary = {g: {n: {"n": len(v), "P50_deg": pct(v, 50), "P90_deg": pct(v, 90)} for n, v in d2.items()}
                      for g, d2 in wobble.items()}

    out = {
        "key": key,
        "pose_convention": conv,
        "pose_convention_median_err_deg": {k: round(math.degrees(float(np.median(v))), 3) for k, v in errs.items()},
        "gyro_only_head_yaw_error_vs_vio": gyro_summary,
        "gyro_note": "bias from the preceding 10 s of VIO-tracked frames (same epoch); reference is the VIO yaw at the horizon; VIO yaw drift is included in the error",
        "pivot": {"d_cam_m": [round(float(x), 4) for x in d], "norm_m": round(float(np.linalg.norm(d)), 4), "note": fit_note,
                  "camera_axes": "x right, y down, z forward"},
        "standing_all": summarise(stand),
        "standing_with_head_turn_ge15deg": summarise(turned),
        "walking": summarise(walk),
        "straight_walk_heading_wobble_0p45s_vs_2s": wobble_summary,
    }
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])

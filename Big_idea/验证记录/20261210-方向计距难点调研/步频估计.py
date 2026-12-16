# -*- coding: utf-8 -*-
"""Read-only: step frequency of the wearer during labelled walking, from the D435i accelerometer.

Vertical bounce repeats once per step.  Two estimators are reported:
  spectrum  - peak of the |accel| spectrum in 1.0-3.0 Hz (first version, sensitive to harmonics);
  autocorr  - acceleration projected on the local gravity direction (1 s mean), autocorrelation
              peak at lags 0.33-1.0 s (1-3 steps/s); the shortest lag whose peak is >=0.8x the
              best one is taken, so the stride (2-step) peak does not win over the step peak.
Used to translate "1-2 steps" into seconds.

Usage:
  py -3.11 -B -X utf8 步频估计.py <labels.json> <key> <raw_dir> <out_json>
labels.json is 联网链路测试/盒端复验/20261202_头转与行进方向/分轴训练标签.json at A_Eyes_Online commit 0e63bb9.
"""
import csv
import json
import sys

import numpy as np

FS = 100.0      # resample rate, Hz
WIN_S = 3.0     # analysis window
HOP_S = 0.5
BAND = (1.0, 3.0)


def load_accel(path):
    t, v = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t.append(int(row["sensor_ns"]))
            v.append((float(row["x"]), float(row["y"]), float(row["z"])))
    t = np.asarray(t, dtype=np.int64)
    o = np.argsort(t, kind="stable")
    return t[o], np.asarray(v)[o]


def walking_intervals(rows, max_gap_s=0.25):
    ts = sorted(int(r["sensor_ns"]) for r in rows if r.get("movement") == 1)
    out, start, prev = [], None, None
    for t in ts:
        if start is None:
            start = prev = t
        elif (t - prev) / 1e9 > max_gap_s:
            out.append((start, prev))
            start = prev = t
        else:
            prev = t
    if start is not None:
        out.append((start, prev))
    return out


def main():
    labels, key, raw, out = sys.argv[1:5]
    rows = json.load(open(labels, encoding="utf-8-sig"))[key]["rows"]
    t, a = load_accel(raw + "/accel.csv")
    mag = np.linalg.norm(a, axis=1)
    tt = (t - t[0]) / 1e9
    freqs, durations, ac_periods = [], [], []
    for s, e in walking_intervals(rows):
        s_rel, e_rel = (s - t[0]) / 1e9, (e - t[0]) / 1e9
        if e_rel - s_rel < WIN_S:
            continue
        durations.append(round(e_rel - s_rel, 2))
        w0 = s_rel
        while w0 + WIN_S <= e_rel:
            g = np.arange(w0, w0 + WIN_S, 1 / FS)
            x = np.interp(g, tt, mag)
            x = (x - x.mean()) * np.hanning(len(x))
            n = 4096
            spec = np.abs(np.fft.rfft(x, n))
            f = np.fft.rfftfreq(n, 1 / FS)
            m = (f >= BAND[0]) & (f <= BAND[1])
            if m.any() and spec[m].max() > 0:
                fk = f[m][int(np.argmax(spec[m]))]
                # require a clear peak: at least 2x the median in-band level
                if spec[m].max() >= 2 * np.median(spec[m]):
                    freqs.append(float(fk))
            # autocorrelation of the gravity-projected acceleration
            ax = np.stack([np.interp(g, tt, a[:, k]) for k in range(3)], axis=1)
            k1 = int(FS)  # 1 s running mean as gravity direction
            ker = np.ones(k1) / k1
            grav = np.stack([np.convolve(ax[:, k], ker, mode="same") for k in range(3)], axis=1)
            grav /= np.linalg.norm(grav, axis=1, keepdims=True)
            v = np.sum(ax * grav, axis=1)
            v = v - v.mean()
            if np.std(v) > 1e-6:
                r = np.correlate(v, v, mode="full")[len(v) - 1:]
                r = r / r[0]
                lo, hi = int(0.33 * FS), int(1.0 * FS)
                seg = r[lo:hi + 1]
                peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]]
                if peaks:
                    best = max(seg[i] for i in peaks)
                    if best >= 0.2:
                        first = min(i for i in peaks if seg[i] >= 0.8 * best)
                        ac_periods.append((lo + first) / FS)
            w0 += HOP_S
    freqs = np.asarray(freqs)
    res = dict(key=key, walking_intervals_ge_3s=len(durations), walking_seconds=round(float(sum(durations)), 2),
               windows=int(len(freqs)))
    if len(freqs):
        p25, p50, p75 = (float(np.percentile(freqs, q)) for q in (25, 50, 75))
        res["spectrum"] = dict(step_freq_hz=dict(P25=round(p25, 2), P50=round(p50, 2), P75=round(p75, 2)),
                               one_step_s=round(1 / p50, 2), two_steps_s=round(2 / p50, 2))
    if ac_periods:
        ap = np.asarray(ac_periods)
        q25, q50, q75 = (float(np.percentile(ap, q)) for q in (25, 50, 75))
        res["autocorr"] = dict(windows=int(len(ap)), step_period_s=dict(P25=round(q25, 3), P50=round(q50, 3),
                                                                         P75=round(q75, 3)),
                               step_freq_hz_P50=round(1 / q50, 2), one_step_s=round(q50, 2),
                               two_steps_s=round(2 * q50, 2))
    res["note"] = ("walking = label movement==1, consecutive exposures <=0.25 s apart, intervals >=3 s; "
                   "3 s windows every 0.5 s (overlapping, not independent); spectrum: |accel| peak in 1-3 Hz kept "
                   "if >=2x in-band median; autocorr: gravity-projected accel, lag 0.33-1.0 s, peak >=0.2")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()

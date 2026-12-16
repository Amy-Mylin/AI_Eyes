"""E4c：B3 真实直行段，头部支点相对“步幅平均线”的横向摆动，以及短窗方向的离散度。

P1b 的短窗（0.13 秒）在合成轨迹上没有步态摆动。这里用 OpenVINS 支点轨迹量化：
  lateral：t 时刻支点到以 t 为中心 1.2 秒弦线的横向距离；
  short_vs_stride：0.13 秒因果弦方向与 1.2 秒因果弦方向之差；
  另给 0.26、0.4 秒窗作对照。只用标签为 walk 且全程跟踪的段。开发资料，仅作量级。
"""
import json, math
import numpy as np
from 共用 import OUT
from E4_真实VIO与IMU import read_csv, quat_to_R, RAW, B3


def main():
    labels = json.loads((B3/'labels.json').read_bytes())
    poses = read_csv(RAW/'live/poses.csv')
    t = np.array([int(p['sensor_ns']) for p in poses])*1e-9
    ok = np.array([p['status'] == 'tracked' for p in poses])
    ep = np.array([int(p['epoch']) for p in poses])
    P = np.array([[float(p['px']), float(p['py']), float(p['pz'])] for p in poses])
    Q = np.array([[float(p['qx']), float(p['qy']), float(p['qz']), float(p['qw'])] for p in poses])
    H = np.full((len(t), 2), np.nan)
    for i in np.nonzero(ok)[0]:
        H[i] = (P[i]-.11*quat_to_R(Q[i])[:, 2])[:2]
    lateral, diffs = [], {w: [] for w in (.13, .26, .4)}
    for iv in labels['intervals']:
        if iv['kind'] != 'walk':
            continue
        a, b = int(iv['start_ns'])*1e-9, int(iv['end_ns'])*1e-9
        idx = np.nonzero(ok & (t >= a) & (t < b))[0]
        if len(idx) < 25 or len(set(ep[idx])) != 1 or np.max(np.diff(t[idx])) > .1:
            continue
        tt, hh = t[idx], H[idx]

        def at(x):
            return np.array([np.interp(x, tt, hh[:, 0]), np.interp(x, tt, hh[:, 1])])
        for k in range(len(tt)):
            if tt[k]-.6 < tt[0] or tt[k]+.6 > tt[-1]:
                continue
            p0, p1 = at(tt[k]-.6), at(tt[k]+.6)
            d = p1-p0
            if np.linalg.norm(d) < .15:
                continue
            n = np.array([-d[1], d[0]])/np.linalg.norm(d)
            lateral.append(1000*abs((hh[k]-p0)@n))
        for k in range(len(tt)):
            if tt[k]-1.2 < tt[0]:
                continue
            long = hh[k]-at(tt[k]-1.2)
            if np.linalg.norm(long) < .15:
                continue
            for w in diffs:
                s = hh[k]-at(tt[k]-w)
                if np.linalg.norm(s) < .02:
                    continue
                diff = math.atan2(s[1], s[0])-math.atan2(long[1], long[0])
                diffs[w].append(abs(math.degrees((diff+math.pi) % (2*math.pi)-math.pi)))
    lat = np.array(lateral)
    out = dict(note='B3 开发资料，标签 walk 段；速度约 0.3–0.5 m/s', samples=int(lat.size),
               lateral_from_stride_line_mm=dict(p50=float(np.median(lat)), p95=float(np.quantile(lat, .95)),
                                                max=float(lat.max())),
               direction_vs_1p2s_chord_deg={f'{w:.2f}s': dict(n=len(v), p50=float(np.median(v)),
                                                             p90=float(np.quantile(v, .9)),
                                                             p99=float(np.quantile(v, .99)))
                                           for w, v in diffs.items()})
    (OUT/'E4c_头部摆动与短窗方向.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

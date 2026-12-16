"""E4：用 B3 真实佩戴行走资料核对两件事。

1. OpenVINS（关投射器双红外＋眼镜 IMU，15 帧/秒）在短时间内的相对位置误差，
   与 S1.3 把每帧位姿当作“各自独立、±35 毫米”的模型相比差多少。
2. 只用眼镜加速度计，能否稳定区分“在走”和“没在走”（静止、原地转头）。

真值只用侧拍整理的区间标签（labels.json），不进入估计。B3 是开发期资料，
这里只做传感器特性描述，不当作独立验收。只读原始文件。
"""
import csv, json, math
from pathlib import Path
import numpy as np
from 共用 import ROOT, OUT

B3 = ROOT/'联网链路测试/数据/20261128_153636_1a60b7f6_B3复验'
RAW = B3/'V_4ddc13df/raw'


def read_csv(p):
    with open(p, encoding='utf8') as f:
        return list(csv.DictReader(f))


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def main():
    labels = json.loads((B3/'labels.json').read_bytes())
    poses = read_csv(RAW/'live/poses.csv')
    t = np.array([int(p['sensor_ns']) for p in poses])*1e-9
    status = np.array([p['status'] for p in poses])
    epoch = np.array([int(p['epoch']) for p in poses])
    feats = np.array([int(p['features']) for p in poses])
    P = np.array([[float(p['px']), float(p['py']), float(p['pz'])] for p in poses])
    Q = np.array([[float(p['qx']), float(p['qy']), float(p['qz']), float(p['qw'])] for p in poses])
    tracked = status == 'tracked'
    t0 = t[0]
    iv = [dict(kind=i['kind'], a=int(i['start_ns'])*1e-9, b=int(i['end_ns'])*1e-9,
               length=i.get('length_m'), angle=i.get('angle_deg')) for i in labels['intervals']]

    def kind_at(tt):
        for i in iv:
            if i['a'] <= tt < i['b']:
                return i['kind']
        return None
    kinds = np.array([kind_at(x) for x in t], dtype=object)

    # 头部转动支点：沿用 S1.3 约定，支点在镜头后 0.11 米。OpenVINS 位姿为 IMU→世界，
    # 这里用相机光轴近似（IMU 与左红外相距约 1–2 厘米，不影响毫米级以上结论）。
    pivot = np.full_like(P, np.nan)
    for i in np.nonzero(tracked)[0]:
        Rm = quat_to_R(Q[i])
        pivot[i] = P[i]-0.11*Rm[:, 2]
    # OpenVINS 世界 +Z 竖直，水平面取 x、y。
    H = pivot[:, :2]

    # ---- 1. 静止段：相邻已跟踪帧的支点位移
    still_steps, still_drift = [], []
    for i in iv:
        if i['kind'] != 'still':
            continue
        idx = np.nonzero(tracked & (t >= i['a']) & (t < i['b']))[0]
        if len(idx) < 3 or len(set(epoch[idx])) != 1:
            continue
        d = np.linalg.norm(np.diff(H[idx], axis=0), axis=1)
        d = d[np.diff(t[idx]) < .1]
        still_steps.extend(d.tolist())
        still_drift.append(dict(start_s=round(i['a']-t0, 2), dur_s=round(i['b']-i['a'], 2), frames=len(idx),
                                net_mm=round(1000*float(np.linalg.norm(H[idx[-1]]-H[idx[0]])), 1),
                                label_len_mm=round(1000*float(i['length'] or 0), 1)))
    still_steps = np.array(still_steps)*1000

    # ---- 2. 行走段：短窗与长窗的方向、速度、去趋势残差
    walk = dict(chord_dir_diff_deg=[], speed_04=[], seg=[], resid_mm=[])
    for i in iv:
        if i['kind'] != 'walk':
            continue
        idx = np.nonzero(tracked & (t >= i['a']) & (t < i['b']))[0]
        if len(idx) < 15 or len(set(epoch[idx])) != 1 or np.max(np.diff(t[idx])) > .1:
            continue
        tt, hh = t[idx], H[idx]
        path = float(np.sum(np.linalg.norm(np.diff(hh, axis=0), axis=1)))
        net = float(np.linalg.norm(hh[-1]-hh[0]))
        walk['seg'].append(dict(start_s=round(i['a']-t0, 2), dur_s=round(i['b']-i['a'], 2),
                                label_len_m=i['length'], vio_net_m=round(net, 3), vio_path_m=round(path, 3),
                                label_speed=round((i['length'] or 0)/(i['b']-i['a']), 3)))
        for k in range(len(idx)):
            # 0.4 秒弦（只用过去），与以当前为终点的 1.2 秒弦比较方向
            j4 = np.searchsorted(tt, tt[k]-.4)
            j12 = np.searchsorted(tt, tt[k]-1.2)
            if tt[k]-tt[0] < 1.2 or j4 >= k:
                continue
            c4 = hh[k]-hh[j4]
            c12 = hh[k]-hh[j12]
            if np.linalg.norm(c12) < .2:
                continue
            a4 = math.atan2(c4[1], c4[0])
            a12 = math.atan2(c12[1], c12[0])
            walk['chord_dir_diff_deg'].append(abs(math.degrees((a4-a12+math.pi) % (2*math.pi)-math.pi)))
            walk['speed_04'].append(float(np.linalg.norm(c4)/(tt[k]-tt[j4])))
        # 去趋势残差：每点用前后 0.33 秒的二次拟合（含真实步态摆动，偏大）
        for k in range(5, len(idx)-5):
            s = slice(k-5, k+6)
            x = tt[s]-tt[k]
            for dim in (0, 1):
                c = np.polyfit(x, hh[s, dim], 2)
                walk['resid_mm'].append(1000*float(hh[k, dim]-np.polyval(c, 0)))

    # ---- 3. 失跟与特征数
    lost_runs = []
    run = None
    for k in range(len(t)):
        bad = status[k] != 'tracked'
        if bad and run is None:
            run = [k, k]
        elif bad:
            run[1] = k
        elif run is not None:
            lost_runs.append(run)
            run = None
    if run is not None:
        lost_runs.append(run)
    lost = [dict(start_s=round(t[a]-t0, 2), dur_s=round(t[b]-t[a]+1/15, 2), status=str(status[a]),
                 label=str(kinds[a])) for a, b in lost_runs]

    # ---- 4. 加速度计判断“在走”
    acc = read_csv(RAW/'accel.csv')
    ta = np.array([int(r['sensor_ns']) for r in acc])*1e-9
    A = np.array([[float(r['x']), float(r['y']), float(r['z'])] for r in acc])
    mag = np.linalg.norm(A, axis=1)
    grid = np.arange(ta[0]+1.0, ta[-1], .1)
    feat = []
    for g in grid:
        a, b = np.searchsorted(ta, [g-1.0, g])
        seg = mag[a:b]
        feat.append(float(np.std(seg)) if len(seg) > 50 else np.nan)
    feat = np.array(feat)
    gk = np.array([kind_at(g) for g in grid], dtype=object)
    # 标签过渡后 1 秒内窗口混有两类，单列；稳定段才计分类精度
    def settled(g):
        for i in iv:
            if i['a']+1.0 <= g < i['b']:
                return True
        return False
    st = np.array([settled(g) for g in grid])
    moving = np.isin(gk, ['walk', 'walk_head_turn'])
    resting = np.isin(gk, ['still', 'head_turn'])
    ok = st & np.isfinite(feat)
    pos, neg = feat[ok & moving], feat[ok & resting]
    auc = float(np.mean([[1. if p > n else .5 if p == n else 0. for n in neg] for p in pos])) if len(pos) and len(neg) else None
    thr = float((np.quantile(neg, .99)+np.quantile(pos, .01))/2) if len(pos) and len(neg) else None
    imu = dict(windows_walking=int(len(pos)), windows_not_walking=int(len(neg)),
               std_mag_walking=dict(p01=float(np.quantile(pos, .01)), p50=float(np.median(pos))),
               std_mag_not_walking=dict(p50=float(np.median(neg)), p99=float(np.quantile(neg, .99)),
                                        max=float(np.max(neg))),
               auc=auc, threshold=thr,
               errors_at_threshold=dict(walking_called_rest=int(np.sum(pos <= thr)),
                                        rest_called_walking=int(np.sum(neg > thr))),
               head_turn_only=dict(n=int(np.sum(ok & (gk == 'head_turn'))),
                                   max=float(np.max(feat[ok & (gk == 'head_turn')])) if np.any(ok & (gk == 'head_turn')) else None))
    # 过渡时延：从标签“开始走/停下”到特征越过阈值
    delays = []
    for a_, b_ in zip(iv, iv[1:]):
        was = a_['kind'] in ('walk', 'walk_head_turn')
        now = b_['kind'] in ('walk', 'walk_head_turn')
        if was == now or a_['kind'] == 'turn' or b_['kind'] == 'turn':
            continue
        after = (grid >= b_['a']) & (grid < b_['a']+2.0) & np.isfinite(feat)
        hit = np.nonzero(after & ((feat > thr) if now else (feat <= thr)))[0]
        delays.append(dict(at_s=round(b_['a']-t0, 2), to=('走' if now else '停'),
                           delay_s=round(float(grid[hit[0]]-b_['a']), 2) if len(hit) else None))
    imu['transitions'] = delays

    sp = np.array(walk['speed_04'])
    dd = np.array(walk['chord_dir_diff_deg'])
    rs = np.abs(np.array(walk['resid_mm']))
    summary = dict(
        source=str(RAW.relative_to(ROOT)), frames=len(t), tracked=int(tracked.sum()),
        status={k: int(v) for k, v in zip(*np.unique(status, return_counts=True))},
        features_when_tracked=dict(p10=float(np.quantile(feats[tracked], .1)), p50=float(np.median(feats[tracked]))),
        still_frame_step_mm=dict(n=int(still_steps.size), p50=float(np.median(still_steps)),
                                 p95=float(np.quantile(still_steps, .95)), max=float(still_steps.max())),
        still_intervals=still_drift,
        walk_segments=walk['seg'],
        walk_speed_04s=dict(n=int(sp.size), p10=float(np.quantile(sp, .1)), p50=float(np.median(sp)),
                            p90=float(np.quantile(sp, .9))),
        walk_dir_04_vs_12_deg=dict(n=int(dd.size), p50=float(np.median(dd)), p90=float(np.quantile(dd, .9)),
                                   p99=float(np.quantile(dd, .99))),
        walk_detrended_resid_mm=dict(n=int(rs.size), p50=float(np.median(rs)), p95=float(np.quantile(rs, .95))),
        s13_model=dict(per_pose_error_mm=35, pair_error_mm=70,
                       note='S1.3 把相邻两帧的相对误差上界取 70 毫米；0.20 m/s、15 帧/秒每帧真实位移 13.3 毫米'),
        lost_runs=lost, imu_walking=imu)
    (OUT/'E4_真实VIO与IMU.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')
    brief = {k: v for k, v in summary.items() if k not in ('walk_segments', 'still_intervals', 'lost_runs')}
    brief['imu_walking'] = {k: v for k, v in imu.items() if k != 'transitions'}
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    print('lost_runs', json.dumps(lost, ensure_ascii=False))
    print('transitions', json.dumps(delays, ensure_ascii=False))
    print('still', json.dumps(still_drift, ensure_ascii=False))
    print('walk', json.dumps(walk['seg'], ensure_ascii=False))


if __name__ == '__main__':
    main()

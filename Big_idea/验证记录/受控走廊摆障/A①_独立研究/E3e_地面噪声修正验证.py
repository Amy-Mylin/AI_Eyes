"""E3e：真实 D435i 静止帧上，比较几种占用判定规则的虚假占用与真实低矮障碍检出。

输入：E3c/E3d 同一组 26 帧（曝光稳定）。地面区＝纯地砖像素（第 380–479 行、避开椅子的三段列）；
低矮真实障碍区＝两把椅子的轮脚/底座像素（第 420–479 行，左椅第 120–220 列、右椅第 380–470 列）。
规则：
  R0  S1.3 原阈值：任何一点 h≥0.04 或 h<−0.06 即占用（固定地面，取前 5 帧拟合）
  R1  逐帧重拟合地面后，同 R0 阈值
  R2  R1 + 格内至少 5 个越阈点
  R3  R2 + 阈值随距离放大：h ≥ max(0.04, 4σh)，σh 按 Z² 模型（亚像素 0.1）乘以视线对地面的倾角分量
  R4  R3 + 相邻两帧在同一格都越阈才记占用
格网 10 厘米，坐标在地面内。只读原始文件。结论只说明规则对真实噪声的量级影响，不代表现场漏检率。
"""
import json
import cv2
import numpy as np
from 共用 import OUT
from E3c_真实地面虚假占用 import META, K, SRC, ransac_plane

FLOOR_COLS = (slice(0, 95), slice(265, 360), slice(530, 640))
WHEEL_COLS = (slice(120, 220), slice(380, 470))


def pts(raw, rows, cols):
    v, u = np.mgrid[rows, cols]
    z = raw[rows, cols].astype(float)*META['scale_m']
    ok = z > 0
    x = (u-K['cx'])/K['fx']*z
    y = (v-K['cy'])/K['fy']*z
    return np.c_[x[ok], y[ok], z[ok]]


def cell_hits(P, n, c, e1, e2, thr_hi, thr_lo, min_pts):
    h = (P-c)@n
    g = np.floor(np.c_[(P-c)@e1, (P-c)@e2]/.10).astype(int)
    bad = (h >= thr_hi) | (h < thr_lo)
    keys, counts = np.unique(g[bad], axis=0, return_counts=True) if bad.any() else (np.zeros((0, 2), int), np.zeros(0, int))
    return {tuple(k) for k, cnt in zip(keys, counts) if cnt >= min_pts}, {tuple(k) for k in g}


def main():
    names = []
    for phase in META['phases']:
        for i, f in enumerate(phase['frames']):
            if f['depthMetadata']['actual_exposure'] == 130:
                names.append(f"{phase['name']}_{i:03d}")
    raws = [cv2.imread(str(SRC/'verified'/(n+'_depth.png')), cv2.IMREAD_UNCHANGED) for n in names]
    rows = slice(380, 480)
    fixed_n, fixed_c = ransac_plane(np.vstack([pts(r, rows, cs) for r in raws[:5] for cs in FLOOR_COLS]))
    e1 = np.cross(fixed_n, [1., 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(fixed_n, e1)
    rules = ['R0', 'R1', 'R2', 'R3', 'R4']
    cum_false = {r: set() for r in rules}
    cum_wheel = {r: set() for r in rules}
    prev = {r: (set(), set()) for r in rules}
    per = []
    for name, raw in zip(names, raws):
        F = np.vstack([pts(raw, rows, cs) for cs in FLOOR_COLS])
        W = np.vstack([pts(raw, slice(420, 480), cs) for cs in WHEEL_COLS])
        n, c = ransac_plane(F)
        # 视线距离与对地倾角，用于 R3 的噪声阈值
        def sigma_h(P, nn):
            rng_ = np.linalg.norm(P, axis=1)
            sin_incl = np.abs(P@nn)/rng_
            return (P[:, 2]**2*0.1/(K['fx']*0.05))*sin_incl
        row = dict(frame=name)
        for rule in rules:
            nn, cc = (fixed_n, fixed_c) if rule == 'R0' else (n, c)
            min_pts = 1 if rule in ('R0', 'R1') else 5
            out = {}
            for label, P in (('floor', F), ('wheel', W)):
                if rule in ('R3', 'R4'):
                    h = (P-cc)@nn
                    s = sigma_h(P, nn)
                    hi = np.maximum(.04, 4*s)
                    bad = (h >= hi) | (h < -np.maximum(.06, 4*s))
                    g = np.floor(np.c_[(P-cc)@e1, (P-cc)@e2]/.10).astype(int)
                    if bad.any():
                        keys, counts = np.unique(g[bad], axis=0, return_counts=True)
                        hits = {tuple(k) for k, cnt in zip(keys, counts) if cnt >= min_pts}
                    else:
                        hits = set()
                else:
                    hits, _ = cell_hits(P, nn, cc, e1, e2, .04, -.06, min_pts)
                out[label] = hits
            if rule == 'R4':
                confirmed = {k: out[k] & prev[rule][i] for i, k in enumerate(('floor', 'wheel'))}
                prev[rule] = (out['floor'], out['wheel'])
                out = confirmed
            cum_false[rule] |= out['floor']
            cum_wheel[rule] |= out['wheel']
            row[rule] = dict(false_floor_cells=len(out['floor']), wheel_cells=len(out['wheel']))
        per.append(row)
    floor_cells = len({tuple(k) for k in np.floor(np.c_[
        (np.vstack([pts(r, rows, cs) for r in raws for cs in FLOOR_COLS])-fixed_c)@e1,
        (np.vstack([pts(r, rows, cs) for r in raws for cs in FLOOR_COLS])-fixed_c)@e2]/.10).astype(int)})
    summary = dict(frames=len(per), floor_grid_cells_total=floor_cells,
                   cumulative={r: dict(false_floor_cells=len(cum_false[r]), wheel_cells_detected=len(cum_wheel[r]))
                               for r in rules},
                   median_per_frame={r: dict(false_floor=float(np.median([p[r]['false_floor_cells'] for p in per])),
                                             wheel=float(np.median([p[r]['wheel_cells'] for p in per])))
                                     for r in rules},
                   per_frame=per)
    (OUT/'E3e_地面噪声修正验证.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_frame'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

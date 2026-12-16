"""E3c：真实 D435i 地面噪声在 S1.3 分层网格规则下会产生多少“虚假占用”。

S1.3 space.Layers.observe：格内任何一个点满足 0.04 ≤ h ≤ 1.83 或 h < −0.06 即记占用，
且占用只在受控移除复查时才清除；|h| < 0.025 才算地面回波。合成渲染为 1 毫米量化，
不会触发这些阈值。这里用相机静止、只拍到平整地砖的区域（避开两把椅子），
先稳健拟合地面，再按同样阈值和 10 厘米网格统计。只读原始文件。
"""
import json
import cv2
import numpy as np
from 共用 import ROOT, OUT

SRC = ROOT/'Main_Control/spatial_check/results/depth_quality_20261113T033350390165Z'
META = json.loads((SRC/'result.json').read_bytes())
K = META['intrinsics']


def backproject(raw, rows, cols):
    v, u = np.mgrid[rows, cols]
    z = raw[rows, cols].astype(float)*META['scale_m']
    ok = z > 0
    x = (u-K['cx'])/K['fx']*z
    y = (v-K['cy'])/K['fy']*z
    return np.c_[x[ok], y[ok], z[ok]]


def ransac_plane(P, iters=400, tol=.02, seed=7):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b-a, c-a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P-a)@n) < tol
        if best is None or inl.sum() > best[0].sum():
            best = (inl, n, a)
    inl = best[0]
    Q = P[inl]
    c = Q.mean(axis=0)
    _, _, vt = np.linalg.svd(Q-c, full_matrices=False)
    n = vt[2]
    if n[1] > 0:          # 让法向朝上（相机 y 轴向下）
        n = -n
    return n, c


def main():
    # 地面区域：第 380–479 行，避开两把椅子所在列
    rows = slice(380, 480)
    regions = [slice(0, 95), slice(265, 360), slice(530, 640)]
    per_frame, cells_any = [], {}
    for phase in META['phases']:
        for i, f in enumerate(phase['frames']):
            if f['depthMetadata']['actual_exposure'] != 130:
                continue
            raw = cv2.imread(str(SRC/'verified'/f"{phase['name']}_{i:03d}_depth.png"), cv2.IMREAD_UNCHANGED)
            P = np.vstack([backproject(raw, rows, cs) for cs in regions])
            n, c = ransac_plane(P)
            h = (P-c)@n
            # 地面内坐标（10 厘米网格）
            e1 = np.cross(n, [1., 0, 0]); e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            g = np.floor(np.c_[(P-c)@e1, (P-c)@e2]/.10).astype(int)
            solid = (h >= .04) | (h < -.06)
            ground = np.abs(h) < .025
            key = f"{phase['name']}_{i:03d}"
            cells = {tuple(v) for v in g}
            occ = {tuple(v) for v in g[solid]}
            per_frame.append(dict(frame=key, points=int(len(P)), h_sd_mm=round(1000*float(h.std()), 1),
                                  h_mad_mm=round(1000*1.4826*float(np.median(np.abs(h))), 1),
                                  frac_solid=round(float(solid.mean()), 4), frac_ground=round(float(ground.mean()), 4),
                                  grid_cells=len(cells), occupied_cells=len(occ)))
            for cell in cells:
                cells_any.setdefault(cell, False)
            for cell in occ:
                cells_any[cell] = True
    total = len(cells_any)
    acc = sum(cells_any.values())
    out = dict(note='相机静止、地面平整、无障碍；任何占用都是噪声造成的虚假占用',
               frames=len(per_frame), floor_distance_m='约 1.5–2.5',
               median_frac_points_solid=float(np.median([p['frac_solid'] for p in per_frame])),
               median_occupied_cells_per_frame=float(np.median([p['occupied_cells'] for p in per_frame])),
               median_grid_cells_per_frame=float(np.median([p['grid_cells'] for p in per_frame])),
               cumulative_occupied_cells=f'{acc}/{total}', per_frame=per_frame)
    (OUT/'E3c_真实地面虚假占用.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps({k: v for k, v in out.items() if k != 'per_frame'}, ensure_ascii=False, indent=1))
    print(json.dumps(per_frame[:4], ensure_ascii=False))


if __name__ == '__main__':
    main()

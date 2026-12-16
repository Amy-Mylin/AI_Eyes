"""E3：真实 D435i（开投射器、相机静止）对白墙的深度帧间波动。

数据：Main_Control/spatial_check/results/depth_quality_20261113T033350390165Z/verified/
两档功率各 15 帧，约 0.4 秒一帧，曝光稳定后（original 第 5 帧起、higher 全部）才计入。
相机静止，所以“同一墙面距离的帧间变化”真值为 0。这里把它与慢走时每帧真实前进量对比，
并直接调用 S1.3 depth_motion 的 _surface/displacement 规则，看它在真实噪声下给出的区间。
只读原始文件，不写回原目录。
"""
import json
from pathlib import Path
import cv2
import numpy as np
from 共用 import ROOT, OUT
from corridor import depth_motion as DM

SRC = ROOT/'Main_Control/spatial_check/results/depth_quality_20261113T033350390165Z'
META = json.loads((SRC/'result.json').read_bytes())
K = META['intrinsics']
SCALE = META['scale_m']


def load(name):
    raw = cv2.imread(str(SRC/'verified'/name), cv2.IMREAD_UNCHANGED)
    assert raw is not None and raw.dtype == np.uint16 and raw.shape == (480, 640), name
    return raw


def frames():
    out = []
    for phase in META['phases']:
        for i, f in enumerate(phase['frames']):
            if f['depthMetadata']['actual_exposure'] != 130:
                continue
            out.append(dict(phase=phase['name'], index=i, t=f['sdkDepthMs']/1000.,
                            raw=load(f"{phase['name']}_{i:03d}_depth.png")))
    return out


def wall_mask(raw):
    """白墙在图像上部、两把椅子之上；取第 20–200 行、第 40–540 列（不含右侧门洞）。"""
    m = np.zeros(raw.shape, bool)
    m[20:200, 40:540] = True
    return m & (raw > 0)


def points(raw, mask):
    v, u = np.nonzero(mask)
    z = raw[v, u]*SCALE
    x = (u-K['cx'])/K['fx']*z
    y = (v-K['cy'])/K['fy']*z
    return x, y, z


def main():
    fs = frames()
    rows = []
    stacks = {}
    for f in fs:
        raw = f['raw']
        mask = wall_mask(raw)
        x, y, z = points(raw, mask)
        # 平面拟合：z = a x + b y + c，用于去掉墙面与相机不正对的倾斜，留下空间噪声。
        A = np.c_[x, y, np.ones_like(x)]
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        resid = z-A@coef
        keep = np.abs(resid) < 4*np.median(np.abs(resid))/0.6745
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        resid = z-A@coef
        # 与 depth_motion 相同口径：把墙当“端面”，range 为距离值，across 取横向，height 取竖直。
        surf = DM._surface(z, x, -y, 1.)
        rows.append(dict(phase=f['phase'], index=f['index'], t=f['t'], valid_fraction=float(mask.sum()/(180*500)),
                         wall_pixels=int(mask.sum()), median_z=float(np.median(z)),
                         plane_center_z=float(coef[2]),
                         spatial_mad_m=float(1.4826*np.median(np.abs(resid-np.median(resid)))),
                         surface_ok=surf is not None,
                         surface_range=None if surf is None else surf['range_m'],
                         surface_parts=None if surf is None else surf['parts']))
        stacks.setdefault(f['phase'], []).append(np.where(mask, raw.astype(float)*SCALE, np.nan))
    # 相邻帧对照：静止相机，真实位移 0。
    pairs = []
    for a, b in zip(rows, rows[1:]):
        if a['phase'] != b['phase']:
            continue
        pair = dict(phase=a['phase'], dt=b['t']-a['t'], d_median_mm=1000*(b['median_z']-a['median_z']),
                    d_plane_mm=1000*(b['plane_center_z']-a['plane_center_z']))
        if a['surface_ok'] and b['surface_ok']:
            p = dict(range_m=a['surface_range'], parts=a['surface_parts'], span=[-1., 1.])
            q = dict(range_m=b['surface_range'], parts=b['surface_parts'], span=[-1., 1.])
            obs = DM.displacement(dict(end=p), dict(end=q), (0., 0.), 0.07)
            pair['depth_motion_z_interval_mm'] = [1000*v for v in obs['z']]
            pair['d_surface_mm'] = 1000*(a['surface_range']-b['surface_range'])
        pairs.append(pair)
    temporal = {}
    for phase, st in stacks.items():
        arr = np.stack(st)
        good = np.isfinite(arr).all(axis=0)
        sd = np.nanstd(arr[:, good], axis=0)
        temporal[phase] = dict(pixels_valid_all_frames=int(good.sum()),
                               per_pixel_temporal_sd_mm_median=float(1000*np.median(sd)),
                               per_pixel_temporal_sd_mm_p90=float(1000*np.quantile(sd, .9)),
                               mean_depth_m=float(np.nanmean(arr[:, good])))
    dm = np.array([p['d_median_mm'] for p in pairs])
    dp = np.array([p['d_plane_mm'] for p in pairs])
    ds = np.array([p['d_surface_mm'] for p in pairs if 'd_surface_mm' in p])
    zc = float(np.median([r['median_z'] for r in rows]))
    # 理论单像素噪声（Intel 公式）：RMS = z^2 * subpixel / (f * baseline)
    theory = {f'{z_:.1f}m': 1000*z_**2*0.08/(K['fx']*0.05) for z_ in (zc, 4.0, 6.8)}
    slow = {'0.20m/s@15fps': 1000*.2/15, '0.20m/s@30fps': 1000*.2/30, '0.35m/s@15fps': 1000*.35/15,
            '0.69m/s@15fps': 1000*.6875/15}
    summary = dict(source=str(SRC.relative_to(ROOT)), intrinsics=K, frames=len(rows), wall_distance_m=zc,
                   wall_pixels_median=int(np.median([r['wall_pixels'] for r in rows])),
                   wall_valid_fraction_median=float(np.median([r['wall_pixels'] for r in rows])/(180*500)),
                   spatial_mad_mm_median=1000*float(np.median([r['spatial_mad_m'] for r in rows])),
                   surface_accepted=f"{sum(r['surface_ok'] for r in rows)}/{len(rows)}",
                   frame_to_frame_median_shift_mm=dict(sd=float(dm.std()), max_abs=float(np.abs(dm).max())),
                   frame_to_frame_plane_shift_mm=dict(sd=float(dp.std()), max_abs=float(np.abs(dp).max())),
                   frame_to_frame_surface_rule_mm=(dict(n=len(ds), sd=float(ds.std()), max_abs=float(np.abs(ds).max()))
                                                   if len(ds) else None),
                   temporal=temporal, theory_single_pixel_rms_mm=theory, true_forward_per_frame_mm=slow,
                   rows=rows, pairs=pairs)
    (OUT/'E3_真实深度帧间波动.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')
    brief = {k: v for k, v in summary.items() if k not in ('rows', 'pairs', 'intrinsics')}
    print(json.dumps(brief, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

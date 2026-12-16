"""E3d：把真实 D435i 静止帧直接送入 S1.3 的 space.Layers（原实现，未替换观测规则）。

相机静止、地面平整，场景中真实障碍只有两把椅子和约 3 米处的白墙。
位姿由地面稳健拟合得到（重力向上 = 地面法向；前向 = 光轴在地面上的投影），每帧相同。
统计：椅子前方只有平整地砖的区域内，被原实现记为占用 / 地面有据的格数随帧变化。
这证明的是“原阈值遇到真实噪声会怎样”，不代表佩戴走廊的实际误停率。只读原始文件。
"""
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from 共用 import ROOT, OUT, L, Layers, CTX
from E3c_真实地面虚假占用 import backproject, ransac_plane, META, K, SRC

plt.rcParams['font.family'] = 'Microsoft YaHei'


def floor_pose(raws):
    rows = slice(380, 480)
    regions = [slice(0, 95), slice(265, 360), slice(530, 640)]
    P = np.vstack([backproject(r, rows, cs) for r in raws[:5] for cs in regions])
    n, c = ransac_plane(P)
    z = np.array([0., 0., 1.])-n*n[2]
    z /= np.linalg.norm(z)
    x = np.cross(n, z)
    R = np.stack([x, n, z])
    u, _, vt = np.linalg.svd(R)
    R = u@vt
    pose = np.eye(4)
    pose[:3, :3] = R
    pose[:3, 3] = [0., float(-n@c), 0.]
    return pose, float(-n@c), float(np.degrees(np.arcsin(abs(n[2]))))


def main():
    names = []
    for phase in META['phases']:
        for i, f in enumerate(phase['frames']):
            if f['depthMetadata']['actual_exposure'] == 130:
                names.append(f"{phase['name']}_{i:03d}")
    raws = [cv2.imread(str(SRC/'verified'/(n+'_depth.png')), cv2.IMREAD_UNCHANGED) for n in names]
    pose, height, pitch = floor_pose(raws)
    k = dict(K)
    k['coefficients'] = [0.]*5
    CTX.update(motion=None, variant=None)
    m = Layers((-1.5, 1.5), L)
    rows = []
    snaps = {}
    for i, (n, raw) in enumerate(zip(names, raws)):
        t = 1.+i*.4
        m.observe(raw, k, META['scale_m'], pose, i+1, t)
        m.evaluate(t+.02, 100.)
        occ = m.occupied.any(axis=-1)
        ground = np.isfinite(m.when[:, :, 0])
        # 纯地砖区：x 在 −1.2…1.2、沿地面距离 0.6…1.5 米（椅子底座约在 1.7 米以外，墙约 3 米）
        floor_zone = (np.abs(m.x) <= 1.2) & (m.z >= .6) & (m.z <= 1.5)
        seen_zone = floor_zone & (ground | occ)
        rows.append(dict(frame=n, zone_cells=int(floor_zone.sum()), zone_seen=int(seen_zone.sum()),
                         zone_occupied=int((occ & floor_zone).sum()),
                         zone_ground_evidence=int((ground & floor_zone & ~occ).sum()),
                         occupied_total=int(occ.sum())))
        if i in (0, len(raws)-1):
            snaps[i] = (occ.copy(), ground.copy())
    # 干净对照：只保留 E3c 的纯地砖像素（第 380–479 行、避开椅子的三段列），其余置为无效。
    # 输入里只剩平整地面，原实现记出的任何占用格都必然是噪声造成的。
    keep = np.zeros((480, 640), bool)
    for cs in (slice(0, 95), slice(265, 360), slice(530, 640)):
        keep[380:480, cs] = True
    clean = Layers((-1.5, 1.5), L)
    floor_only = []
    for i, (n, raw) in enumerate(zip(names, raws)):
        t = 1.+i*.4
        clean.observe(np.where(keep, raw, 0).astype(np.uint16), k, META['scale_m'], pose, i+1, t)
        clean.evaluate(t+.02, 100.)
        occ = clean.occupied.any(axis=-1)
        ground = np.isfinite(clean.when[:, :, 0])
        touched = occ | ground | (clean.count > 0)
        floor_only.append(dict(frame=n, occupied_cells=int(occ.sum()), ground_cells=int((ground & ~occ).sum()),
                               touched_cells=int(touched.sum())))
    out = dict(camera_height_m=round(height, 3), camera_pitch_deg=round(pitch, 1), frames=len(rows), rows=rows,
               floor_only=floor_only,
               floor_only_note='只输入纯地砖像素；occupied_cells 全部为噪声造成的虚假占用')
    print('floor_only first/last', floor_only[0], floor_only[-1])
    (OUT/'E3d_真实深度送入原网格.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(dict(camera_height_m=out['camera_height_m'], camera_pitch_deg=out['camera_pitch_deg']),
                     ensure_ascii=False))
    for r in rows[:3]+rows[-3:]:
        print(r)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    ir = cv2.imread(str(SRC/'verified'/(names[0]+'_ir1.png')), cv2.IMREAD_UNCHANGED)
    axes[0].imshow(ir, cmap='gray')
    axes[0].set_title('左红外（相机静止）')
    axes[0].axis('off')
    for ax, (i, (occ, ground)), title in zip(axes[1:], sorted(snaps.items()),
                                             ('第 1 帧后', f'第 {len(raws)} 帧后（约 {0.4*(len(raws)-1):.0f} 秒）')):
        img = np.zeros(occ.shape+(3,))
        img[ground & ~occ] = (1, 1, 1)
        img[occ] = (1, .15, .1)
        ax.imshow(img, origin='lower', extent=[-2, 2, -.6, 10.4], aspect='auto')
        ax.add_patch(plt.Rectangle((-1.2, .6), 2.4, .9, fill=False, ec='cyan', lw=1.5))
        ax.set_xlim(-2, 2)
        ax.set_ylim(0, 4)
        ax.set_xlabel('横向 x（m）')
        ax.set_ylabel('沿地面前向 z（m）')
        ax.set_title(f'S1.3 原网格：{title}\n红=记为占用，白=地面有据，青框=只有平整地砖')
    fig.suptitle(f'图 3  真实 D435i 静止帧送入 S1.3 网格（镜头高约 {height:.2f} m）', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(OUT/'图3_真实深度原网格.png', dpi=100)


if __name__ == '__main__':
    main()

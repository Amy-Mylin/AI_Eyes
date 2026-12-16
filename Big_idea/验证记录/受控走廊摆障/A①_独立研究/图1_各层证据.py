"""图 1：同一条 C02 轨迹走完后，各高度层“曾获自由证据”的网格（俯视）。
读取 E1 保存的 ever_free。白色=曾被证明为空，黑色=从未被证明，灰色=走廊墙外。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from 共用 import OUT

plt.rcParams['font.family'] = 'Microsoft YaHei'
CONDS = [('A_M6.8_S6.8', '尽头墙 6.8 m（原试验）'), ('C_M6.8_S16.8', '尽头墙 16.8 m，8 m 量程'),
         ('E_M6.8_S16.8_远回波20m', '16.8 m，远回波可用到 20 m'), ('G_M6.8_S16.8_无回波3m内无物', '16.8 m，无回波按 3 m 内无物')]
LAYERS = [(0, '地面'), (8, '躯干 0.90 m'), (12, '躯干 1.38 m'), (14, '头部 1.62 m'), (16, '头部 1.80 m')]

fig, axes = plt.subplots(len(CONDS), len(LAYERS), figsize=(13, 15), sharex=True, sharey=True)
for i, (name, title) in enumerate(CONDS):
    d = np.load(OUT/f'E1_{name}_ever_free.npz')
    ever, inside, x, z = d['ever'], d['inside'], d['x'], d['z']
    for j, (layer, lname) in enumerate(LAYERS):
        img = np.where(inside, ever[:, :, layer].astype(float), .5)
        ax = axes[i, j]
        ax.imshow(img, origin='lower', cmap='gray', vmin=0, vmax=1, aspect='auto',
                  extent=[x.min()-.05, x.max()+.05, z.min()-.05, z.max()+.05])
        ax.add_patch(plt.Rectangle((-.80, 2.2+2.2), .84, .66, fill=False, ec='red', lw=1.2))
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-.6, 10.4)
        if i == 0:
            ax.set_title(lname, fontsize=11)
        if j == 0:
            ax.set_ylabel(title+'\n沿廊距离 z（m，起点=0）', fontsize=9)
        if i == len(CONDS)-1:
            ax.set_xlabel('横向 x（m）')
        frac = ever[:, :, layer][inside & (z > 2.5) & (z < 9)].mean()
        ax.text(-1.5, 9.8, f'前方 2.5–9 m 已证 {frac:.0%}', color='yellow', fontsize=8,
                bbox=dict(fc='black', alpha=.6, lw=0))
fig.suptitle('图 1  C02 绕行走完后各层“曾获自由证据”的网格（白=证明为空，黑=从未证明；红框=纸箱）', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, .97])
fig.savefig(OUT/'图1_各层证据.png', dpi=110)
print('saved')

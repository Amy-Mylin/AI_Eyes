"""图 2：第 54 帧（4.533 秒，原条件首次提议绕行）时，各层“当时有效”的自由证据。
与图 1 的累计证据不同，这里是决策实际使用的状态：无回波像素会撤销旧证据。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from 共用 import OUT

plt.rcParams['font.family'] = 'Microsoft YaHei'
CONDS = [('A_M6.8_S6.8', '尽头墙 6.8 m'), ('C_M6.8_S16.8', '16.8 m，原规则（8 m 量程）'),
         ('H_M6.8_S16.8_无回波不撤证', '16.8 m，无回波不撤旧证'), ('E_M6.8_S16.8_远回波20m', '16.8 m，远回波到 20 m')]
LAYERS = [(0, '地面'), (10, '躯干 1.14 m'), (14, '头部 1.62 m'), (16, '头部 1.80 m')]

fig, axes = plt.subplots(len(LAYERS), len(CONDS), figsize=(13, 13), sharex=True, sharey=True)
for j, (name, title) in enumerate(CONDS):
    d = np.load(OUT/f'E1_{name}_seq54.npz')
    valid, block, inside, x, z, px = d['valid'], d['block'], d['inside'], d['x'], d['z'], d['pivot']
    for i, (layer, lname) in enumerate(LAYERS):
        img = np.zeros(valid.shape[:2]+(3,))
        img[valid[:, :, layer]] = (1, 1, 1)
        img[block[:, :, layer]] = (1, .2, .1)
        img[~inside] = (.5, .5, .5)
        ax = axes[i, j]
        ax.imshow(img, origin='lower', aspect='auto', extent=[-2, 2, -.6, 10.4])
        ax.add_patch(plt.Rectangle((-.80, 4.4), .84, .66, fill=False, ec='red', lw=1.2))
        cz = float(px[1])+2.2          # 世界坐标 z 换算到走廊坐标（起点为 0）
        cx = float(px[0])
        ax.add_patch(plt.Rectangle((cx-.405, cz-.405), .81, .81, fill=False, ec='deepskyblue', lw=1.2))
        ax.annotate('', xy=(cx, cz+.9), xytext=(cx, cz), arrowprops=dict(arrowstyle='->', color='deepskyblue'))
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(1.0, 8.5)
        if i == 0:
            ax.set_title(title, fontsize=10)
        if j == 0:
            ax.set_ylabel(lname+'\n沿廊 z（m）')
        if i == len(LAYERS)-1:
            ax.set_xlabel('横向 x（m）')
        ahead = inside & (z > cz) & (z < cz+2.5)
        frac = valid[:, :, layer][ahead].mean()
        ax.text(-1.55, 8.1, f'身前 2.5 m 内有效 {frac:.0%}', color='yellow', fontsize=8,
                bbox=dict(fc='black', alpha=.6, lw=0))
fig.suptitle('图 2  第 54 帧决策时各层“当时有效”的自由证据（白=有效，黑=缺证，红=占用；蓝框=人体，箭头=0.9 m 停步预算）',
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, .96])
fig.savefig(OUT/'图2_决策时证据.png', dpi=105)
print('saved')

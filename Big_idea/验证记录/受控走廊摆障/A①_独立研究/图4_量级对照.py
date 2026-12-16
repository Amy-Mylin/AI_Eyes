"""图 4：逐帧速度下界依赖的量级对照（对数坐标）。数据来自 E3、E3f、E4 输出与 S1.3 参数。"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from 共用 import OUT

plt.rcParams['font.family'] = 'Microsoft YaHei'
e3 = json.loads((OUT/'E3_分区帧间波动.json').read_text(encoding='utf8'))
e4 = json.loads((OUT/'E4_真实VIO与IMU.json').read_text(encoding='utf8'))
items = [
    ('真实前进：0.20 m/s，30 帧/秒', 1000*.2/30, '#4c72b0'),
    ('真实前进：0.20 m/s，15 帧/秒', 1000*.2/15, '#4c72b0'),
    ('真实前进：0.35 m/s，15 帧/秒', 1000*.35/15, '#4c72b0'),
    ('真实前进：0.69 m/s，15 帧/秒', 1000*.6875/15, '#4c72b0'),
    ('C① 注入的端墙共同偏差', 3, '#999999'),
    ('实测 D435i 地面 1.7 m 帧间整体波动 σ', e3['higher']['地面(400-470行,100-540列)']['frame_shift_sd_mm'], '#dd8452'),
    ('实测 D435i 椅背 1.9 m 帧间整体波动 σ', e3['higher']['左椅背(250-320行,165-215列)']['frame_shift_sd_mm'], '#dd8452'),
    ('实测 D435i 日照白墙 3 m 帧间整体波动 σ', e3['higher']['白墙(20-200行,40-540列)']['frame_shift_sd_mm'], '#dd8452'),
    ('S1.3 相邻两帧位姿误差上界', 70, '#c44e52'),
    ('实测 OpenVINS 去趋势残差 P95', e4['walk_detrended_resid_mm']['p95'], '#55a868'),
    ('实测 OpenVINS 去趋势残差 P50', e4['walk_detrended_resid_mm']['p50'], '#55a868'),
]
fig, ax = plt.subplots(figsize=(11, 6))
for i, (label, v, color) in enumerate(items):
    ax.barh(i, v, color=color)
    ax.text(v*1.08, i, f'{v:.1f} mm', va='center', fontsize=9)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([x[0] for x in items], fontsize=9)
ax.set_xscale('log')
ax.set_xlim(.3, 300)
ax.invert_yaxis()
ax.set_xlabel('毫米（对数坐标）')
ax.set_title('图 4  逐帧深度差求速度下界：信号（蓝）远小于真实传感器波动（橙）；VIO 短时相对误差（绿）远小于 S1.3 假设（红）', fontsize=10)
ax.grid(axis='x', which='both', alpha=.3)
fig.tight_layout()
fig.savefig(OUT/'图4_量级对照.png', dpi=110)
print('saved')

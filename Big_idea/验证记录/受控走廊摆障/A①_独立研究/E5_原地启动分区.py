"""E5：原地启动缺证到底缺在哪里，以及哪种起步判据能在“不把未知当空、不让人盲走”的前提下完成。

复用 B① 的 cases.Run 与 S1.3 checks_s11.cold() 的 19 个模拟视角（空走廊、站在原点，低头到 55° 再上看、左右看），
候选为本目录 S1.3 快照。渲染不含佩戴者自身遮挡（与 B① 相同的限制）。
把 S1.3 停步检查（静止时正向 ±45°、停步预算 0.8975 米、方形身体半宽 0.405 米）经过的格分成：
  身体：中心落在真实身体外廓（半宽 0.30、前后各 0.17 米）内 —— 佩戴者本人正占据；
  身后：中心在支点之后（z<−0.17）—— 向前起步不会进入；
  侧边：与身体同一纵向范围、但在身体外廓之外的格 —— 只在横移时进入；
  前沿：其余，即起步后身体前缘新扫到的格。
再分别统计各层缺证。另算两种起步判据：
  P_A：只要求“前沿”格，方向范围保持 ±45°；
  P_B：只要求“前沿”格，且限定从静止起步 1.15 秒内可达距离（按起步加速度 1.0 米/秒²，约 0.66 米）、方向 ±20°（佩戴者已确认走廊正向）。
"""
import json
import math
import numpy as np
from 共用 import OUT, L, R, SpatialEngine, CTX
import cases

VIEWS = [(0, p) for p in (14, 10, 20, 30, 40, 50, 55, 50, 40, 30, 20, 14, 14)] + \
        [(0, -10), (40, -10), (-40, -10), (40, 25), (-40, 25), (0, 14)]
BODY_HALF_X, BODY_HALF_Z = .30, .17


def swept(space, start, angles, length):
    cells = set()
    for a in angles:
        end = (start[0]+length*math.sin(a), start[1]+length*math.cos(a))
        SpatialEngine.sweep(start, end, np.where(space.states == '受阻', '未知', space.states),
                            space.grid, R, R, cells)
    return cells


def classify(space, cells, x0, z0):
    out = {'身体': set(), '身后': set(), '侧边': set(), '前沿': set()}
    for r, c in cells:
        cx, cz = space.x[r, c]-x0, space.z[r, c]-z0
        if abs(cx) <= BODY_HALF_X and abs(cz) <= BODY_HALF_Z:
            out['身体'].add((r, c))
        elif cz < -BODY_HALF_Z:
            out['身后'].add((r, c))
        elif abs(cz) <= BODY_HALF_Z:
            out['侧边'].add((r, c))
        else:
            out['前沿'].add((r, c))
    return out


def unknown_by_band(space, cells, now):
    if not cells:
        return dict(cells=0)
    r, c = np.array(sorted(cells)).T
    expired = ~(space.expiry[r, c] > now)
    res = dict(cells=len(cells))
    for name, band in space.bands.items():
        res[name] = int(expired[:, band].any(axis=1).sum())
    res['任一层'] = int(expired.any(axis=1).sum())
    return res


def main():
    CTX.update(motion=None, variant=None)
    case = cases.Run('cold', ())
    history = []
    for yaw, pitch in VIEWS:
        row = case.step(pitch=pitch, yaw=yaw)
        history.append(dict(seq=row['seq'], yaw=yaw, pitch=pitch, status=row['status'], reason=row.get('reason')))
    m = case.agent.space
    now = case.rows[-1]['now']
    x0, z0 = case.rows[-1]['center']
    budget = case.rows[-1]['stop_budget_m']
    s13 = swept(m, (x0, z0), np.radians(np.linspace(-45, 45, 19)), budget)
    parts = classify(m, s13, x0, z0)
    result = dict(views=history, center=[x0, z0], stop_budget_m=budget,
                  S13_停步检查经过格=unknown_by_band(m, s13, now),
                  按区域={k: unknown_by_band(m, v, now) for k, v in parts.items()})
    pa = parts['前沿']
    reach = .5*1.0*1.15**2
    pb = classify(m, swept(m, (x0, z0), np.radians(np.linspace(-20, 20, 9)), reach), x0, z0)['前沿']
    result['P_A_前沿_±45°_预算长度'] = unknown_by_band(m, pa, now)
    result['P_B_前沿_±20°_静止起步可达'] = dict(unknown_by_band(m, pb, now), reach_m=round(reach, 3))
    # 前沿中仍缺证的格具体在哪里（相对支点），便于判断是否是真实视野问题
    r_, c_ = (np.array(sorted(pa)).T if pa else ([], []))
    miss = [(round(float(m.x[r, c]-x0), 2), round(float(m.z[r, c]-z0), 2),
             [name for name, band in m.bands.items() if not (m.expiry[r, c, band] > now).all()])
            for r, c in zip(r_, c_) if not (m.expiry[r, c] > now).all()]
    result['P_A_前沿缺证格位置'] = miss[:40]
    (OUT/'E5_原地启动分区.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('views', 'P_A_前沿缺证格位置')},
                     ensure_ascii=False, indent=1))
    print('前沿缺证格（相对支点 x,z,缺的层）', miss[:20])
    print('末帧', history[-1])


if __name__ == '__main__':
    main()

"""E1：同一条 C02 绕行轨迹，把尽头墙 6.8 → 16.8 米造成的 151/151 拒绝拆成两部分。

M = 深度运动检查（depth_motion）看到的尽头墙位置；S = 分层空间地图看到的尽头墙位置。
A  M6.8 /S6.8   原条件
B  M16.8/S16.8  C① 远端试验原条件
C  M6.8 /S16.8  只让空间观测变远（运动依据保持有尽头墙）
D  M16.8/S6.8   只让运动依据失去尽头墙（空间地图保持原样）
E  M6.8 /S16.8，空间允许 8–20 米的远回波证明自由射线（渲染量程放到 20 米）
F  M16.8/S16.8，同 E 的空间处理
G  M6.8 /S16.8，无回波像素视为“3 米内无物体”（仅非地面层；地面仍要实际回波）
H  M6.8 /S16.8，8 米量程不变，但无回波像素不撤销旧自由证据（只在有效回波落在格前才撤销）
I  M16.8/S16.8，同 H 的空间处理（确认运动因素是否仍单独致败）
其余参数、人体半径、停步预算、期限全部沿用 S1.3。所有放行均为离线决策，不是行走许可。
每个条件在第 54 帧（4.533 秒，原条件首次提议绕行）另存当时各层证据，用于图 2。
"""
import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from 共用 import (CTX, OUT, BOX, schedule, track, at, hall, corridor_agent, compact, step, SNAP_SHA)

CONDITIONS = {
    'A_M6.8_S6.8': dict(m=6.8, s=6.8),
    'B_M16.8_S16.8': dict(m=16.8, s=16.8),
    'C_M6.8_S16.8': dict(m=6.8, s=16.8),
    'D_M16.8_S6.8': dict(m=16.8, s=6.8),
    'E_M6.8_S16.8_远回波20m': dict(m=6.8, s=16.8, far=20., variant=dict(free_max=20.)),
    'F_M16.8_S16.8_远回波20m': dict(m=16.8, s=16.8, far=20., variant=dict(free_max=20.)),
    'G_M6.8_S16.8_无回波3m内无物': dict(m=6.8, s=16.8, variant=dict(negative_range=3.0, negative_min_height=0.0)),
    'H_M6.8_S16.8_无回波不撤证': dict(m=6.8, s=16.8, variant=dict(invalid_keeps=True)),
    'I_M16.8_S16.8_无回波不撤证': dict(m=16.8, s=16.8, variant=dict(invalid_keeps=True)),
}
SNAPSHOT_SEQ = 54


def run(name):
    cfg = CONDITIONS[name]
    tr = track('C02_right')
    agent = corridor_agent()
    rows = []
    for seq, t in schedule('15', 13.2):
        x, z = at(tr, t)
        raw_s, pose = hall((BOX,), x, z, end=cfg['s'], far=cfg.get('far', 8.))
        raw_m = None
        if cfg['m'] != cfg['s'] or cfg.get('far', 8.) != 8.:
            raw_m, _ = hall((BOX,), x, z, end=cfg['m'], far=8.)
        CTX.update(motion=raw_m, variant=cfg.get('variant'))
        r = step(agent, seq, t, raw_s, pose, t >= 4.2)
        if seq == SNAPSHOT_SEQ and agent.space is not None:
            sp = agent.space
            np.savez_compressed(OUT/f'E1_{name}_seq{seq}.npz', valid=(sp.expiry > sp.now), block=sp.occupied,
                                inside=sp.inside, x=sp.x, z=sp.z, heights=sp.heights,
                                pivot=np.array([x, z]), t=t, status=r['status'])
        if t >= 4.2:
            row = compact(agent, r)
            row['truth'] = [round(x, 4), round(z, 4)]
            rows.append(row)
    CTX.update(motion=None, variant=None)
    bad = [r for r in rows if r['status'] != '可通行']
    runs = []
    for i, r in enumerate(rows):
        if r['status'] != '可通行':
            if i == 0 or rows[i-1]['status'] == '可通行':
                runs.append(dict(first=r['seq'], t=r['t'], reason=r['reason']))
            runs[-1]['last'] = r['seq']
    wide = sum(1 for r in bad if r['checked_deg'] and r['checked_deg'][1]-r['checked_deg'][0] >= 179)
    stop_fail = [r for r in bad if r.get('stop_detail')]
    agg = Counter()
    for r in stop_fail:
        d = r['stop_detail']
        agg['停步扫掠失败帧'] += 1
        agg['其中触墙'] += d.get('wall_blocked', 0) > 0
        agg['其中触箱'] += d.get('box_blocked', 0) > 0
        for band in ('地面', '小腿', '躯干', '头部'):
            agg['其中含缺证_'+band] += d.get('缺证_'+band, 0) > 0
    side_fail = Counter()
    for r in bad:
        for k, v in (r.get('sides') or {}).items():
            side_fail[f"{k}:{v['status']}:{v['reason']}"] += 1
    space = agent.space
    ever = getattr(space, 'ever_free', None)
    summary = dict(condition=name, config=cfg, frames=len(rows), rejected=len(bad),
                   status=Counter(r['status'] for r in rows), reasons=Counter(r['reason'] for r in bad),
                   runs=runs, joins=[r['seq'] for r in rows if r['rejoined']],
                   end_matched=sum(r['end_matched'] for r in rows),
                   depth_complete=sum(bool(r['depth_complete']) for r in rows),
                   rejected_with_full_lateral_check=wide, stop_failures=dict(agg), side_failures=dict(side_fail),
                   speed_basis=Counter(r['basis'] for r in rows),
                   first_rejected=bad[0] if bad else None)
    if ever is not None:
        np.savez_compressed(OUT/f'E1_{name}_ever_free.npz', ever=ever, inside=space.inside,
                            x=space.x, z=space.z, heights=space.heights)
    with (OUT/f'E1_{name}.jsonl').open('w', encoding='utf8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=float)+'\n')
    return name, summary


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(CONDITIONS)
    result = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, s in pool.map(run, names):
            result[name] = s
            print(name, s['rejected'], '/', s['frames'], dict(s['reasons']), flush=True)
    (OUT/'E1_汇总.json').write_text(json.dumps(dict(snapshot=SNAP_SHA, conditions=result), ensure_ascii=False,
                                              indent=1, default=float), encoding='utf8')

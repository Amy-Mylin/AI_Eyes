"""主控 S1 离线复核。只读原 S1 输入与本地候选，只向标准输出写 JSON。

从 E:/AI_Eyes 运行，py -3.11 -B -X utf8 本文件路径。没有相机、音频、网络和实机入口。
结果是诊断记录，脚本正常结束只表示复算完成。
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path.cwd()
SOURCE = Path(__file__).resolve().parent.parent / 'S1'
sys.path.insert(0, str(ROOT / 'A_Eyes_Online/联网链路测试/受控走廊'))
import replay  # 只使用 B① 离线入口注册的本地模块路径
from corridor.decision import Corridor
from corridor.silent import SilentOutput
from cases import Run
from scenes import BOX, FULL, K, L, render


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variant(name, steps):
    """对相邻的原轨迹位置线性插值，逐个位置重新渲染原场景，不插值深度或判定。"""
    data = [json.loads(x) for x in (SOURCE / (name + '.jsonl')).read_bytes().splitlines()]
    points = []
    for row in data:
        mat = np.array(row['source']['pose'])
        points.append((mat[:3, 3] - L.pivot_forward * mat[:3, 2])[[0, 2]])
    agent, sink = Corridor(L, K, .001), SilentOutput('review')
    selected, conflicts, rejects, joins = [], [], [], []
    last = (len(points) - 1) * steps
    for j in range(last + 1):
        i, rem = divmod(j, steps)
        x, z = points[i] + (points[min(i + 1, len(points) - 1)] - points[i]) * (rem / steps)
        t = round(1 + j * .4 / steps, 8)
        raw, pose = render((BOX,), x, z)
        row = agent.consume(seq=j+1, t=t, now=t+.02, deadline=t+.5,
                            key=('review','sim-Z16',1), raw=raw, pose=pose, up=[0.,1.,0.],
                            confirmed=[0.,0.,1.], scene_until=45.,
                            digest=hashlib.sha256(raw.tobytes()).hexdigest(), active=j>=8*steps)
        events = sink.step(row)['events']
        if j < 8*steps:
            continue
        item = {k:row.get(k) for k in ('seq','now','status','reason','proposal','permission',
                'center','delta','stop_budget_m','wall_reserve_m','stable','along','passed','rejoined')}
        item['messages'] = [ev['data'].get('text','撤销') for ev in events]
        item['stop_end'] = row.get('stop',{}).get('end')
        if row['status'] != '可通行':
            rejects.append(j+1)
        if row['rejoined']:
            joins.append(j+1)
        # 只在合成 C06 已知的恒向斜行段做对照。同一帧、同一起点、同一停步预算、同一张地图。
        if name == 'C06_stop_margin' and j > 11*steps and 'delta' in row:
            dx, dz = row['delta']
            dist = math.hypot(dx, dz)
            if dist > 1e-8:
                start = row['center']
                end = [coord + row['stop_budget_m'] * d / dist for coord,d in zip(start,(dx,dz))]
                scan = agent.space.sweep(start, end)
                item['diagonal'] = scan
                item['outer_x_m'] = end[0] + row['radius_m']
                if row['status']=='可通行' and scan['status']!='已观测':
                    conflicts.append(j+1)
        if j == last or (name == 'C06_stop_margin' and t >= 6.2) or (
                name == 'C02_right' and (t >= 13.8 or row['rejoined'])):
            selected.append(item)
    return dict(scene=name, fps=steps*2.5, rejected=rejects, conflicts=conflicts,
                rejoined=joins, samples=selected)


def delayed():
    """沿用 C04 的全堵场景，始终只收到 queued，既不移开障碍，也不伪造起播。"""
    case = Run('review-delayed', (FULL,)).approach()
    rows = []
    for _ in range(6):
        r = case.step()
        rows.append(dict(seq=r['seq'], now=r['now'], status=r['status'],
                         proposal=r['proposal'], output=r['output']))
    return rows


def cold():
    """无箱、无后方走来历史，原地低头后抬头。角度仅供合成压力检查。"""
    case = Run('review-cold', ())
    results=[]
    for pitch in (14,10,20,30,40,50,55,50,40,30,20,14,14):
        r = case.step(pitch=pitch)
        results.append(dict(pitch=pitch, status=r['status'], reason=r['reason'], stop=r.get('stop')))
    return results


if __name__ == '__main__':
    manifest = json.loads((SOURCE / 'summary.json').read_bytes())
    for name, digest in manifest['evidence'].items():
        if sha(SOURCE/name) != digest:
            raise ValueError('原 S1 证据已变化 '+name)
    changed = [name for name, digest in manifest['code'].items()
               if not (ROOT/name).is_file() or sha(ROOT/name)!=digest]
    report = dict(synthetic_only=True, original_summary_sha=sha(SOURCE/'summary.json'),
                  changed_sources=changed,
                  variants=[variant(name, k) for name in ('C06_stop_margin','C02_right') for k in (1,6)],
                  delayed=delayed(), cold=cold())
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

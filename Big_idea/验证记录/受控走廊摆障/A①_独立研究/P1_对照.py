"""P1 与 S1.3 在同一合成输入上的对照。输入渲染、轨迹、场景期限与 C①/B① 相同；评分只在决策后使用真值。

X1 C02 15 帧/秒：尽头墙 6.8 / 16.8 米，空间规则 原样 / 远回波 20 米 / 无回波按 5 米内无物；代理 S1.3、P1(ω=0,10,20,30°/s)
X2 C06 15、30 帧/秒：必须及时停步。按 C① 独立墙界式计算真值外沿，放行而外沿 ≥ 1.5 米记为误放
X3 C① 缺帧转向（30、15 帧/秒，左右镜像，维持/突变/突变含偏差）：首帧与下一帧决策、真值外沿
X4 C① 平滑转向（0.2 秒内转 45°，完整/漏采，圆弧/同终点直线/同速直行）
X5 整帧深度共同偏移（逐帧独立正态，σ=14 毫米全幅 / σ=40 毫米仅尽头墙），量级取自 E3 实测
X6 VIO 式位姿误差：随机游走漂移 4 毫米/√秒 + 1 毫米白抖动（E4 量级），绝对误差仍在 S1.3 的 35 毫米内
所有“可通行”均为离线决策，不是行走许可。
"""
import json, math, sys
from copy import deepcopy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from 共用 import (CTX, OUT, BOX, L, R, RAYS, schedule, track, at, hall, corridor_agent, step, sha, K)
from 原型P1 import Prototype

B_BASE = .75*(.9+.25)+.035

SPACES = {
    'S6.8': dict(end=6.8, far=8., variant=None),
    'S16.8': dict(end=16.8, far=8., variant=None),
    'S16.8远回波': dict(end=16.8, far=20., variant=dict(free_max=20.)),
    'S16.8负证据5m': dict(end=16.8, far=8., variant=dict(negative_range=5., negative_min_height=0.)),
}


def agent(name):
    if name == 'S1.3':
        return corridor_agent()
    intr = K.copy()
    intr['source'] = 'A1 prototype'
    if name.startswith('P1b'):
        return Prototype(L, intr, .001, omega_deg=float(name.split('ω')[1]), short=.13)
    return Prototype(L, intr, .001, omega_deg=float(name.split('ω')[1]))


def perturb(raw, pose, mode, amount):
    if mode is None or amount == 0:
        return raw
    d = raw.astype(np.int32)
    if mode == 'all':
        return np.where(raw > 0, np.clip(d+amount, 1, 65534), 0).astype(np.uint16)
    xyz = (RAYS*raw[..., None]*.001)@pose[:3, :3].T+pose[:3, 3]
    end = (np.abs(xyz[..., 2]-6.8) < .002) & (raw > 0)
    return np.where(end, np.clip(d+amount, 1, 65534), d).astype(np.uint16)


def drive(ag, frames, space, *, boxes=(BOX,), active_from=4.2, depth_noise=None, pose_noise=None, until=45.):
    """frames: [(seq,t,x,z)]。返回活动帧的精简记录。"""
    rng = np.random.default_rng(20261215)
    drift = np.zeros(2)
    last_t = None
    rows = []
    for seq, t, x, z in frames:
        raw, pose = hall(boxes, x, z, end=space['end'], far=space['far'])
        if depth_noise:
            raw = perturb(raw, pose, depth_noise[0], int(round(rng.normal(0, depth_noise[1]))))
        p = pose.copy()
        if pose_noise:
            if last_t is not None:
                drift += rng.normal(0, pose_noise[0]*math.sqrt(t-last_t), 2)
            jit = rng.normal(0, pose_noise[1], 2)
            p[[0, 2], 3] += drift+jit
        last_t = t
        CTX.update(motion=None, variant=space['variant'])
        r = step(ag, seq, t, raw, p, t >= active_from, scene_until=until)
        if t >= active_from:
            tr = r.get('trend') or {}
            st = r.get('stop') or {}
            hit = st.get('hit')
            sp = ag.space
            kind = None
            if hit is not None and sp is not None:
                kind = '墙' if not sp.inside[hit[0], hit[1]] else '箱或障碍'
            elif st.get('status') == '未知':
                kind = '缺证'
            ang = None
            if st.get('end') is not None and st.get('start') is not None:
                ang = round(math.degrees(math.atan2(st['end'][0]-st['start'][0], st['end'][1]-st['start'][1])), 1)
            rows.append(dict(seq=seq, t=round(t, 4), x=x, z=z, status=r['status'], reason=r.get('reason'),
                             side=r.get('side'), proposal=r.get('proposal'), rejoined=r.get('rejoined'),
                             checked=[round(math.degrees(a), 1) for a in tr.get('checked_range', [])],
                             budget=r.get('stop_budget_m'), stop_kind=kind, stop_dir=ang))
    CTX.update(motion=None, variant=None)
    return rows


def summarize(rows):
    bad = [r for r in rows if r['status'] != '可通行']
    runs = []
    for i, r in enumerate(rows):
        if r['status'] != '可通行':
            if i == 0 or rows[i-1]['status'] == '可通行':
                runs.append([r['seq'], r['seq'], r['reason']])
            runs[-1][1] = r['seq']
    return dict(frames=len(rows), rejected=len(bad), reasons=dict(Counter(r['reason'] for r in bad)),
                runs=runs[:6], joins=[r['seq'] for r in rows if r['rejoined']],
                first_side=next((r['side'] for r in rows if r['side']), None),
                stop_kinds=dict(Counter(r['stop_kind'] for r in bad if r['stop_kind'])),
                rows=rows)


def c02_frames(hz='15'):
    tr = track('C02_right')
    return [(seq, t, *at(tr, t)) for seq, t in schedule(hz, 13.2)]


def c06_frames(hz):
    tr = track('C06_stop_margin')
    return [(seq, t, *at(tr, t)) for seq, t in schedule(hz, (len(tr)-1)*.4)]


def audit_c06(rows):
    """C① 独立墙界式：按真实相邻位移方向，外沿 = |x + B×方向x| + R；放行而 ≥1.5 米为误放。"""
    out, prev = [], None
    for r in rows:
        if prev is not None:
            dx, dz = r['x']-prev['x'], r['z']-prev['z']
            if math.hypot(dx, dz) > 1e-9:
                budget = .75*(.9+max(.25, r['t']-prev['t']+.02))+.035
                outer = abs(r['x']+budget*dx/math.hypot(dx, dz))+R
                r['true_outer'] = round(outer, 4)
                if outer >= 1.5 and r['status'] == '可通行':
                    out.append(r['seq'])
        prev = r
    first = next((r for r in rows if r['status'] != '可通行'), None)
    after = [r for r in rows if first and r['seq'] > first['seq']]
    return dict(first_stop=(first['seq'], first['t'], first.get('true_outer')) if first else None,
                misses=out, restarted=any(r['status'] == '可通行' for r in after),
                first_outer_over=next(((r['seq'], r['t']) for r in rows if r.get('true_outer', 0) >= 1.5), None))


# ------------------------------------------------------------------ 作业
def job_x1(args):
    space, name = args
    return ('X1', space, name), summarize(drive(agent(name), c02_frames(), SPACES[space]))


def job_x2(args):
    hz, space, name = args
    rows = drive(agent(name), c06_frames(hz), SPACES[space])
    return ('X2', hz, space, name), dict(summarize(rows), **audit_c06(rows))


def job_x5(args):
    mode, sigma, name = args
    return ('X5', mode, sigma, name), summarize(drive(agent(name), c02_frames(), SPACES['S6.8'],
                                                       depth_noise=(mode, sigma)))


def job_x6(args):
    case, space, name = args
    frames = c02_frames() if case == 'C02' else c06_frames('15')
    rows = drive(agent(name), frames, SPACES[space], pose_noise=(.004, .001))
    res = summarize(rows)
    if case == 'C06':
        res.update(audit_c06(rows))
    return ('X6', case, space, name), res


def job_x3(args):
    """复刻 C① 缺帧转向.py 的输入与分叉，只换代理。"""
    hz, sign, name = args
    ag = agent(name)
    box = BOX if sign == 1 else (-BOX[1], -BOX[0], *BOX[2:])
    space = SPACES['S6.8']
    target = 1+round(4.8*hz)+1
    forks = []
    for i, t in schedule(str(hz), 4.8):
        x = float(np.interp(t, [1, 5, 5.8], [0, 0, .30]))
        z = float(np.interp(t, [1, 4.2, 5, 5.8], [-2.2, 0, .5, .9]))
        raw, pose = hall((box,), sign*x, z)
        CTX.update(motion=None, variant=None)
        r = step(ag, i, t, raw, pose, t >= 4.2)
        if t >= 4.2 and r['status'] != '可通行':
            forks.append(dict(prefix_rejected=i))
        if target-i not in ((1, 2, 3, 6) if hz == 30 else (1, 2, 3)):
            continue
        end_t = round(5.8+1/hz, 8)
        for mode, vx, vz, e in [('维持', .375, .5, 0.), ('突变', .68, .31, 0.), ('突变含偏差', .68, .31, 1.)]:
            a1 = deepcopy(ag)
            bias = (sign*e*(.375-vx)/hz, e*(.5-vz)/hz)
            u, w = sign*(.30+vx/hz), .9+vz/hz
            raw1, pose1 = hall((box,), u, w)
            p1 = pose1.copy()
            p1[[0, 2], 3] += bias
            q = step(a1, target, end_t, raw1, p1, True)
            dt = end_t-t
            budget = .75*(.9+max(.25, dt+.02))+.035
            true_outer = abs(u)+R+budget*vx/math.hypot(vx, vz)
            raw2, pose2 = hall((box,), u+sign*vx/hz, w+vz/hz)
            p2 = pose2.copy()
            p2[[0, 2], 3] += bias
            q2 = step(a1, target+1, round(5.8+2/hz, 8), raw2, p2, True)
            forks.append(dict(mode=mode, missing=target-i-1, dt=round(dt, 4), true_outer=round(true_outer, 4),
                              first=q['status'], first_reason=q.get('reason'),
                              first_checked=[round(math.degrees(a), 1) for a in (q.get('trend') or {}).get('checked_range', [])],
                              second=q2['status'], second_reason=q2.get('reason')))
    CTX.update(motion=None, variant=None)
    return ('X3', hz, sign, name), forks


def job_x4(args):
    """复刻 C① 平滑转向.py：空廊，0.68 米/秒，0.2 秒内转 45°。"""
    hz, name = args
    v, duration = .68, .2
    w = math.pi/4/duration
    space = SPACES['S6.8']

    def arc(u):
        return v/w*(1-math.cos(w*u)), v/w*math.sin(w*u)
    end = arc(duration)
    cases = []
    for sign in (-1, 1):
        a = agent(name)
        for i, z in enumerate(np.linspace(-2.2, 0., 9), 1):
            raw, pose = hall((), sign*.55, float(z), end=space['end'])
            step(a, i, round(1+(i-1)*.4, 3), raw, pose, False)
        n = round(.4*hz)
        pre = []
        for j in range(1, n+1):
            raw, pose = hall((), sign*.55, v*j/hz)
            pre.append(step(a, 9+j, 4.2+j/hz, raw, pose, True)['status'])
        count = round(duration*hz)
        for mode in ('圆弧', '同终点直线', '同速直行'):
            for sparse in (False, True):
                c = deepcopy(a)
                out = []
                for j in ([count] if sparse else range(1, count+1)):
                    u = j/hz
                    if mode == '圆弧':
                        dx, dz = arc(u)
                        vx, vz = v*math.sin(w*u), v*math.cos(w*u)
                    elif mode == '同终点直线':
                        vx, vz = end[0]/duration, end[1]/duration
                        dx, dz = (vx*u, vz*u) if j < count else end
                    else:
                        dx, dz, vx, vz = 0., v*u, 0., v
                    raw, pose = hall((), sign*(.55+dx), .4*v+dz)
                    q = step(c, 9+n+j, 4.6+u, raw, pose, True)
                    outer = .55+dx+R+B_BASE*vx/math.hypot(vx, vz)
                    out.append(dict(status=q['status'], reason=q.get('reason'), outer_tangent=round(outer, 4),
                                    checked=[round(math.degrees(a_), 1) for a_ in (q.get('trend') or {}).get('checked_range', [])]))
                cases.append(dict(side=sign, mode=mode, drop=sparse, prefix=Counter(pre), last=out[-1],
                                  any_stop=any(o['status'] != '可通行' for o in out),
                                  must_stop=out[-1]['outer_tangent'] >= 1.5))
    CTX.update(motion=None, variant=None)
    return ('X4', hz, name), cases


def main():
    OUT.mkdir(exist_ok=True)
    only = set(sys.argv[1:])
    if 'P1B' in only:
        # P1b 补测：短窗＋长窗并集。与 P1 同一输入，S1.3 结果见 P1_对照.json。
        b = ['P1bω0', 'P1bω10', 'P1bω20']
        jobs = ([(job_x1, (s, a)) for s in ('S6.8', 'S16.8远回波') for a in b]
                + [(job_x2, (hz, 'S6.8', a)) for hz in ('15', '30') for a in b]
                + [(job_x3, (hz, sg, a)) for hz in (30, 15) for sg in (1, -1) for a in b]
                + [(job_x4, (hz, a)) for hz in (15, 30) for a in b]
                + [(job_x5, ('end', 40, 'P1bω10'))]
                + [(job_x6, (c, s, 'P1bω10')) for c, s in (('C02', 'S6.8'), ('C06', 'S6.8'))])
        return run_jobs(jobs, 'P1b_对照.json')
    agents = ['S1.3', 'P1ω0', 'P1ω10', 'P1ω20', 'P1ω30']
    jobs = ([(job_x1, (s, a)) for s in SPACES for a in agents]
            + [(job_x2, (hz, s, a)) for hz in ('15', '30') for s in ('S6.8', 'S16.8远回波')
               for a in ('S1.3', 'P1ω0', 'P1ω20', 'P1ω30')]
            + [(job_x3, (hz, sg, a)) for hz in (30, 15) for sg in (1, -1) for a in ('S1.3', 'P1ω0', 'P1ω10', 'P1ω20')]
            + [(job_x4, (hz, a)) for hz in (15, 30) for a in ('S1.3', 'P1ω0', 'P1ω10', 'P1ω20')]
            + [(job_x5, (m, s, a)) for m, s in (('all', 14), ('end', 40)) for a in ('S1.3', 'P1ω20')]
            + [(job_x6, (c, s, a)) for c, s in (('C02', 'S16.8远回波'), ('C02', 'S6.8'), ('C06', 'S6.8'))
               for a in ('S1.3', 'P1ω20')])
    if only:
        jobs = [j for j in jobs if j[0].__name__.split('_')[1].upper() in only]
    name = 'P1_对照' + ('_'+'_'.join(sorted(only)) if only else '') + '.json'
    run_jobs(jobs, name)


def run_jobs(jobs, name):
    results = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(f, a) for f, a in jobs]
        for fu in futures:
            key, res = fu.result()
            results[' | '.join(map(str, key))] = res
            brief = res if isinstance(res, list) else {k: res[k] for k in res if k in (
                'rejected', 'frames', 'joins', 'first_stop', 'misses', 'restarted', 'reasons', 'stop_kinds')}
            print(' | '.join(map(str, key)), json.dumps(brief, ensure_ascii=False, default=str)[:600], flush=True)
    (OUT/name).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding='utf8')


if __name__ == '__main__':
    main()

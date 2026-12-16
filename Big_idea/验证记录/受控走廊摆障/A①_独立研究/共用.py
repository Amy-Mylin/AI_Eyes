"""A① 独立研究的共用工具。

只读复用 B① 的 S1.3 走廊候选（本目录 基线_S1.3/ 的原样副本，哈希与 C① 复核的 S1.3 一致）、
原合成渲染器和 C① 的输入约定，不修改任何原文件，也不随 B① 正在进行的 S1.4 改动漂移。
通过在本进程内替换 Layers.observe 的类属性，可把“空间建图用的深度”和
“深度运动检查用的深度”分开送入同一候选，用于因素分解实验。
"""
import sys, json, math, hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                       # E:/AI_Eyes
TEST = ROOT/'A_Eyes_Online/联网链路测试/受控走廊'
BASE = ROOT/'Big_idea/验证记录/受控走廊摆障'
SNAP = HERE/'基线_S1.3'
OUT = HERE/'输出'
sys.path.insert(0, str(SNAP))                 # 含 __init__.py 的常规包，优先于原目录的命名空间包
sys.path.insert(0, str(TEST))
import replay                                 # noqa: E402  设置 engine / rear_evidence 等原路径
import corridor                               # noqa: E402
import corridor.decision as D                 # noqa: E402
from corridor.space import cloud, Layers      # noqa: E402
from scenes import K, L, BOX, RAYS, render as base_render   # noqa: E402
from rates import schedule                    # noqa: E402
from engine import SpatialEngine              # noqa: E402

assert Path(D.__file__).resolve().parent == (SNAP/'corridor').resolve(), D.__file__
SNAP_SHA = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((SNAP/'corridor').glob('*.py'))}
EXPECTED = {'decision.py': '3ece0d179bd9', 'depth_motion.py': '944b63bddecf', 'trend.py': 'a421004dfc0f',
            'silent.py': 'f445b05adfab', 'space.py': '186567870afe'}
assert all(SNAP_SHA[k].startswith(v) for k, v in EXPECTED.items()), SNAP_SHA
R = L.radius


def lines(p):
    return [json.loads(x) for x in Path(p).read_bytes().splitlines()]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def track(name):
    """与 C① 复核输入.points 相同：S1 原轨迹的支点水平坐标。"""
    mat = np.array([r['source']['pose'] for r in lines(BASE/'S1'/(name+'.jsonl'))])
    return (mat[:, :3, 3]-.11*mat[:, :3, 2])[:, [0, 2]]


def at(tr, t):
    k = (t-1)/.4
    i = min(int(k), len(tr)-2)
    return tuple(tr[i]+(tr[i+1]-tr[i])*(k-i))


def hall(boxes, x, z, yaw=0., down=14., end=6.8, far=8.0, back=-5.):
    """与 scenes.render 相同的针孔首回波渲染，仅把尽头墙位置和有效量程做成参数。
    end=6.8、far=8 时与原渲染逐字节一致（见 自检()）。"""
    a, b = np.radians([yaw, down])
    c, s, h, v = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    pose = np.eye(4)
    pose[:3, :3] = np.array([[c, -s*v, s*h], [0, -h, -v], [-s, -c*v, c*h]])
    pose[:3, 3] = [x, 1.6, z]+L.pivot_forward*pose[:3, 2]
    direction = RAYS@pose[:3, :3].T
    origin = pose[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        tmax = np.maximum(([-1.50, 0, back]-origin)/direction, ([1.50, 2.7, end]-origin)/direction)
        depth = tmax.min(axis=-1)
        for x0, x1, z0, z1, height in boxes:
            a_ = ([x0, 0, z0]-origin)/direction
            b_ = ([x1, height, z1]-origin)/direction
            entry = np.minimum(a_, b_).max(axis=-1)
            leave = np.maximum(a_, b_).min(axis=-1)
            depth = np.where((leave >= entry) & (entry > 0), np.minimum(depth, entry), depth)
    raw = np.where((depth >= .30) & (depth < far), np.rint(depth*1000), 0).astype(np.uint16)
    return raw, pose


# ---------------------------------------------------------------- 观测替换
CTX = dict(motion=None, variant=None)
_ORIGINAL_OBSERVE = Layers.observe


def observe_variant(self, raw, k, scale, pose, seq, now, *, stationary_review=False,
                    free_max=8.0, negative_range=None, negative_min_height=None, invalid_keeps=False):
    """Layers.observe 的研究副本（逐行对应 S1.3 原实现），只增加两个可选项：
    free_max：自由射线证明允许使用的最远有效回波（原实现固定 8 米）；
    negative_range：无回波像素视为“该方向 negative_range 米内无物体”，
    只用于高度 >= negative_min_height 的层；地面层始终要求实际回波。
    invalid_keeps：无回波（或超出 free_max）的像素不撤销该格旧的自由证据，
    只有“在该格之前就有有效回波”才撤销（原实现：任何未证明为空的观测都撤销）。
    默认参数与原实现等价（见 自检()）。"""
    points = cloud(raw, k, scale, pose)
    x, y, z = points.T
    col = np.floor((x+2)/self.step).astype(int)
    row = np.floor((z+.6)/self.step).astype(int)
    sel = (col >= 0) & (col < 40) & (row >= 0) & (row < 110)
    r, c, h = row[sel], col[sel], y[sel]
    floor = np.abs(h) < .025
    rr, cc = r[floor], c[floor]
    code = (2*((x[sel][floor]+2) % self.step >= .05).astype(int)
            + ((z[sel][floor]+.6) % self.step >= .05).astype(int))
    cover = np.zeros(self.x.shape+(4,), bool)
    cover[rr, cc, code] = True
    ground = cover.sum(axis=2) >= 3
    solid = ((h >= .04) & (h <= 1.83)) | (h < -.06)
    level = np.searchsorted(self.heights, h[solid]).clip(0, len(self.heights)-1)+1
    level[h[solid] < 0] = 0
    hit = r[solid], c[solid], level
    self.occupied[hit] = True
    self.hit_frame[hit], self.hit_time[hit] = seq, now
    hits = np.zeros(self.x.shape, bool)
    hits[r[solid], c[solid]] = True
    self.count[hits] += 1
    view = (self.xyz-pose[:3, 3])@pose[:3, :3]
    d = view[..., 2]
    u = np.rint(view[..., 0]*k['fx']/np.maximum(d, .3)+k['cx']).astype(int)
    v = np.rint(view[..., 1]*k['fy']/np.maximum(d, .3)+k['cy']).astype(int)
    seen = (d >= .30) & (u >= 0) & (u < k['width']) & (v >= 0) & (v < k['height'])
    pixels = raw[v.clip(0, k['height']-1), u.clip(0, k['width']-1)]
    valid = (pixels*scale >= .30) & (pixels*scale < free_max) & (pixels != 65535)
    free = seen & valid & (pixels*scale > d+.012)
    if negative_range is not None:
        empty = seen & (pixels == 0) & (d+.012 < negative_range)
        if negative_min_height is not None:
            empty &= (self.xyz[..., 1] >= negative_min_height)
        free = free | empty
    revoke = seen & ~free
    if invalid_keeps:
        revoke = seen & valid & (pixels*scale <= d+.012)
    self.when[:, :, 1:][revoke] = -np.inf
    self.frames[:, :, 1:][revoke] = -1
    self.when[:, :, 1:][free], self.frames[:, :, 1:][free] = now, seq
    self.when[:, :, 0][ground], self.frames[:, :, 0][ground] = now, seq
    target = self.xyz[:, :, 0].copy()
    target[:, :, 1] = 0
    p = (target-pose[:3, 3])@pose[:3, :3]
    u, v = (p[:, :, :2]/np.maximum(.3, p[:, :, 2:])*[k['fx'], k['fy']]+[k['cx'], k['cy']]).transpose(2, 0, 1)
    missing = (p[:, :, 2] > .3) & (u >= 2) & (v >= 2) & (u < k['width']-2) & (v < k['height']-2) & ~ground
    self.when[:, :, 0][missing], self.frames[:, :, 0][missing] = -np.inf, -1
    clear = ground & free.all(axis=2) & ~hits & stationary_review
    self.recheck[~clear] = 0
    self.recheck[clear] += 1
    removed = self.recheck >= 2
    self.occupied[removed] = False
    self.count[removed] = 0
    return points


def _observe(self, raw, k, scale, pose, seq, now, *, stationary_review=False):
    if CTX['variant'] is None:
        points = _ORIGINAL_OBSERVE(self, raw, k, scale, pose, seq, now, stationary_review=stationary_review)
    else:
        points = observe_variant(self, raw, k, scale, pose, seq, now,
                                 stationary_review=stationary_review, **CTX['variant'])
    if getattr(self, 'ever_free', None) is None:
        self.ever_free = np.zeros(self.when.shape, bool)
    self.ever_free |= np.isfinite(self.when)
    if CTX['motion'] is not None:
        # 深度运动检查只看 CTX['motion']；空间建图仍用传入的 raw。
        return cloud(CTX['motion'], k, scale, pose)
    return points


Layers.observe = _observe


def corridor_agent(tag='A1 synthetic without ideal precision'):
    intr = K.copy()
    intr['source'] = tag          # 关闭仅限理想合成的平面收紧，与 S1.3“关闭整趟”和 C① 整趟扰动一致
    return D.Corridor(L, intr, .001)


BANDS = {'地面': [0], '小腿': [1, 2, 3, 4, 5], '躯干': list(range(6, 13)), '头部': list(range(13, 17))}


def breakdown(space, a, b, now):
    """对一段扫掠列出全部经过格（不在首个受阻格提前返回），按层统计缺证与占用。"""
    states = np.where(space.states == '受阻', '未知', space.states)
    visited = set()
    SpatialEngine.sweep(tuple(a), tuple(b), states, space.grid, R, R, visited)
    if not visited:
        return dict(cells=0)
    r, c = np.array(sorted(visited)).T
    expired = ~(space.expiry[r, c] > space.now)
    out = dict(cells=len(visited), blocked=int(space.block[r, c].sum()),
               wall_blocked=int((space.block[r, c] & ~space.inside[r, c]).sum()),
               box_blocked=int((space.block[r, c] & space.inside[r, c]).sum()))
    for name, idx in BANDS.items():
        out['缺证_'+name] = int(expired[:, idx].any(axis=1).sum())
    return out


def angle(start, end):
    return math.degrees(math.atan2(end[0]-start[0], end[1]-start[1]))


def compact(agent, r):
    """逐帧诊断：只读 decision 的返回值和当时地图，不改变候选状态。"""
    m = agent.space
    tr = r.get('trend') or {}
    step = tr.get('depth_step') or {}
    st = r.get('stop') or {}
    row = dict(seq=r['seq'], t=round(r['t'], 4), status=r['status'], reason=r.get('reason'),
               side=r.get('side'), proposal=r.get('proposal'),
               checked_deg=[round(math.degrees(a), 2) for a in tr.get('checked_range', [])],
               depth_complete=step.get('complete'), end_matched='end' in (step.get('surfaces') or {}),
               depth_z=[round(v, 4) for v in step.get('z', [])], speed=r.get('progress_speed_m_s'),
               basis=r.get('speed_basis'), stop=st.get('status'),
               straight=(r.get('straight') or {}).get('status'), rejoined=r.get('rejoined'))
    if st and st.get('status') not in (None, '已观测') and m is not None:
        row['stop_dir_deg'] = round(angle(st['start'], st['end']), 2)
        row['stop_detail'] = breakdown(m, st['start'], st['end'], r['now'])
        row['stop_hit'] = st.get('hit')
    sides = r.get('sides')
    if sides:
        row['sides'] = {k: dict(status=v['status'], reason=v.get('reason')) for k, v in sides.items()}
    return row


def step(agent, seq, t, raw, pose, active, scene_until=45.):
    return agent.consume(seq=seq, t=t, now=t+.02, deadline=t+.5, key=('A1', 'sim-Z16', 1), raw=raw, pose=pose,
                         up=[0., 1., 0.], confirmed=[0., 0., 1.], scene_until=scene_until,
                         digest=sha(raw), active=active)


def 自检():
    """渲染与观测副本必须与原实现逐字节一致，才能用于对照。"""
    tr = track('C02_right')
    a1, a2 = corridor_agent(), corridor_agent()
    for seq, t in list(schedule('15', 13.2))[:90]:
        x, z = at(tr, t)
        raw0, pose0 = base_render((BOX,), x, z)
        raw1, pose1 = hall((BOX,), x, z)
        assert sha(raw0) == sha(raw1) and np.array_equal(pose0, pose1)
        out = []
        for agent, variant in ((a1, None), (a2, dict(free_max=8.0))):
            CTX.update(motion=None, variant=variant)
            out.append(step(agent, seq, t, raw1, pose1, t >= 4.2))
        assert out[0]['status'] == out[1]['status'] and out[0].get('proposal') == out[1].get('proposal')
        for name in ('when', 'frames', 'occupied'):
            assert np.array_equal(getattr(a1.space, name), getattr(a2.space, name)), name
    CTX.update(motion=None, variant=None)
    return True


if __name__ == '__main__':
    print(json.dumps(dict(自检=自检(), corridor=str(Path(D.__file__).resolve()), 快照=SNAP_SHA),
                     ensure_ascii=False, indent=1))

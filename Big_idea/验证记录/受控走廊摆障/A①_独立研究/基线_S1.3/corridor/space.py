"""受控直廊的离线候选。x 向右、y 向上、z 指向使用者确认的一端，单位米。
只消费原深度和独立带误差界的位姿。图外、缺测和被遮处均不补点。
"""
from dataclasses import dataclass
from math import hypot

import numpy as np
from check import validate_intrinsics
from engine import SpatialEngine


@dataclass(frozen=True)
class Limits:
    width: float
    depth: float
    margin: float
    error: float
    sway: float
    speed: float               # 计划段的保守最低速度，只在连续行走的预测里用
    stop_time: float           # 从感知到停稳
    max_speed: float
    warning_time: float
    drift_per_s: float
    pivot_forward: float       # 镜头至转轴，随头部转动

    def __post_init__(self):
        if not all(np.isfinite(x) and x > 0 for x in vars(self).values()) or self.speed > self.max_speed:
            raise ValueError('人体、误差或停步预算缺失')

    @property
    def radius(self):
        return hypot(self.width/2+self.margin, self.depth/2+self.margin)+self.error+self.sway

    @property
    def stopping(self):
        return self.max_speed*(self.stop_time+self.warning_time)+self.error


def rays(k):
    validate_intrinsics(k,k['width'],k['height'])
    v,u = np.indices((k['height'], k['width']))
    return np.stack(((u-k['cx'])/k['fx'],(v-k['cy'])/k['fy'],np.ones_like(u)),axis=-1)


def cloud(raw, k, scale, pose):
    if (raw.dtype != np.uint16 or not 0 < scale < .02 or
            raw.shape != (k['height'],k['width']) or not np.isfinite(pose).all() or
            pose.shape != (4,4) or not np.allclose(pose[3],[0,0,0,1]) or
            not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-6)):
        raise ValueError('原生深度、标定或变换无效')
    depth = raw.astype(float)*scale
    ok = (raw != 65535) & (depth >= .30) & (depth < 8)
    if not ok.any():
        raise ValueError('没有有效深度')
    return (rays(k)[ok]*depth[ok,None])@pose[:3,:3].T + pose[:3,3]


def reference(points, origin, up, confirmed_end):
    """在重力水平面内拟合两面跨高度长墙，短箱面不能确定走廊。"""
    if confirmed_end is None:
        raise ValueError('未确认走廊正向')
    up = np.asarray(up,float)
    if up.shape != (3,) or not np.isfinite(up).all() or abs(np.linalg.norm(up)-1) > .001:
        raise ValueError('重力无效')
    y = (points-origin)@up
    hist, edges = np.histogram(y, bins=np.arange(-2.21,-1.08,.02))
    floor = abs(y-(edges[hist.argmax()]+.01)) < .025
    if floor.sum() < 500:
        raise ValueError('地面支持不足')
    height = -float(np.median(y[floor]))
    wall = (points-origin)[(y+height > .25)&(y+height < 2.1)][::5]
    rng = np.random.default_rng(41)
    normals = []
    for _ in range(2):
        if len(wall)<250:
            raise ValueError('缺第二面墙')
        best = np.zeros(len(wall),bool)
        for _ in range(75):
            a,b = wall[rng.choice(len(wall),2,replace=False)]
            n = np.cross(up,b-a)
            if np.linalg.norm(n)<.7:
                continue
            n /= np.linalg.norm(n)
            mask = np.abs((wall-a)@n)<.015
            if mask.sum()>best.sum():
                best = mask
        if best.sum()<250:
            raise ValueError('墙面支持不足')
        patch = wall[best]
        wall = wall[~best]
        flat = patch-np.outer(patch@up,up)
        _,_,vt = np.linalg.svd(flat-flat.mean(axis=0),full_matrices=False)
        if np.ptp(flat@vt[0]) < 2.0 or np.ptp(patch@up)<1.15:
            raise ValueError('短面不能定向')
        normals.append((np.cross(up,vt[0]),patch))
    (n1,p1),(n2,p2) = normals
    if abs(n1@n2)<.999:
        raise ValueError('墙面不平行')
    normal = n1+n2*np.sign(n1@n2)
    normal /= np.linalg.norm(normal)
    forward = np.cross(normal,up)
    dot = forward@confirmed_end
    if not np.isfinite(dot) or abs(dot)<.7:
        raise ValueError('起步参照与墙轴冲突')
    forward *= np.sign(dot)
    right = np.cross(up,forward)
    sides = sorted(float(np.median(p@right)) for p in (p1,p2))
    if not sides[0]<0<sides[1]:
        raise ValueError('两墙未夹住起点')
    t = np.eye(4)
    t[:3,:3] = np.stack((right,up,forward))
    t[:3,3] = -t[:3,:3]@origin+[0.,height,0.]
    return t,sides


def pivot(pose, limits):
    # 不把头朝向用作身体方向。
    return pose[:3,3]-pose[:3,2]*limits.pivot_forward


class Layers:
    """分层证据保留原帧号和观测时刻，不用新帧整体刷新旧格。"""
    step = .10
    heights = np.array([.07,.18,.30,.42,.54,.66,.78,.90,1.02,1.14,1.26,1.38,1.50,1.62,1.74,1.80])
    bands = {'地面':slice(0,1),'小腿':slice(1,6),'躯干':slice(6,13),'头部':slice(13,None)}

    def __init__(self, walls, limits):
        self.limits = limits
        self.walls = walls
        self.grid = dict(x_min_m=-2.,x_max_m=2.,z_min_m=-.6,z_max_m=10.4,cell_m=self.step)
        z,x = np.indices((110,40))
        self.x = -2+(x+.5)*self.step
        self.z = -.6+(z+.5)*self.step
        self.inside = (self.x-.05>walls[0])&(self.x+.05<walls[1])
        self.xyz = np.stack(np.broadcast_arrays(self.x[:,:,None],self.heights,
                                                 self.z[:,:,None]),axis=-1)
        shape = (*x.shape,len(self.heights)+1)
        self.frames = np.full(shape,-1,int)
        self.when = np.full(shape,-np.inf)
        self.occupied = np.zeros(shape,bool)
        self.hit_frame = np.full(shape,-1,int)
        self.hit_time = np.full(shape,-np.inf)
        self.stopping = limits.stopping
        self.progress_speed = limits.speed
        self.count = np.zeros(x.shape,int)
        self.recheck = np.zeros(x.shape,int)

    def observe(self, raw, k, scale, pose, seq, now, *, stationary_review=False):
        points = cloud(raw,k,scale,pose)
        x,y,z = points.T
        col = np.floor((x+2)/self.step).astype(int)
        row = np.floor((z+.6)/self.step).astype(int)
        sel = (col>=0)&(col<40)&(row>=0)&(row<110)
        r,c,h = row[sel],col[sel],y[sel]
        floor = np.abs(h)<.025
        rr,cc = r[floor],c[floor]
        # 必须有实际地面回波，至少覆盖格内不同位置。
        code = (2*((x[sel][floor]+2)%self.step>=.05).astype(int)
                + ((z[sel][floor]+.6)%self.step>=.05).astype(int))
        cover = np.zeros(self.x.shape+(4,),bool)
        cover[rr,cc,code] = True
        ground = cover.sum(axis=2)>=3
        solid = ((h>=.04)&(h<=1.83)) | (h<-.06)
        level = np.searchsorted(self.heights,h[solid]).clip(0,len(self.heights)-1)+1
        level[h[solid]<0] = 0
        hit = r[solid],c[solid],level
        self.occupied[hit] = True
        self.hit_frame[hit], self.hit_time[hit] = seq,now
        hits = np.zeros(self.x.shape,bool)
        hits[r[solid],c[solid]] = True
        self.count[hits] += 1
        # 每个高度投回同一张 Z16，只有终点在采样点之后才证明光路。无效像素否决旧证据。
        view = (self.xyz-pose[:3,3])@pose[:3,:3]
        d = view[...,2]
        u = np.rint(view[...,0]*k['fx']/np.maximum(d,.3)+k['cx']).astype(int)
        v = np.rint(view[...,1]*k['fy']/np.maximum(d,.3)+k['cy']).astype(int)
        seen = (d>=.30)&(u>=0)&(u<k['width'])&(v>=0)&(v<k['height'])
        pixels = raw[v.clip(0,k['height']-1),u.clip(0,k['width']-1)]
        valid = (pixels*scale>=.30)&(pixels*scale<8)&(pixels!=65535)
        free = seen & valid & (pixels*scale>d+.012)
        self.when[:,:,1:][seen & ~free] = -np.inf
        self.frames[:,:,1:][seen & ~free] = -1
        self.when[:,:,1:][free], self.frames[:,:,1:][free] = now,seq
        self.when[:,:,0][ground],self.frames[:,:,0][ground] = now,seq
        # 对投影内无地面返回的格撤证，图外格保留原时间和原来源。
        target = self.xyz[:,:,0].copy()
        target[:,:,1] = 0
        p = (target-pose[:3,3])@pose[:3,:3]
        u,v = (p[:,:,:2]/np.maximum(.3,p[:,:,2:])*[k['fx'],k['fy']]+[k['cx'],k['cy']]).transpose(2,0,1)
        missing = (p[:,:,2]>.3)&(u>=2)&(v>=2)&(u<k['width']-2)&(v<k['height']-2)&~ground
        self.when[:,:,0][missing],self.frames[:,:,0][missing] = -np.inf,-1
        # 仅限受控移除后停稳复查。整格所有高度及地面连续两张新帧都有依据才消除旧占用。
        clear = ground & free.all(axis=2) & ~hits & stationary_review
        self.recheck[~clear] = 0
        self.recheck[clear] += 1
        removed = self.recheck>=2
        self.occupied[removed] = False
        self.count[removed] = 0
        return points

    def evaluate(self, now, static_until):
        # 仅在已保证静态的时段内，进一步按该格观测后的定位漂移收紧。
        drift_limit = self.limits.error/self.limits.drift_per_s
        self.expiry = np.minimum(self.when+drift_limit, static_until)
        self.now = now
        self.end = static_until
        self.block = self.occupied.any(axis=-1)
        self.deadline = self.expiry.min(axis=-1)
        self.states = np.where(self.block,'受阻',
                               np.where(self.inside & (self.deadline>now),'已观测','未知'))
        return {name:dict(occupied=int((self.occupied[:,:,band].any(axis=2)&self.inside).sum()),
                          free=int(((self.expiry[:,:,band]>now).all(axis=2)&
                                    ~self.occupied[:,:,band].any(axis=2)&self.inside).sum()),
                          total=int(self.inside.sum())) for name,band in self.bands.items()}

    def sweep(self, a,b, travelled=0.):
        radius = self.limits.radius
        visited = set()
        status,reason = SpatialEngine.sweep(a,b,self.states,self.grid,radius,radius,visited)
        result = dict(start=a,end=b,status=status,reason=reason,cells=len(visited))
        if visited:
            r,c = np.array(sorted(visited)).T
            if status!='受阻':
                i = self.deadline[r,c].argmin()
                idx = r[i],c[i]
                layer = int(self.expiry[idx].argmin())
                result.update(weakest=[int(r[i]),int(c[i]),layer],
                              frame=int(self.frames[idx][layer]))
                if status=='已观测':
                    last = self.when[idx][layer]
                    deadline = self.deadline[idx]
                    distance = travelled+hypot(b[0]-a[0],b[1]-a[1])+radius
                    if self.progress_speed<=0:
                        return dict(result,status='未知',reason='无法估计通过时间')
                    need = distance/self.progress_speed
                    result.update(progress_speed_m_s=self.progress_speed,remaining_m=distance)
                    need += (self.stopping-self.limits.error)/self.limits.max_speed
                    result.update(last_s=last,expires_s=deadline,through_s=self.now+need,
                                  issue_before_s=deadline-need,
                                  sources=np.unique(self.frames[r,c]).tolist())
                    if self.now+need>=deadline:
                        result.update(status='未知',reason='最晚通过晚于空间依据')
            else:
                hit = np.argwhere(self.occupied[r,c])[0]
                i,layer = hit
                result.update(hit=[int(r[i]),int(c[i]),int(layer)],
                              frame=int(self.hit_frame[r[i],c[i],layer]))
        return result

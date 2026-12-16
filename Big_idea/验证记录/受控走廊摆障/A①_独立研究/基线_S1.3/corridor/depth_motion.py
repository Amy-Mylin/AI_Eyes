"""用相邻原深度中有重叠的固定表面，独立检查支点横向和纵向位移。

各分区直接量相对支点的距离。位姿仅用于筛选可能的墙面和检查一致性，
平移在求距离之前扣除。分区离散范围是开发诊断，不是实机测距精度标定。
"""
from math import atan2, hypot
import numpy as np


def _surface(values, across, height, span):
    """拒绝小块、轮廓跳变及局部遮挡。分区中位数保留不同区域间的分歧。"""
    if values.size<120 or np.ptp(across)<span or np.ptp(height)<.4:
        return None
    center = float(np.median(values))
    good = np.abs(values-center)<.025
    if good.mean()<.85:
        return None
    v,a,h = values[good],across[good],height[good]
    lo,hi = np.quantile(a,[.02,.98])
    if hi-lo<span or np.ptp(h)<.4:
        return None
    # 靠近端墙时侧墙在纵向只剩短面。沿可见面较长的方向分区。
    if np.ptp(h)>hi-lo:
        rank = (h-h.min())/np.ptp(h)
        cross = a
    else:
        rank = (a-lo)/(hi-lo)
        cross = h
    bins = np.clip((rank*5).astype(int),0,4)
    levels = []
    for i in range(5):
        mask = bins==i
        if mask.sum()<16 or np.ptp(cross[mask])<.05:
            return None
        levels.append(float(np.median(v[mask])))
    mid = float(np.median(v))
    # 同一壁面沿横向采样可能完全同值，再计入整片点的绝对中位差。
    spread = float(np.median(np.abs(v-mid)))
    levels.extend((mid-spread,mid+spread))
    return dict(range_m=mid,parts=levels,
                support=int(len(v)),span=[float(lo),float(hi)])


def distances(points,center,walls):
    # 输入已由本帧 Z16 反投影到重力水平坐标系。这里移除外部估计的平移量。
    # 使用全幅有效点，按一维序号跳采会在左右镜像时系统性漏掉不同的列。
    x,y,z = points.T
    valid = (y>1.2)&(y<2.1)
    x,y,z = x[valid],y[valid],z[valid]
    l,r = walls
    central = (x>l+.25)&(x<r-.25)
    end = _surface(z[central]-center[1],x[central],y[central],1.)
    faces = {}
    if end is not None:
        faces['end'] = end
    for name,wall in (('left',l),('right',r)):
        mask = abs(x-wall)<.10
        if end is not None:
            mask &= z-center[1]<end['range_m']-.12
        side = _surface(x[mask]-center[0],z[mask],y[mask],.10)
        if side is not None:
            faces[name] = side
    return faces


def displacement(previous,current,odom,limit):
    """对同一静态结构取差，若与绝对定位不相容，不能挑其中一个继续走。"""
    axes = {'x':[],'z':[]}
    matched = {}
    for name,p in previous.items():
        q = current.get(name)
        if q is None:
            continue
        overlap = min(p['span'][1],q['span'][1])-max(p['span'][0],q['span'][0])
        if overlap<=0:
            continue
        axis = 'z' if name=='end' else 'x'
        differences = [a-b for a in p['parts'] for b in q['parts']]
        differences.append(p['range_m']-q['range_m'])
        matched[name] = [min(differences),max(differences)]
        axes[axis].append(matched[name])
    intervals = []
    for k,d in zip(('x','z'),odom):
        low,high = d-limit,d+limit
        # 两侧同时看见时必须满足两侧的约束，矛盾就拒绝。
        for a,b in axes[k]:
            low,high = max(low,a),min(high,b)
        intervals.append((low,high))
    # 圆形位姿误差域与矩形深度估计不相交时拒绝该帧。
    disagreement = hypot(*(max(0.,lo-d,d-hi) for (lo,hi),d in zip(intervals,odom)))
    conflict = any(lo>hi for lo,hi in intervals) or disagreement>limit
    return dict(surfaces=matched,x=intervals[0],z=intervals[1],
                complete=bool(axes['x'] and axes['z']),conflict=conflict)


def closest(interval):
    return max(0.,interval[0],-interval[1])


class RangeMotion:
    def __init__(self):
        self.last = None

    def update(self,t,points,position,walls,limits):
        current = distances(points,position,walls)
        last = self.last
        self.last = t,position,current
        if last is None:
            return None
        stamp,prev,old = last
        dt = t-stamp
        delta = tuple(a-b for a,b in zip(position,prev))
        obs = displacement(old,current,delta,2*limits.error)
        obs.update(from_s=stamp,to_s=t,dt=dt,pose_delta=delta)
        xmin,xmax = obs['x']
        zmin,zmax = obs['z']
        obs['lower_speed'] = hypot(closest(obs['x']),closest(obs['z']))/dt
        if obs['lower_speed']>limits.max_speed+1e-6:
            obs['conflict'] = True
        if not obs['conflict'] and zmin>0:
            angles = [atan2(x,z) for x in (xmin,xmax) for z in (zmin,zmax)]
            obs['directions'] = [min(angles),max(angles)]
        return obs

"""复核双目转角的持续性和近似颈部轨迹。两种预测统一用向右为正。"""
import numpy as np
import benchmark as bm
from itertools import product
from functools import lru_cache

def measure(z,h,limit=2.5):
    core=bm.integrate(z,h,h+1.875)
    if not core:return
    _,r,_,i,j=core
    yaw=float(bm.angle(r[:,2]))
    # 只取与中央动作连续的轨迹，遇到定位失效就截断。
    def envelope(span):
        a=i;b=j
        while a>0 and z[a,1]>0 and z[a-1,0]>=h-span:a-=1
        while b+1<len(z) and z[b+1,1]>0 and z[b+1,0]<=h+1.875+span:b+=1
        q=bm.integrate(z,z[a,0],z[b,0])[2]
        rot=np.unwrap(np.arctan2(q[:,0,2],q[:,2,2]))*180/np.pi
        centers=np.vstack([np.zeros(3),np.cumsum((q[:-1]@z[a+1:b+1,2:5,None])[:,:,0],axis=0)])
        # 取 15 厘米作为镜头到头部转轴的近似偏移。转头时镜头弧线会被部分扣除。
        centers+=.15*(np.array([0,0,1])-q[:,:,2])
        extent=np.linalg.norm(np.ptp(centers[:,[0,2]],axis=0))
        return float(rot[-1]),float(extent)
    mid,spread=envelope(min(limit,1.))
    wide,_=envelope(limit)
    return dict(main=yaw,mid=mid,wide=wide,span=spread,
                sustained=float(np.sign(yaw)*(mid+wide)/2))

def features(code,h,key,limit=2.5):
    a=measure(bm.track(code,'viso'),h,limit)
    if a is None:return None
    rr=bm.reviv(key)
    a.update(shoulder=-rr['body'] if rr else None,ai=rr.get('yaw'))
    return a

def vote(a,angle,extent,adjust):
    if a is None:return '?'
    yaw=abs(a['main'])
    if yaw<20:return 'N'
    support=0
    if a['shoulder'] is not None and adjust:
        if yaw<35 and abs(a['ai'])<15 and abs(a['shoulder'])<15:return 'N'
        support=1 if a['shoulder']*np.sign(a['main'])>=35 else -1
    # 模型只调整临界角度，无权跳过转动持续性与转轴移动的复核。
    return 'B' if a['sustained']>=angle-adjust*support and a['span']>=extent else 'H'

def train(rows,key,use_model):
    grid=product([45,60,75,90],[.10,.15,.20,.25],[0,10,20] if use_model else [0])
    def score(params):
        # 各类等权，平分时先选最接近旧 60 度和近似颈长的组合，再选较小的 AI 调整。
        acc=[]
        for y in 'HBN':
            subset=[a for a in rows if a['truth']==y]
            acc.append(np.mean([vote(a[key],*params)==y for a in subset]))
        return (round(float(np.mean(acc)),8),-abs(params[0]-60),-abs(params[1]-.15),-params[2])
    return max(grid,key=score)


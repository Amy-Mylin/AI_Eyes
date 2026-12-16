"""离线研究，演示如何把大幅转身候选与可确认的行进转弯分开。无语音、无设备、无验收评分。"""
import csv
import json

import numpy as np
from 诊断 import Capture, HERE


def load(stride, cap):
    a = np.genfromtxt(HERE/f'双目间隔{stride}.csv', delimiter=',',skip_header=1)
    with (HERE/'旧实验逐帧.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    t,h,b = np.array([[float(r[k]) for k in ('side_s','head_yaw_deg','waist_yaw_deg')]
                      for r in rows]).T
    assert np.allclose(a[:,1],t[::stride],atol=1e-5,rtol=0)
    assert np.isfinite([h,b]).all() and np.max(np.diff(t))<.08
    # 原始实验量是最近 0.6 秒的净转角。这里取不重叠的三段，限制在本趟 15 Hz 数据上。
    def net(x):
        return np.r_[np.full(18,np.nan),x[18:]+x[9:-9]+x[:-18]][::stride]
    samples = np.array([[cap.side(int(r['host_ns'])),*[float(r[k]) for k in 'xyz']]
                        for r in cap.csv('accel')])
    assert np.all(np.diff(samples[:,0])>=0)
    return a,net(h),net(b),h[::stride],b[::stride],samples,rows


def motion(a, angles, trunk, short_h, short_b, accel, *, turn_deg=35, move=.30, overlap=True):
    times,seg,pos,rot = a[:,1],a[:,2],a[:,8:11],a[:,11:].reshape(-1,3,3)
    idx = np.searchsorted(accel[:,0],times,side='right')-1
    up = np.einsum('ijk,ik->ij',rot,accel[idx,1:])
    out=[]
    # 头动线索只改变观察方向，不能替代走向。身体随后跟上时仍可触发独立的身体动作。
    scans = (np.abs(angles)>=30)&(np.abs(trunk)<=15)&(np.abs(angles-trunk)>=25)
    # 较快出现的同向头腰运动只作为暂停核对的线索。它既不改变走向，也不是检出身体转动的必要条件。
    prev=np.searchsorted(times,times-.60+.035,side='right')-1
    body12=short_b+short_b[np.maximum(prev,0)]
    early=(prev>=0)&(np.abs(body12)>=20)&(np.abs(short_h)>=18)&(body12*short_h>0)&(np.abs(short_b)>8)
    # 慢转要有较长期的同向累积。用两个互不重叠的 1.8 秒段，剔除前后反摆。
    back=np.searchsorted(times,times-1.8+.035,side='right')-1
    previous=trunk[np.maximum(back,0)]
    slow=(back>=0)&(np.abs(trunk)>=12)&(np.abs(previous)>=12)&(trunk*previous>0)
    slow &= np.abs(trunk+previous)>=max(40,turn_deg)
    active=None
    quiet=None
    used_until=-np.inf
    for i,now in enumerate(times):
        if not np.isfinite([trunk[i],angles[i],short_h[i],short_b[i]]).all():
            if active is not None:
                active['惯性缺失']=True
                active=None
                used_until=now
            continue
        if active is None:
            use_slow=abs(trunk[i])<turn_deg
            if use_slow and not slow[i]:
                continue
            # 同一段转动的尾部还留在较长的角度窗口内，不能再据此开启第二次事件。
            if now-(3.6 if use_slow else 1.8)<used_until:
                continue
            # 取动作前的同段来向。不能回填当时的输出，不能跨视觉缺口。
            before = max(0,int(np.searchsorted(times[:i+1],now-(3.0 if use_slow else 1.35),side='right')-1))
            origin = max(int(np.searchsorted(seg[:i+1],seg[before])),
                         int(np.searchsorted(times[:i+1],times[before]-2.5)))
            active=dict(触发秒=round(float(now),3),转向符号=int(np.sign(trunk[i])),依据='连续慢转' if use_slow else '短时大转动',
                        结论='检测到身体转动线索，未确认改变走向',跨断点=False)
            lead=np.flatnonzero(early[:i+1] & (times[:i+1]>=now-1.2) & (short_h[:i+1]*trunk[i]>0))
            if len(lead):
                active['更早的同向线索秒']=round(float(times[lead[0]]),3)
            out.append(active)
            anchor=None
            quiet=None
        if seg[i]!=seg[before]:
            active['跨断点']=True
        if now-active['触发秒']>9:
            used_until=now
            active=None
            continue
        # 只检查转动减弱以后是否持续离开。转动中心附近的弧线不能用来确认前进。
        if overlap and (abs(short_b[i])>=18 or abs(short_h[i])>=25):
            anchor=quiet=None
        if anchor is None:
            if (not overlap and abs(trunk[i])>=20) or abs(short_b[i])>=(5 if use_slow else 12) or abs(short_h[i])>=18:
                quiet=None
                continue
            if quiet is None:
                quiet=i
            if now-times[quiet]<.20 or (overlap and abs(trunk[i])>=20):
                continue
            anchor=quiet if overlap else i
            active['转后观察起点秒']=round(float(times[anchor]),3)
        # 即使之前断过，恢复后也可重新判断此刻是否稳定。不能据此填补缺口或推断转动时的路程。
        q=int(np.searchsorted(times[:i+1],now-1.2))
        if (now-times[q]>=1.05 and times[q]>=active['触发秒'] and seg[q]==seg[i] and
                np.max(np.abs(short_b[q:i+1]))<10 and np.max(np.abs(short_h[q:i+1]))<12):
            extent=np.linalg.norm(np.ptp(pos[q:i+1],axis=0))
            if extent<.10:
                active.update(转后局部稳定秒=round(float(now),3),局部空间跨度米=round(float(extent),3))
                used_until=times[anchor]
                active=None
                continue
        if active['跨断点'] or now-times[anchor]<.50:
            continue
        # 以这段相机旋转把重力方向放进同一坐标，消去竖直分量。取多种支点偏移作敏感性检查。
        unit=np.median(up[origin:i+1],axis=0)
        unit/=np.linalg.norm(unit)
        plane=np.eye(3)-np.outer(unit,unit)
        deviations,following=[],[]
        for radius in (0,.10,.20):
            def chord(x,y):
                return plane@(pos[y]-pos[x]-(rot[y,:,2]-rot[x,:,2])*radius)
            v=chord(origin,before)
            w=chord(anchor,i)
            if np.linalg.norm(v)<.18 or np.linalg.norm(w)<move:
                break
            split=(anchor+i)//2
            if min(chord(anchor,split)@w,chord(split,i)@w)<.20*(w@w):
                break
            angle=np.degrees(np.arctan2(np.dot(unit,np.cross(v,w)),v@w))
            deviations.append(float(angle))
            following.append(float(np.linalg.norm(w)))
        if len(deviations)!=3:
            continue
        if min(active['转向符号']*x for x in deviations)<40 or np.ptp(deviations)>25:
            continue
        active.update(结论='转后持续向新方向移动',确认秒=round(float(now),3),
                      三种假设中最小转后位移米=round(min(following),3),
                      转向角样例范围度=[round(min(deviations),1),round(max(deviations),1)])
        used_until=times[anchor]
        active=None
    return scans,out


def summarize(inputs):
    a,H,W,h,w,accel,old=inputs
    t,seg,p,R=a[:,1],a[:,2],a[:,8:11],a[:,11:].reshape(-1,3,3)
    scan,events=motion(*inputs[:6])
    result=dict(动作候选=events,片段=[])
    for lo,hi in [(13,16),(22,25),(40,44),(44,47)]:
        mask=(t>=lo)&(t<hi)
        win=[r for r in old if lo<=float(r['side_s'])<hi]
        # 片段摘要只用于解释。原始实验转角是过去 0.6 秒的量，三秒取 5 个不重叠值。
        x,y=[int(np.argmin(abs(t-z))) for z in (lo,hi)]
        note=dict(侧拍秒=[lo,hi],观察到头相对转动线索=bool(scan[mask].any()),
                  最大绝对身体净转线索度=round(float(max(abs(W[mask]))),1),
                  旧实验转弯帧数=sum(r['action']=='转弯' for r in win),旧实验总帧数=len(win))
        if hi-lo==3:
            for k in ['head_yaw_deg','waist_yaw_deg']:
                note[k]=round(sum(float(r[k]) for r in win[8::9]),1)
        if seg[x]==seg[y]:
            note['相机三维净位移米']=round(float(np.linalg.norm(p[y]-p[x])),3)
            note['相机旋转幅度度']=round(float(np.degrees(np.arccos(np.clip(
                (np.trace(R[x].T@R[y])-1)/2,-1,1)))),1)
        else:
            note['相机三维净位移米']=None
        result['片段'].append(note)
    return result


if __name__=='__main__':
    cap=Capture()
    result={'性质':'A 趟未通过收件，仅作开发反例。无正式定位评分，无现场发布。'}
    for n in (1,2):
        args=load(n,cap)
        report=summarize(args)
        print(n,json.dumps(report,ensure_ascii=False))
        report['参数敏感性']=[]
        for angle in (30,35,40):
            for d in (.25,.30,.35):
                _,e=motion(*args[:6],turn_deg=angle,move=d)
                report['参数敏感性'].append([angle,d,len(e),[item['确认秒'] for item in e if '确认秒' in item]])
        report['串行对照']=motion(*args[:6],overlap=False)[1]
        print(report['参数敏感性'])
        result[f'间隔{n}帧']=report
    (HERE/'动作诊断.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    cap.tar.close()

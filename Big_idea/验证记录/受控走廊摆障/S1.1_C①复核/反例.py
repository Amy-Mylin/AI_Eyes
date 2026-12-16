"""C①独立合成对照。只向标准输出写证据。从 E:/AI_Eyes 执行。
预期：若按实际趋墙方向延伸停步预算会越墙，不得继续判可通行。
同一条中线直走没有偏出或停顿时，应区分慢走、停住与已经稳定接回。
撤销回执前采得的观测不得用于恢复。提交失败不可冒充已传达。
"""
import json, hashlib, math, sys
from copy import deepcopy
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'A_Eyes_Online/联网链路测试/受控走廊'))
import replay
import numpy as np
from scenes import K,L,BOX,render,RAYS
from cases import Run
from corridor.silent import SilentOutput
from corridor.decision import Corridor

base=Path(__file__).resolve().parent.parent
R=math.hypot(.497/2+.05,.245/2+.05)+.035+.025
B=.75*(.9+.25)+.035

def advance(case,seq,t,x,z,mask=None,review=False):
    raw,pose=render(case.boxes,x,z)
    if mask:
        xyz=(RAYS*raw[:,:,None]*.001)@pose[:3,:3].T+pose[:3,3]
        raw=raw.copy()
        if mask=='end':
            raw[xyz[:,:,2]>6.79]=0
        elif mask=='sides':
            raw[abs(xyz[:,:,0])>1.49]=0
        elif mask=='empty':
            raw[:]=0
    r=case.agent.consume(seq=seq,t=t,now=t+.02,deadline=t+.5,key=(case.name,'sim-Z16',1),
        raw=raw,pose=pose,up=[0,1,0],confirmed=[0,0,1],scene_until=45.,
        digest=hashlib.sha256(raw.tobytes()).hexdigest(),stationary_review=review)
    out=case.output.step(r)
    m=r.get('trend',{})
    return dict(seq=seq,now=r['now'],x=x,z=z,status=r['status'],proposal=r['proposal'],reason=r['reason'],
        events=[e['data'].get('text','撤销') for e in out['events']],error=out['error'],
        current=out['current'],stop=r.get('stop',{}).get('status'),budget=r.get('stop_budget_m'),
        net=m.get('net_m'),span=m.get('span_s'),forward=m.get('forward_m'),stable=m.get('stable'),
        plane=m.get('plane_check'),bound=m.get('relative_bound_m'),
        angle_range_deg=np.degrees(m.get('checked_range',[])).tolist(),along=r['along'],
        joined=r['rejoined'],passed=r['passed'],permission=r['permission'])

def original(name,n):
    case=Run('c1',(BOX,))
    for line in (base/'S1'/(name+'.jsonl')).read_bytes().splitlines()[:n]:
        r=json.loads(line)
        pose=np.asarray(r['source']['pose'])
        x,z=(pose[:3,3]-.11*pose[:3,2])[[0,2]]
        case.step(float(x),float(z),active=r['seq']>=9)
    return case

def bend():
    # 原 C06 前 12 帧，之后按更密节拍走到原轨迹 t=5.8 的位置，再改变速度方向。
    seed=original('C06_stop_margin',12)
    results={}
    for hz in (15,30):
        c=deepcopy(seed)
        n=round(.4*hz)
        for i in range(1,n+1):
            last=advance(c,12+i,5.4+i/hz,.15+.375*i/hz,.70+.5*i/hz)
        results[str(hz)+'/before']=last
        for mode,vx,vz in [('same',.375,.5),('turn',.70,.25)]:
            branch=deepcopy(c)
            trace=[]
            for j in range(1,1+round(.2*hz)):
                x,z=.30+vx*j/hz,.90+vz*j/hz
                r=advance(branch,12+n+j,5.8+j/hz,x,z)
                r.update(vx=vx,vz=vz,true_deg=math.degrees(math.atan2(vx,vz)),
                    outer_budget=x+R+B*vx/math.hypot(vx,vz),outer_speed=x+R+vx*1.15)
                trace.append(r)
            results[str(hz)+'/'+mode]=trace
    return results

def slow():
    # 用同一 C02 轨迹在 x=0,z=4.35 分叉。比较相同终点和后续连续移动。
    seed=original('C02_right',32)
    results={}
    for hz in (2.5,15,30):
        for v in (.35,.20):
            c=deepcopy(seed)
            trail=[]
            for j in range(1,round(2*hz)+1):
                r=advance(c,32+j,13.4+j/hz,0.,4.35+v*j/hz)
                trail.append(r)
                if r['joined'] or r['status']!='可通行':
                    break
            results[f'{hz}/{v}']=trail
    for mode in ('still','cross','away','turn'):
        c=deepcopy(seed)
        trail=[]
        for j in range(1,5):
            r=c.step(x={'cross':-.16*j,'away':.16*j}.get(mode,0.),
                     z=4.35 if mode in ('still','turn') else 4.35+j*.13,
                     yaw=15*j if mode=='turn' else 0)
            trail.append([r['seq'],r['status'],r['rejoined'],r['passed']])
        results[mode]=trail
    return results

def quality():
    c=Run('c1',()).approach()
    c.step()
    for i in range(1,7):
        advance(c,9+i,4.2+i/15,0.,i*.04)
    results={}
    for mode in ('normal','end','sides','empty','source'):
        branch=deepcopy(c)
        if mode=='source':
            branch.agent.k=dict(K,source='non-synthetic-control')
        results[mode]=advance(branch,16,4.2+7/15,0.,.28,None if mode in ('normal','source') else mode)
    return results

if __name__=='__main__':
    choice=sys.argv[1:]
    tasks={'bend':bend,'slow':slow,'quality':quality}
    result={k:f() for k,f in tasks.items() if not choice or k in choice}
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


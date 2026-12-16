"""S1.2 独立边界，保持场景、时间和静态保障一致。所有回执时间只为静音状态机试验。
预期 A 同一转向的真实支点预算越墙时不应继续右绕。
预期 B 真实仍为 0.20 m/s 时，无法在静态截止内走完不应确认接回。
预期 C 固定足位，±毫米级定位变化不等于开始以该速度走路；通路有效应允许一次恢复完播。
"""
from 现场模拟 import *
from concurrent.futures import ProcessPoolExecutor

def fork():
    result=[]
    # 保持原 C06 分叉第 146 帧，比较无误差、位置误差及原方向。
    for ideal in (False,True):
        a=Audit(ideal)
        for i,t in schedule('30',4.8):
            x=float(np.interp(t,[1,5,5.8],[0,0,.30]))
            z=float(np.interp(t,[1,4.2,5,5.8],[-2.2,0,.5,.9]))
            r=a.step(i,t,x,z,boxes=(BOX,),active=t>=4.2)
        assert i==145 and r['status']=='可通行'
        for mode,vx,vz in [('维持',.375,.5),('突变',.68,.31),('突变且有偏差',.68,.31)]:
            c=deepcopy(a)
            e=((.375-vx)/30,(.50-vz)/30) if '偏差' in mode else (0.,0.)
            assert math.hypot(*e)<.035
            rows=[]
            for j in (1,2,3):
                q=c.step(i+j,round(t+j/30,8),x+j*vx/30,z+j*vz/30,error=e,boxes=(BOX,))
                q.update(real_angle=math.degrees(math.atan2(vx,vz)),outer=q['x']+R+B*vx/math.hypot(vx,vz))
                rows.append(q)
            result.append(dict(mode=mode,ideal=ideal,error_norm=math.hypot(*e),rows=rows))
        assert result[-1]['rows'][0]['sha']==result[-2]['rows'][0]['sha']
    return result

def pace():
    # 真实中线，固定 15 Hz。位姿纵向在 0.4 秒内线性偏离 0 至 3 厘米，保持原始深度不动。
    a=Audit(True)
    p=points('C02_right')
    ticks=list(schedule('15',13.2))
    for i,t in ticks:
        if t>13.8:
            break
        r=a.step(i,t,*at(p,t),active=t>=4.2,boxes=(BOX,))
        if t>=4.2: assert r['status']=='可通行' and not r['rejoined']
    before=deepcopy(a)
    results=[]
    for velocity,slope in [(.20,0.),(.20,.075),(.35,0.)]:
        c=deepcopy(before)
        part=[]
        for i,t in ticks:
            if t<=13.8: continue
            position=4.49+velocity*(t-13.8)
            e=(0.,slope*(t-13.8))
            if i==199:
                break
            part.append(c.step(i,t,0.,position,error=e,boxes=(BOX,)))
        endpoints=[]
        for limit in (22.5,23.1,45.):
            q=deepcopy(c).step(i,t,0.,position,error=e,boxes=(BOX,),limit=limit)
            distance=B+.38+R
            q.update(guarantee=limit,true_constant_speed_end=t+.02+distance/velocity+1.15,
                     estimated_from_log=t+.02+distance/q['progress_speed_m_s']+1.15)
            endpoints.append(q)
        results.append(dict(speed=velocity,bias=e[1],prior=summary(part),final=endpoints))
    assert results[0]['final'][1]['sha']==results[1]['final'][1]['sha']
    return results

def recovery():
    # 堵塞 0.4 秒、停稳移除。决策接收全层深度，风险编号和恢复文本都由决策自行产生。
    a=Audit(False)
    for i,z in enumerate(np.linspace(-2.2,0.,9),1):
        r=a.step(i,round(1+(i-1)*.4,3),0.,float(z),active=i>=9,boxes=(FULL,))
    initial=r
    for j in range(1,9):
        r=a.step(9+j,round(4.2+j/15,8),0.,0.,boxes=(FULL,) if j<6 else (),review=j>=6)
    rid=r['current']
    assert rid and r['resume']['until_ms']==5233
    result={}
    for mode in ('延后起播','先起播','到期','缩短','危险重现','失跟','暂停','结束','播放端取消','固定足位偏差'):
        b=deepcopy(a)
        trail=[]
        acks=[]
        if mode in ('先起播','缩短','危险重现','失跟','暂停','结束','固定足位偏差'):
            acks.append(b.s.ack(4760,rid,'started'))
        if mode=='播放端取消':
            acks.append(b.s.ack(4760,rid,'cancelled'))
        for j in range(9,19):
            t=round(4.2+j/15,8)
            # 刚收到恢复句后相同足位持续不动。仅把本次估计支点向前偏 1 毫米，保持该偏差。
            e=(0.,.001 if mode=='固定足位偏差' else 0.)
            ctrl={'暂停':'pause','结束':'end'}.get(mode)
            q=b.step(9+j,t,0.,0.,boxes=(FULL,) if mode=='危险重现' else (),review=True,
                     limit=11.00 if mode=='缩短' else 45.,error=e,control=ctrl,loss=mode=='失跟')
            trail.append(q)
            if j==10 and mode=='延后起播':
                acks.append(b.s.ack(4910,rid,'started'))
            if j==12 and mode!='到期':
                acks.append(b.s.ack(5050,rid,'completed'))
            if j==16 and mode=='到期':
                acks.append(b.s.ack(5290,rid,'completed'))
        result[mode]=dict(trace=trail,acks=acks)
    return dict(initial=initial,issued=r,modes=result)

def get(k):return {'fork':fork,'pace':pace,'resume':recovery}[k]()
if __name__=='__main__':
    tasks=sys.argv[1:] or ['fork','pace','resume']
    with ProcessPoolExecutor(max_workers=3) as pool:
        print(json.dumps(dict(zip(tasks,pool.map(get,tasks))),ensure_ascii=False,indent=2))


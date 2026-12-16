"""预期：同一条真实慢走路径、同一截止，原本来不及通过，增加测量误差不能当成实际加速。
保留常速、充足期限、短期限、等幅独立噪声与连续同偏差对照。"""
from 复核输入 import *
from concurrent.futures import ProcessPoolExecutor

def trial(hz):
    times=list(schedule(str(hz),13.2))
    p=points('C02_right')
    c=Session()
    pre=[]
    for i,t in times:
        if t>13.8:break
        q=c.step(i,t,*at(p,t),boxes=(BOX,),active=t>=4.2)
        if t>=4.2:pre.append(q)
    assert not summary(pre)['rejected']
    records=[]
    for v in (.2,.35):
        a=deepcopy(c)
        tail=[]
        for i,t in times:
            if t<=13.8:continue
            if i>=times[-2][0]:break
            tail.append(a.step(i,t,0.,4.49+v*(t-13.8),boxes=(BOX,)))
        assert not summary(tail)['rejected']
        prev_i,prev_t=times[-2]
        last_i,last_t=times[-1]
        def point(node,i,t,which,amp,until):
            z=4.49+v*(t-13.8)
            return node.step(i,t,0.,z,boxes=(BOX,),mode=which,mm=amp,seed=13000+i,until=until)
        b=deepcopy(a)
        previous=point(b,prev_i,prev_t,'clean',0,45.)
        assert previous['status']=='可通行' and not previous['rejoined']
        modes=[('clean',0,0),('noise',0,3),('end_offset',0,-1),('end_offset',0,-2),('end_offset',0,-3),
               ('end_offset',0,-6),('end_offset',0,3),('end_offset',-3,-3),('end_missing',0,0),
               ('all_offset',0,-3),('side_conflict',0,6)]
        for mode,before,amp in modes:
            if before:
                branch=deepcopy(a)
                prior=point(branch,prev_i,prev_t,mode,before,45.)
            else:
                branch=b
                prior=previous
            for limit in ([22.5,23.1,45.] if (mode=='clean' or amp==-3 and mode=='end_offset' and not before) else [22.5]):
                r=point(deepcopy(branch),last_i,last_t,mode,amp,limit)
                need=last_t+.02+(B+.38+R)/v+1.15
                assert r['seq']==last_i and abs(r['true_velocity'][1]-v)<1e-6
                records.append(dict(speed=v,limit=limit,prev_mm=before,prev_status=prior['status'],prev_sha=prior['depth_sha'],
                    true_end=need,budget_violation=need>=limit and r['status']=='可通行',last=r))
    return dict(hz=hz,prefix=summary(pre),rows=records)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        print(json.dumps(list(pool.map(trial,(15,30))),ensure_ascii=False,allow_nan=False,indent=2))

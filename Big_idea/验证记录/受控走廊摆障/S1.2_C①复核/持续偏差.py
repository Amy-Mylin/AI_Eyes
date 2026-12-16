"""原 C02 的 22.5 秒截止对照。初始位姿有固定偏差，进入中线后再匀速漂移。实际轨迹和原深度图均不动。
与开发用例一致，最后一帧才缩短静态保证期，拒绝后不使用后续动作判成功。
"""
from 现场模拟 import *
from concurrent.futures import ProcessPoolExecutor
def trial(args):
    hz,offset=args
    ticks=list(schedule(hz,13.2))
    p=points('C02_right')
    c=Audit(True)
    prefix=[]
    for i,t in ticks:
        if t>13.4: break
        r=c.step(i,t,*at(p,t),error=(0.,-offset),boxes=(BOX,),active=t>=4.2)
        if t>=4.2: prefix.append(r)
    results=[]
    for v in (.20,.35):
        b=deepcopy(c)
        rows=[]
        for i,t in ticks:
            if t<=13.4:continue
            x,z=at(p,t) if t<=13.8 else (0.,4.49+v*(t-13.8))
            bias=float(np.interp(t,[13.4,14.2],[-offset,offset]))
            q=b.step(i,t,x,z,error=(0.,bias),boxes=(BOX,),limit=22.5 if i==ticks[-1][0] else 45.)
            rows.append(q)
        distance=B+.38+R
        results.append(dict(speed=v,offset=offset,first=summary(prefix+rows)['first'],prior_rejections=summary(prefix+rows[:-1])['rejects'],
                    sha=[r['sha'] for r in rows],pre_join=[r['seq'] for r in rows[:-1] if r['rejoined']],
                    true_need=14.22+distance/v+1.15,final=q))

    return dict(profile=hz,results=results)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        items=list(pool.map(trial,[(h,v) for h in ['15','30'] for v in (0.,.025)]))
        for a,b in zip(items[::2],items[1::2]):
            assert a['results'][0]['sha']==b['results'][0]['sha']
        print(json.dumps(items,ensure_ascii=False,indent=2))



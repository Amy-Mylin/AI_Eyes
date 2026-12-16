"""复放整段关收紧的 C02/C06。与原回归逐个比对 seq、曝光时刻和 Z16 散列。"""
from 现场模拟 import *
from concurrent.futures import ProcessPoolExecutor

def trial(args):
    name,hz,source=args
    p=points(name)
    c=Audit(False)
    normal=[]
    alt=[]
    ref=[json.loads(line) for line in (source/f'{name}_{hz}.jsonl').read_bytes().splitlines()]
    for i,t in schedule(hz,(len(p)-1)*.4):
        x,z=at(p,t)
        if name=='C02_right' and t>13.8:
            if not alt:
                slow=deepcopy(c)
            r=slow.step(i,t,0.,4.49+.2*(t-13.8),boxes=(BOX,))
            alt.append(r)
        row=c.step(i,t,x,z,boxes=(BOX,),active=t>=4.2)
        if t>=4.2:
            a=ref[len(normal)]
            assert (i,t,row['sha'])==(a['seq'],a['t'],a['sha'])
            normal.append(row)
    assert len(normal)==len(ref)
    changes=[[a['seq'],a['status'],r['status']] for a,r in zip(ref,normal) if a['status']!=r['status']]
    res=dict(case=name,hz=hz,ideal_rejections=sum(a['status']!='可通行' for a in ref),strict=summary(normal),changed=changes,
        joined_ideal=[a['seq'] for a in ref if a['rejoined']],same_input=len(ref))
    if alt:
        res['slow_tail']=summary(alt)
        res['after']=c.step(i+1,t+.2,x,z,boxes=(BOX,))
    return res

if __name__=='__main__':
    jobs=[(n,hz,Path(sys.argv[1])) for n in ('C02_right','C06_stop_margin') for hz in ('2.5','15','30','irregular','drop')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        print(json.dumps(list(pool.map(trial,jobs)),ensure_ascii=False,indent=2))


"""只取本机复跑的帧与当时状态，另算墙界和扫过的格。"""
from 反例 import *
def cold():
    # 方形扫掠与网格相交等价于中心线经过向外扩展 R 的格。分别算正向和实际全方向并集。
    c=Run('cold',())
    result={}
    for i,(yaw,pitch) in enumerate([(0,p) for p in (14,10,20,30,40,50,55,50,40,30,20,14,14)]
                +[(0,-10),(40,-10),(-40,-10),(40,25),(-40,25),(0,14)],1):
        r=c.step(yaw=yaw,pitch=pitch)
        if i not in (1,13,19):
            continue
        m=c.agent.space
        x,z=m.x,m.z
        start=(abs(x)<=R+.05)&(abs(z)<=R+.05)
        straight=start|((abs(x)<=R+.05)&(z>=0)&(z<=r['stop_budget_m']+R+.05))
        fan=start.copy()
        for p in r['stop']['probes']:
            lo=np.zeros_like(x)
            hi=np.ones_like(x)
            valid=np.ones_like(x,dtype=bool)
            for axis,d in zip([x,z],p['end']):
                if abs(d)<1e-9:
                    valid&=abs(axis)<=R+.05
                else:
                    a=(axis-R-.05)/d
                    b=(axis+R+.05)/d
                    lo=np.maximum(lo,np.minimum(a,b))
                    hi=np.minimum(hi,np.maximum(a,b))
            fan|=valid&(lo<=hi)
        def count(mask):
            details={}
            for k,band in m.bands.items():
                missing=mask&~(m.expiry[:,:,band]>r['now']).all(axis=2)
                details[k]=dict(n=int(missing.sum()),x=sorted(set(x[missing].round(2))),z=sorted(set(z[missing].round(2))))
            return dict(cells=int(mask.sum()),missing=details)
        result[i]=dict(start=count(start),new=count(straight&~start),fan_extra=count(fan&~straight),
            fan=int(fan.sum()),status=r['status'],weakest=r['stop']['weakest'],probe_count=len(r['stop']['probes']))
    return result

def check(out):
    result={}
    def load(p):return list(map(json.loads,p.read_bytes().splitlines()))
    for name in ('C06_stop_margin','C02_right'):
        old={r['seq']:r for r in json.loads((base/f'S1.1/旧版15_{name}.json').read_bytes())}
        for hz in ('2.5','15','30','irregular','drop'):
            key=name+'_'+hz
            rs=load(out/'复验'/(key+'.jsonl'))
            changes=[r['seq'] for r in rs if hz=='15' and old[r['seq']]['status']!=r['status']]
            detail=[]
            for r in rs:
                seq=r['seq']
                if name.startswith('C06') and r['t']>5.4:
                    x=.375*(r['t']-5.)
                    budget=B+.75*max(0.,r['t']-previous+.02-.25)
                    assert abs(budget-r['stop_budget_m'])<1e-7 and abs(r['center'][0]-x)<1e-4
                    margin=1.50-x-R
                    detail.append(dict(seq=seq,now=r['now'],x=x,current_margin=margin,budget=budget,
                        outer=x+R+.6*budget,status=r['status'],hit=r['stop'].get('hit'),
                        events=[e['data'].get('text','撤销') for e in r['output']['events']]))
                previous=r['t']
            result[key]=dict(n=len(rs),changes=changes,stops=[r['seq'] for r in rs if r['status']!='可通行'],
                joins=[[r['seq'],r['now'],r['center']] for r in rs if r['rejoined']],
                along=next((r['seq'] for r in rs if r['along']),None),
                passed=sum(r['passed'] for r in rs),permission=sum(r['permission'] for r in rs),
                wall_conflicts=[r['seq'] for r in detail if r['outer']>=1.5 and r['status']=='可通行'],
                detail=detail)
            if name.startswith('C02'):
                after=load(out/'复验'/(key+'_after.jsonl'))[0]
                result[key]['after']=[after[k] for k in ('seq','now','status','reason','proposal')]
    offset=json.loads((out/'横移误差复验.json').read_bytes())
    assert all(a['input_pose']==b['input_pose'] for a,b in zip(offset['normal'],offset['biased']))
    result['offset']={k:[[r['seq'],r['status'],r['stop']['status']] for r in rs] for k,rs in offset.items()}
    return result

if __name__=='__main__':
    print(json.dumps(dict(cold=cold(),runs=check(Path(sys.argv[1]))),ensure_ascii=False,indent=2))


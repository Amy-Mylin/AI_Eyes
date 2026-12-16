"""整趟按原节拍运行，只在原 C02 最后一段降低速度并延长中线观察。"""
from 反例 import *
from rates import schedule
from concurrent.futures import ProcessPoolExecutor
def trial(hz):
    c=Run('slow',(BOX,))
    points=[]
    for line in (base/'S1/C02_right.jsonl').read_bytes().splitlines():
        mat=np.asarray(json.loads(line)['source']['pose'])
        points.append((mat[:3,3]-.11*mat[:3,2])[[0,2]])
    log=[]
    for seq,t in schedule(str(hz),14.8):
        if t<=13.8:
            k=(t-1)/.4
            i=int(k)
            x,z=points[i]+(points[i+1]-points[i])*(k-i)
        else:
            x,z=0.,4.49+.2*(t-13.8)
        if t<4.2:
            raw,pose=render(c.boxes,x,z)
            r=c.agent.consume(seq=seq,t=t,now=t+.02,deadline=t+.5,key=('slow','sim-Z16',1),
                    raw=raw,pose=pose,up=[0,1,0],confirmed=[0,0,1],scene_until=45.,
                    digest=hashlib.sha256(raw.tobytes()).hexdigest(),active=False)
            c.output.step(r)
        else:
            r=advance(c,seq,t,x,z)
            log.append(r)
            if r['joined'] or r['status']!='可通行':
                break
    return dict(hz=hz,n=len(log),stops=[r['seq'] for r in log if r['status']!='可通行'],
        joined=[r['seq'] for r in log if r['joined']],passed=sum(r['passed'] for r in log),
        sample=[r for r in log if r['events'] or r['seq']==log[-1]['seq'] or abs(r['now']-14.22)<1e-6])
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        print(json.dumps(list(pool.map(trial,(2.5,15,30))),ensure_ascii=False,indent=2))


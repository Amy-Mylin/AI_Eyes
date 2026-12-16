"""真实决策入口的合成验证。先形成受阻、移除、停稳、复查和恢复，再试失去端墙、重获观测、超时与继续移动。"""
from pathlib import Path
import sys,json
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'S1.3_C①复核'))
from 复核输入 import Session,FULL,np,render

def run():
    c=Session()
    for i,z in enumerate(np.linspace(-2.2,0.,9),1):
        q=c.step(i,round(1+(i-1)*.4,3),0.,float(z),boxes=(FULL,),active=i>=9)
    first=q
    for j in range(1,9):
        q=c.step(9+j,round(4.2+j/15,8),0.,0.,boxes=(FULL,) if j<6 else (),review=j>=6)
    event=q['current']
    assert q['at_rest'] and event and q['status']=='可通行'
    due=c.output.watch[1]
    groups={}
    for mode in ('无干扰','一帧缺轴','微移时缺轴','重新堵塞','外部计时','随帧计时'):
        b=deepcopy(c)
        acks=[b.output.ack(4760,event,'started')]
        timers=[]
        if mode=='外部计时':
            assert not b.output.expire(due-1)
            timers=b.output.expire(due)
        trail=[]
        for j in range(11 if '计时' in mode else 9,24):
            z=.01 if mode=='微移时缺轴' and j>=9 else 0.
            error=render((),0,0)[1][2,3]-render((),0,z)[1][2,3]
            # 仅一帧末端墙缺测。之后恢复原地观察，不再次给出独立重启信号。
            r=b.step(9+j,round(4.2+j/15,8),0.,z,error=(0.,error),
                mode='end_missing' if '缺轴' in mode and j==9 else 'clean',
                boxes=(FULL,) if mode=='重新堵塞' else (),review=False)
            trail.append(r)
            if j==12:acks.append(b.output.ack(5050,event,'completed'))
        if '缺轴' in mode:
            for j in (24,25,26):
                trail.append(b.step(9+j,round(4.2+j/15,8),0.,z,error=(0.,error),review=True))
        groups[mode]=dict(acks=acks,timers=timers,rows=trail)
    return dict(first=first,issued=q,due=due,groups=groups)

if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2,default=lambda v:v.item()))

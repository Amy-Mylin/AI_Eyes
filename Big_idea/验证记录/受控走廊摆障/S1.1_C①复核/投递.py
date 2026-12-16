"""独立检查撤销边界与 C04 恢复。输出只有静音消息及回执。"""
from 反例 import *
from scenes import FULL

def race(delay):
    # 队列过期，只有确认后采集的帧可重发。唯一变化是清队列确认时刻。
    sink=SilentOutput('race')
    handle=sink.core.handle
    held=[]
    def hold(m):
        if m['type']=='output.cancel.result' and not held and delay:
            held.append(m)
            return []
        return handle(m)
    sink.core.handle=hold
    def risk(i,t):
        return sink.step(dict(seq=i,t=t,now=t+.02,deadline=t+.5,priority='emergency',
                  reason='堵塞',risk_id='same',proposal='停下。'))
    start=risk(1,1.)
    timer=sink.expire(1500)
    before=risk(2,1.53)
    late=sink.ack(1551,start['current'],'completed')
    if held:
        handle(dict(held[0],timestamp_mono_ms=1560))
    crossed=risk(3,1.55)
    new=risk(4,1.57)
    return dict(start=start,timer=timer,before=before,late=late,crossed=crossed,new=new)

def resume(hz):
    # C04 堵塞，原地停稳 0.4 秒后移除。通路持续有效时恢复句应有送达机会。
    c=Run('resume',(FULL,)).approach()
    c.step()
    out=[]
    for j in range(1,round(.4*hz)+1+round(.8*hz)):
        t=round(4.2+j/hz,8)
        if j>=round(.4*hz):
            c.boxes=()
        raw,pose=render(c.boxes,0,0)
        r=c.agent.consume(seq=9+j,t=t,now=t+.02,deadline=t+.5,key=('resume','sim-Z16',1),
            raw=raw,pose=pose,up=[0,1,0],confirmed=[0,0,1],scene_until=45.,
            digest=hashlib.sha256(raw.tobytes()).hexdigest(),stationary_review=not c.boxes)
        state=c.output.step(r)
        out.append(dict(seq=9+j,t=t,now=r['now'],review=r.get('stationary_review'),status=r['status'],
                 proposal=r['proposal'],reason=r['reason'],output=state))
    return out

def delivered(ms):
    # 相同的恢复时间线，仅变更播放端是否在下一帧前完播。
    sink=SilentOutput('resume-control')
    def send(i,t,proposal):
        return sink.step(dict(seq=i,t=t,now=t+.02,deadline=t+.5,priority='navigation',
            reason='正常',status='可通行',proposal=proposal))
    a=send(1,1.,'通路已重新确认，可以继续。')
    start=sink.ack(1030,a['current'],'started')
    if ms<=1087:
        done=sink.ack(ms,a['current'],'completed')
    b=send(2,1.+1/15,None)
    if ms>1087:
        done=sink.ack(ms,a['current'],'completed')
    return [a,start,b,done,send(3,1.+2/15,None)]

if __name__=='__main__':
    print(json.dumps(dict(race=[race(False),race(True)],resume={str(h):resume(h) for h in (2.5,15,30)},
        completion=[delivered(1086),delivered(1088)]),ensure_ascii=False,indent=2))


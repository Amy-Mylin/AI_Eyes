"""触发入口产生风险类别，静音模拟收到起播后需 200 毫秒完播的情形，以及只排队、无回执时序。
200 毫秒仅为试验值。固定输入不代表人会继续执行已经被叫停的动作。
"""
from 现场模拟 import *
def trace():
    p=points('C02_right')
    c=Audit(False)
    rows=[]
    for i,t in schedule('15',13.2):
        if i>130:break
        row=c.step(i,t,*at(p,t),boxes=(BOX,),active=t>=4.2)
        if t>=4.2:
            rows.append(dict(seq=i,now=t+.02,t=t,deadline=row['deadline'],key=('review12','sim-Z16',1),
                 risk_id=row['risk_id'],priority='emergency' if row['status']!='可通行' else 'navigation',
                 status=row['status'],proposal=row['proposal'],reason=row['reason'],sent=row['events']))
    return rows
def simulate(rows,duration=None):
    s=SilentOutput('review12')
    log=[]
    due=None
    for q in rows:
        ms=round(q['now']*1000)
        if due and due[0]<ms:
            log.append(s.ack(due[0],due[1],'completed'))
            due=None
        o=s.step(q)
        if not duration:
            assert [(a['type'],a['ms'],a['id']) for a in q['sent']]==[(e['type'],e['timestamp_mono_ms'],e['data'].get('event_id') or e['data'].get('target_event_id')) for e in o['events']]
        for e in o['events']:
            if e['type']=='output.cancel':
                event=e['data']['target_event_id']
                log.append(dict(seq=q['seq'],ms=e['timestamp_mono_ms'],id=event,cancel=True))
                if due and due[1]==event:due=None
            else:
                event=e['data']['event_id']
                log.append(dict(seq=q['seq'],ms=e['timestamp_mono_ms'],id=event,
                         risk=q['risk_id'][-1],text=e['data']['text'],attempts=o['risk']['attempts'] if o['risk'] else None))
                if duration and e['data']['priority']=='emergency':
                    log.append(s.ack(ms+1,event,'started'))
                    due=(ms+duration,event)
    return log
if __name__=='__main__':
    rows=trace()
    print(json.dumps(dict(trace=rows,queued=simulate(rows),started=simulate(rows,200)),ensure_ascii=False,indent=2))

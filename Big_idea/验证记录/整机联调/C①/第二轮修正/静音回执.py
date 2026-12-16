"""不实例化设备，不开监听。以已有合成事件检查模拟回执和适配器入口的隔离。"""
import asyncio,json,sys
from pathlib import Path
m=Path.cwd()/'A_Eyes_Online/Main_Control'
sys.path[:0]=[str(m),str(m/'wearable_session')]
from wearable_session.joint import JointQueue
from verify_stationary_stop import StationaryStopAdapter,FakeConversation

def test(case):
    queue=JointQueue('control')
    queue.propose('路线已确认。',1000,1080,priority='navigation',state_id='control-0',source='synthetic',reason='check')
    event=queue.pending['event_id']
    if case=='撤后回执':queue.cancel(1001,'cancelled')
    response=queue.ack('unknown' if case=='错误编号' else event,'started',
                       {'早于提交':999,'已到期':1080}.get(case,1002))
    return dict(accepted=response,last=queue.records[-1])
async def verify():
    result={}
    for fixture in (False,True):
        c=FakeConversation()
        a=StationaryStopAdapter(c,fixture=fixture,clock_ms=lambda:1000)
        try:
            if fixture: r=await a.on_verified_emergency('test',1400,'停下。')
            else:r=await a.inject_fixture('test',1400)
        except RuntimeError as e:r=dict(accepted=False,error=str(e))
        assert not r['accepted'] and not c.player.actions
        result['fixture_to_formal' if not fixture else 'formal_to_fixture']=r
        await a.stop()
    return result
if __name__=='__main__':
    print(json.dumps(dict(queue={k:test(k) for k in ('正常','错误编号','撤后回执','已到期','早于提交')},
                          adapter=asyncio.run(verify())),ensure_ascii=False,indent=2))

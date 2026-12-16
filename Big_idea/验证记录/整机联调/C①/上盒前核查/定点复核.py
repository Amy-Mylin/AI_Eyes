"""只在本机运行已锁定的联调、旧反例与假播放器；不调用服务入口。"""
from pathlib import Path
import sys,json,hashlib,asyncio,runpy
from unittest.mock import patch
from copy import deepcopy
def guard(event,args):
    if (event in ('socket.connect','socket.bind') and args[1][0] not in ('127.0.0.1','::1')) or (event=='import' and args[0] in ('pyaudio','pyrealsense2','sounddevice','guidance_priority')):
        raise RuntimeError('仅本机隔离')
sys.addaudithook(guard)
here=Path(__file__).resolve().parent
old=here.parent/'第二轮修正'
a=Path('A_Eyes_Online')
m=a/'Main_Control'
w=m/'wearable_session'
two=a/'联网链路测试/整机联调/上盒前核查'
three=a/'联网链路测试/短路线导航/上盒前核查'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
original=runpy.run_path(str(old/'独立对照.py'))
ack=runpy.run_path(str(old/'静音回执.py'))
joint=original['joint'];src=original['src'];check=original['checked']
import verify_second_round_fix as b2
def runtime():
    target=check.check_receipts
    calls=[]
    def watch(f,action,ret):
        if action=='call' and f.f_code is target.__code__:
            calls.append([f.f_locals['location']['frame_id'],f.f_locals['synthetic']])
    sys.setprofile(watch)
    try:r=joint.run_joint()
    finally:sys.setprofile(None)
    assert r==read(two/'当前检查器短联跑.json') and not r['movement_permission'] and not r['live_actionable']
    assert sha(Path(target.__code__.co_filename))==r['source_sha256']['route_check']['sha256']
    assert len(calls)==7 and calls[:2]==[['f00069',False],['f00070',False]]
    assert all(v['task_reason']=='body_direction_unverified' and not v['actionable'] for v in r['real_capture'])
    assert all(not v['live_actionable'] and not v['movement_permission'] for v in r['synthetic'])
    return dict(calls=calls,checker=sha(Path(target.__code__.co_filename)),real=r['real_capture'],queue=len(r['queue']),
                synthetic=[(v['stage'],v.get('actionable'),v.get('task_reason')) for v in r['synthetic']])
def extra(label):
    # 仅在第二个控制帧交接后扰动一个字段；原身体朝向和路线都为正 Z。
    base=src.build_receipts
    detail={}
    def edit(loc,req=None,*,observation=None):
        v=base(loc,req,observation=observation)
        if loc['frame_id']=='control-0.5':
            s=v['spatial']
            if label=='通路轴反向':s['direction_route']=[0.,0.,-1.]
            elif label=='缺通路轴':s.pop('direction_route')
            elif label=='通路长度为零':s['path_check']['distance_m']=0.
            elif label=='通路穿越早于停步':s['path_check']['through_ms']=s['observed_ms']
            elif label=='恰到截止':s['static_until_ms']=s['path_check']['through_ms']
            elif label=='停步取代通路来源':s['source_ref']='synthetic-control-only:body'
            elif label=='签发过期':s['valid_until_ms']=loc['rgb_timestamp_ms']
            detail.update(spatial=deepcopy(s),body=v['body_forward_route'])
        return v
    with patch.object(src,'build_receipts',edit):r=joint.run_joint()
    second=r['synthetic'][1]
    assert r['synthetic'][0]['actionable'] and not second['live_actionable'] and not second['movement_permission']
    return dict(detail,logical=second['actionable'],why=second['task_reason'],diag=second['receipt_diagnostics']['spatial'],
                events=[[v['type'],v['data'].get('text')] for v in r['queue'] if v.get('timestamp_mono_ms')==1050])
async def race(switch,fails):
    # 等待 interrupt 时换会话。正常返回和异常返回唯一差异为最后一行是否抛错。
    conv=original['FakeConversation']()
    conv.run_id='first'
    old=conv.player
    original_interrupt=conv.interrupt
    entered=asyncio.Event();release=asyncio.Event()
    async def gate(*args,**kwargs):
        await original_interrupt(*args,**kwargs)
        entered.set();await release.wait()
        if fails:raise RuntimeError('isolated interrupt failure')
    conv.interrupt=gate
    adapter=original['StationaryStopAdapter'](conv,fixture=True,clock_ms=lambda:1000)
    task=asyncio.create_task(adapter.inject_fixture('old',1400))
    await asyncio.wait_for(entered.wait(),2)
    if switch:
        conv.player=original['FakePlayer']()
        conv.player.rid='other-session-prompt'
        conv.run_id='second';conv.generation+=1
    release.set()
    result=await asyncio.wait_for(task,2)
    data=dict(switched=switch,failure=fails,result=result,old_actions=list(old.actions),new_actions=list(conv.player.actions) if switch else None,
        pending=adapter.pending is not None,active=adapter.active is not None)
    await adapter.stop()
    return data
async def run():
    rec=runtime()
    ref=read(three/'验证输出.json')
    orig=[original['inject'](i['test']) for i in ref['c1_injected_cases']]
    assert orig==ref['c1_injected_cases'] and orig[0]['logical_candidate'] and not any(v['logical_candidate'] for v in orig[1:])
    for r in orig[1:]:
        assert [e['kind'] for e in r['events']]==['output.cancel','guidance.event'] and r['events'][1]['priority']=='emergency'
    cases=[await original['replace'](k) for k in ('正常替代','取消新事件','等待中到期','结束','等待锁时更换会话')]
    assert json.loads(json.dumps(cases))==read(here.parents[1]/'B②/上盒前核查/C①等锁全例最终.json')
    queued={k:ack['test'](k)['accepted'] for k in ('正常','错误编号','撤后回执','已到期','早于提交')}
    assert sum(queued.values())==1 and queued['正常']
    flip=b2.ack_order_case()
    variants={k:extra(k) for k in ('正常','恰到截止','签发过期','停步取代通路来源','通路轴反向','缺通路轴','通路长度为零','通路穿越早于停步')}
    races=[await race(a,b) for a in (False,True) for b in (False,True)]
    return dict(runtime=rec,original=orig,locks=cases,ack=queued,ordering=flip,active_swap=await b2.active_session_changed_case(),variants=variants,races=races,
        failed_variants=[k for k,r in variants.items() if (k=='正常')!=r['logical']],wrong_session_action=[x for x in races if x['new_actions']])
if __name__=='__main__': print(json.dumps(asyncio.run(run()),ensure_ascii=False,indent=2))


"""使用实际联合入口及独立内存假播放器。仅改变合成输入，不向设备或正式会话提交。"""
import asyncio,hashlib,json,sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch
def guard(event,args):
    if (event in ('socket.connect','socket.bind') and args[1][0] not in ('127.0.0.1','::1')) or (event=='import' and args[0] in ('pyaudio','pyrealsense2','sounddevice','guidance_priority')):
        raise RuntimeError('仅本机隔离测试')
sys.addaudithook(guard)
root=Path.cwd()
m=root/'A_Eyes_Online/Main_Control'
sys.path[:0]=[str(m),str(m/'wearable_session')]
from wearable_session import joint
from verify_stationary_stop import FakeConversation,FakePlayer,StationaryStopAdapter
from short_route import checked
from corridor import route_evidence as src
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def runtime():
    target=checked.check_receipts
    calls=[]
    def watch(f,event,arg):
        if event=='call' and f.f_code is target.__code__:
            calls.append([f.f_locals['location']['frame_id'],f.f_locals['synthetic']])
    sys.setprofile(watch)
    try:r=joint.run_joint()
    finally:sys.setprofile(None)
    path=Path(target.__code__.co_filename)
    assert sha(path)==r['source_sha256']['route_check']['sha256'] and len(calls)==7
    assert r==json.loads((root/'A_Eyes_Online/联网链路测试/整机联调/第二轮修正/当前依赖短联跑.json').read_bytes())
    return dict(loaded=path.relative_to(root).as_posix(),hash=sha(path),calls=calls,real=[q['task_reason'] for q in r['real_capture']])
def inject(label):
    original=src.build_receipts
    def change(loc,request=None,*,observation=None):
        selected=loc['frame_id']=='control-0.5'
        if selected and label=='构建前未知来源':
            observation['spatial']['source_ref']='unknown-origin'
        q=original(loc,request,observation=observation)
        if selected:
            b,s=q['body_evidence'],q['spatial']
            if label=='未验证':b['verified']=False
            if label=='无来源':s.pop('source_ref')
            if label=='来源被换':s['source_ref']='unknown-origin'
            if label=='证据类型被换':s['evidence_mode']='unrecognized'
            if label=='回执自称可实机':s['live_actionable']=True
            if label=='停步无原证据':s.pop('stop_check')
            if label=='停步不在时限':s['stop_check']['in_time']=False
            if label=='静态期限冲突':s['static_until_ms']=loc['rgb_timestamp_ms']-1
            if label=='通路检查受阻':s['path_check']['status']='受阻'
        return q
    with patch.object(src,'build_receipts',change):
        r=joint.run_joint()
    first,second=r['synthetic'][:2]
    assert first['actionable'] and not second['live_actionable'] and not second['movement_permission']
    row=second['receipt_diagnostics']
    events=[dict(kind=x['type'],priority=x['data'].get('priority'),reason=x.get('reason'),text=x['data'].get('text'))
        for x in r['queue'] if x.get('timestamp_mono_ms')==1050]
    return dict(test=label,logical_candidate=second['actionable'],body=row['body'],space=row['spatial'],
         reason=second['task_reason'],events=events,live=False)
async def replace(mode):
    clock=[1000]; conv=FakeConversation();conv.run_id='one'
    orig_player=conv.player
    lock=asyncio.Event();release=asyncio.Event()
    original=conv.interrupt
    async def interrupt(*args,**kwargs):
        await original(*args,**kwargs)
        if not lock.is_set():
            lock.set()
            await release.wait()
    conv.interrupt=interrupt
    adapter=StationaryStopAdapter(conv,fixture=True,clock_ms=lambda:clock[0])
    old=asyncio.create_task(adapter.inject_fixture('first',1400))
    await asyncio.wait_for(lock.wait(),2)
    new=asyncio.create_task(adapter.inject_fixture('second',1450))
    await asyncio.sleep(0)
    assert adapter.pending['event_id']=='second'
    cancelled=None
    if mode=='取消新事件':cancelled=adapter.cancel_verified('second')
    if mode=='等待中到期':clock[0]=1450
    if mode=='结束':await adapter.stop()
    if mode=='等待锁时更换会话':
        conv.player=FakePlayer()
        conv.player.rid='other-session-prompt'
        conv.run_id='two'
        conv.generation+=1
    release.set()
    a,b=await asyncio.wait_for(asyncio.gather(old,new),2)
    current=conv.player
    report=dict(mode=mode,first=a,second=b,cancelled=cancelled,
        first_actions=list(orig_player.actions),other_actions=list(current.actions) if current is not orig_player else [],
        pending_after_result=(adapter.pending or {}).get('event_id'),trace=list(adapter.trace))
    await adapter.stop()
    return report
async def main():
    report=dict(runtime=runtime())
    cases=('正常','未验证','无来源','构建前未知来源','来源被换','证据类型被换','回执自称可实机','停步无原证据','停步不在时限','静态期限冲突','通路检查受阻')
    report['handoff']=[inject(q) for q in cases]
    report['lock']=[await replace(q) for q in ('正常替代','取消新事件','等待中到期','结束','等待锁时更换会话')]
    return report
if __name__=='__main__':
    print(json.dumps(asyncio.run(main()),ensure_ascii=False,indent=2))


"""两份模拟声纹、相同文字，走联网版候选的完整收音分流与计时静音播放器。"""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace


async def verify(runtime, stage):
    sys.path.insert(0,str(runtime))
    import server
    import numpy as np
    from aiohttp import ClientSession, web
    from config import MODEL, PORT, WORK
    from conversation import Conversation
    from intent import classify
    from local_speech import Utterance
    from media import Player
    from voice_prompts import load_prompts
    from wearer_voice import Profiles, WearerGate, unit_vector
    import wearer_voice

    root=Path(tempfile.mkdtemp(prefix='synthetic-profiles-',dir=stage))
    store=Profiles(root)
    a,b=np.eye(2,192,dtype=np.float32)
    a2=a.copy();a2[2]=.04
    b2=b.copy();b2[3]=.04

    class Encoder:
        model_id = 'synthetic-v1'
        dimension = 192
        def __init__(self):
            self.vectors=[a]
            self.wait=None
        def embed(self,pcm):
            assert pcm
            if self.wait:
                self.wait[0].set()
                if not self.wait[1].wait(timeout=4):
                    raise RuntimeError('test release missing')
            vector=self.vectors[0]
            if len(self.vectors)>1:self.vectors.pop(0)
            return vector

    encoder=Encoder()
    store.register('A',encoder.model_id,[a,a2])
    store.register('B',encoder.model_id,[b,b2])
    store.select('A')
    store=Profiles(root)
    original=store.current()
    for bad in ([np.zeros(192)], [np.full(192,np.nan)], [a,np.ones(3)], [a]*6):
        try:store.register('A',encoder.model_id,bad,replace=True)
        except ValueError:pass
        else:raise AssertionError('坏特征被写入')
    assert store.still_current(original)
    try:store.register('同一模板的副本',encoder.model_id,[a,a2])
    except ValueError:pass
    else:raise AssertionError('同一份模板被用于两个不同的人')
    try:store.select('absent')
    except ValueError:pass
    else:raise AssertionError('选择了不存在的档案')
    listing=json.loads(subprocess.check_output([sys.executable,'-B',str(runtime/'wearer_voice.py'),
            '--profiles',str(root),'list']).decode())
    assert listing=={'profiles':['A','B'],'selected':'A'}
    assert root.stat().st_mode&0o077==0 and store.path.stat().st_mode&0o077==0
    gate=WearerGate(store,encoder,.75)
    assert classify('小撸停一', during_playback=True, verified_wearer=True).intent=='stop_speech'
    assert classify('小路请限停一', during_playback=True, verified_wearer=True).intent=='stop_speech'
    for word in ('小撸停一','小鹿停一'):
        assert classify(word, during_playback=True).intent!='stop_speech'
        assert classify(word, verified_wearer=True).intent!='stop_speech'
    for word in ('小鹿听一下','小路请限停一是什么意思','小撸停一是什么意思','他说小鹿停一下','小鹿不要停止播报','“小撸停一”'):
        assert classify(word,during_playback=True,verified_wearer=True).intent!='stop_speech'
    prompts=load_prompts(WORK/'models/local_voice',MODEL)
    results=[]
    class FakeCloud:
        picture=None
        def __init__(self):
            self.calls=0
        async def ask(self,pcm,picture,previous,handle):
            self.calls+=1
            await handle({'type':'routed_to_cloud'})
            return True

    async def case(label, vector, words, expected, *, busy=True, local=False,
                   ms=1100, other_windows=(), side_effect=None, drain=False):
        events=[]
        entered=asyncio.Event()
        final=asyncio.Event()
        async def notify(event):
            events.append(dict(event,probe_mono=time.monotonic()))
        class Mic:
            async def chunks(self):
                yield bytes(3200)
                entered.set()
                await final.wait()
                yield bytes(3200)
                await asyncio.Event().wait()
        c=Conversation(Mic(),notify,fixture=True)
        c.wearer=gate
        c.player=Player(None,muted=True)
        c.prompts=prompts
        c.cloud=FakeCloud()
        c.visual_subject='prior object'
        c.vision=False
        previous_id='playing-'+label
        if busy:
            c.active_id=previous_id
            c.local_id=previous_id if local else None
            c.player.push(previous_id,prompts['clarify_safety'])
            c.player.finish(previous_id)
        encoder.vectors=[vector,*other_windows]
        encoder.wait=(threading.Event(),threading.Event()) if side_effect else None
        timings={}
        class Speech:
            phase=0
            def accept(self,_):
                self.phase+=1
                if self.phase==1:
                    self.profile=gate.begin()
                    return [('onset',None),('partial',words[:2])]
                pcm=b'\x01\x00'*(16*ms)
                job=gate.submit(self.profile,pcm)
                timings['final']=time.monotonic()
                return [('final',Utterance(words,pcm,timings['final'],ms,job))]
        c.speech=Speech()
        listener=asyncio.create_task(c.listen())
        try:
            await asyncio.wait_for(entered.wait(),2)
            assert not any(e['type']=='partial_text' or e['type']=='interrupt' for e in events)
            if busy:assert c.player.rid==previous_id
            final.set()
            if side_effect:
                assert await asyncio.to_thread(encoder.wait[0].wait,2)
                assert c.player.rid==previous_id and not any(e['type']=='interrupt' for e in events)
                if side_effect=='emergency':
                    await c.preempt('simulated-emergency',int(time.monotonic()*1000)+450)
                else:
                    store.select(side_effect)
                encoder.wait[1].set()
            async with asyncio.timeout(5):
                while not any(e['type']=='wearer_input' for e in events):
                    if listener.done():listener.result()
                    await asyncio.sleep(.002)
            decision=next(e for e in events if e['type']=='wearer_input')
            if c.query:await c.query
            routes=[e['route'] for e in events if e['type']=='intent_selected']
            cuts=[e for e in events if e['type']=='interrupt']
            row=dict(case=label,words=words,current=store.current().person,
                     accepted=decision['accepted'],reason=decision.get('reason'),routes=routes,
                     cloud_calls=c.cloud.calls,verify_ms=decision.get('verify_ms'),
                     cut_reasons=[e.get('reason') for e in cuts])
            if expected=='stop':
                assert row['accepted'] and routes==['stop_speech'] and c.player.rid is None and c.cloud.calls==0
                cut=next(e for e in cuts if e['reason']=='voice_stop')
                assert cut['id']==previous_id
                row['final_to_queue_clear_ms']=round(1000*(cut['probe_mono']-timings['final']),2)
            elif expected=='question':
                assert row['accepted'] and routes==['cloud_chat'] and c.cloud.calls==1
                if busy:assert previous_id in c.discard
            else:
                assert not row['accepted'] and row['reason']==expected and not routes and not c.cloud.calls,row
                assert not any(e['type'] in ('user_text','partial_text','answer','cloud_routed') for e in events)
                if side_effect=='emergency':
                    assert c.player.rid is None and row['cut_reasons']==['guidance_emergency']
                else:
                    assert not cuts and c.visual_subject=='prior object'
                    if busy:assert c.player.rid==previous_id
                if drain:
                    async with asyncio.timeout(8):
                        while not (receipt:=c.player.poll()):
                            await asyncio.sleep(.025)
                    assert receipt['id']==previous_id and receipt['bytes']==receipt['rendered_bytes']
                    row['original_rendered_bytes']=receipt['rendered_bytes']
            results.append(row)
        finally:
            if encoder.wait:encoder.wait[1].set()
            listener.cancel()
            await asyncio.gather(listener,return_exceptions=True)
            c.player.clear()
            encoder.wait=None

    try:
        cmd='小鹿，停一下'
        await case('A选中_A打断本地',a,cmd,'stop',local=True)
        await case('A选中_B同句',b,cmd,'not_verified',drain=True)
        await case('A选中_A打断云端',a,cmd,'stop')
        await case('A选中_本人截短停令',a,'小撸停一','stop')
        await case('A选中_旁人截短停令',b,'小撸停一','not_verified')
        await case('A选中_旁人指定调音量',b,'小鹿请把音量调高一点','not_verified')
        await case('A选中_旁人要求看景',b,'小鹿眼前有什么','not_verified')
        await case('A选中_本人与旁人聊天',a,'我们先去吃饭','not_addressed')
        await case('A选中_旁人闲聊',b,'我们先去吃饭','not_addressed')
        await case('A选中_本人谈论动物',a,'小鹿在动物园里吃草','not_addressed')
        await case('A选中_请不要停',a,'小鹿请不要停止播报','not_addressed')
        await case('A选中_引用停令',a,'小鹿停一下这句话是什么意思','not_addressed')
        await case('A选中_未解析停令残句',a,'小鹿请那个停一','not_addressed')
        await case('A选中_模拟等量混合',unit_vector(a+b),cmd,'not_verified')
        await case('A选中_中途换说话人',a,cmd,'not_verified',ms=2200,other_windows=(a,b))
        await case('A选中_短音',a,cmd,'insufficient_audio',ms=300)
        await case('A选中_残句',a,'是一个','incomplete',busy=False)
        await case('A选中_本人带称呼换问题',a,'小鹿，今天星期几','question')
        await case('A选中_空闲自然提问',a,'今天星期几','question',busy=False)
        await case('A验证中_主控危险抢占',a,cmd,'superseded',side_effect='emergency')
        await case('A验证中_切换到B',a,cmd,'selection_changed',side_effect='B')
        await case('B选中_A同句',a,cmd,'not_verified',local=True)
        await case('B选中_B同句',b,cmd,'stop',local=True)
        await case('B选中_空闲旁人',a,'眼前有什么','not_verified',busy=False)
        assert store.current().person=='B'

        # 现场曾在本地回执完播后 22ms 检出「目前无法确」。使用同一短句和时序，
        # 同时确认紧随其后的真正原因追问仍引用原深度结果。
        trace=[]
        feed=asyncio.Queue()
        async def log(e):trace.append(e)
        class TailMic:
            async def chunks(self):
                while True:yield await feed.get()
            def obstruction(self):
                return {'status':'unknown','reason':'相机未开启'}
        class TailSpeech:
            def accept(self,value):
                return [('onset',None),('final',Utterance(value.decode(),b'',time.monotonic(),900))]
        c=Conversation(TailMic(),log,fixture=True)
        c.turn=1;c.vision=False;c.cloud=FakeCloud();c.player=Player(None,muted=True);c.prompts=prompts
        c.speech=TailSpeech()
        await c.speak_local('obstruction_unknown',1,0,time.monotonic(),query_obstruction=True)
        observe=asyncio.create_task(c.monitor())
        listen=asyncio.create_task(c.listen())
        try:
            async with asyncio.timeout(8):
                while not c.recent_phrase:await asyncio.sleep(.005)
                await asyncio.sleep(.022)
                await feed.put('目前无法确'.encode())
                while not any(e['type']=='input_ignored' for e in trace):await asyncio.sleep(.002)
                assert c.turn==1 and c.cloud.calls==0
                await feed.put('为什么无法确认'.encode())
                while not any(e['type']=='obstruction_explanation' for e in trace):
                    if listen.done():listen.result()
                    await asyncio.sleep(.002)
                explanation=next(e for e in trace if e['type']=='obstruction_explanation')
                assert explanation['source_turn']==1 and explanation['turn']==2 and c.cloud.calls==0
        finally:
            observe.cancel();listen.cancel()
            await asyncio.gather(observe,listen,return_exceptions=True)
            c.player.clear()

        # 用候选的正常网页协议选择档案。测试媒体只在此独立进程替换。
        wearer_voice.PROFILE_DIR=root
        wearer_voice.SETTINGS=root/'test-settings.json'
        try:wearer_voice.configured_gate()
        except ValueError:pass
        else:raise AssertionError('已选档案丢失配置后不应退回不核验的会话')
        wearer_voice.SETTINGS.write_text(json.dumps({'enabled':True}))
        class NoDevices:
            def close(self):pass
        class DryConversation:
            async def run(self,vision):
                await self.notify({'type':'ready','selected':store.current().person})
            def __init__(self,media,notify):
                self.notify=notify
        server.Media=NoDevices
        server.Conversation=DryConversation
        runner=web.AppRunner(server.app,access_log=None)
        await runner.setup()
        await web.TCPSite(runner,'127.0.0.1',0).start()
        try:
            base=f'http://127.0.0.1:{runner.addresses[0][1]}'
            headers={'Host':f'127.0.0.1:{PORT}','Origin':f'http://127.0.0.1:{PORT}'}
            async with ClientSession() as http:
                async with http.get(base+'/api/status',headers=headers) as res:
                    state=(await res.json())['wearer']
                    assert state=={'names':['A','B'],'selected':'B'}
                async with http.ws_connect(base+'/control',headers=headers) as ws:
                    assert (await ws.receive_json())['type']=='panel'
                    await ws.send_json({'type':'start','vision':False,'wearer':'A'})
                    assert (await ws.receive_json())['selected']=='A'
                    assert (await ws.receive_json())['type']=='stopped'
        finally:
            await runner.cleanup()
    finally:
        gate.close()
    return dict(cases=results, pass_all=True, persistence_across_process=True, web_select=True,
                partial_tail_ignored_and_next_reason_retained=True,
                samples='synthetic feature vectors and scripted final transcripts', threshold_for_fixture=.75,
                physical_input=False, actual_cloud=False, output='GStreamer timed fakesink',
                storage=str(root), permissions=oct(store.path.stat().st_mode&0o777))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    result=asyncio.run(verify(args.runtime,args.report.parent))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False))
    for row in result['cases']:print(row['case'],row['accepted'],row['reason'],row['cloud_calls'])

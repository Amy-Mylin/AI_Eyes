"""在盒上用独立进程复验普通语音撤回、当前图与正式危险优先级。仅使用计时静音输出。"""
import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace
import wave


async def verify(runtime, stage, prompt_dir):
    sys.path.insert(0, str(runtime))
    import server  # 同正式入口加载盒端依赖
    import conversation
    from cloud_voice import CloudVoice
    from config import MODEL
    from conversation import Conversation
    from guidance_priority import live_controller, receive
    from intent import classify, visual_reference
    from local_speech import LocalSpeech, Utterance
    from media import Player
    from voice_prompts import load_prompts
    from rgbd import RgbdCamera
    import numpy as np
    from queue import Queue

    report = dict(output='GStreamer timed fakesink', physical_devices_opened=False)
    prompts = load_prompts(prompt_dir, MODEL)
    cases = json.loads((stage/'intent_cases.json').read_text())['test']
    extra = {
        'local_obstruction': ['前面是不是被挡住了？','前面有东西挡住路了吗','我前面挡着东西吗'],
        'local_passage': ['这里能过吗','这条路安全吗','刚才你说前面有东西，现在我可以过去吗',
                          '刚才你说前面有东西现在我可以过去吗','能不能过'],
        'clarify_safety': ['前面行不行'], 'local_distance': ['前面离我多远'],
        'stop_speech': ['停止播报','小鹿，请先停止播放'],
        'clarify_volume': ['声音小','声音大','音量太高了'],
        'cloud_vision': ['眼前有什么','前面那扇门是什么颜色','刚才那张图里有什么','它现在是什么颜色','再看看',
                         '它现在在哪儿','你刚才说有椅子，现在它还在吗'],
        'cloud_chat': ['不要停止播报','请解释“前面能走吗”这句话的意思','这个审批可以通过吗','如果前面有障碍怎么办'],
    }
    for _, text, expected, context in cases:
        assert str(classify(text, context).intent) == expected, text
    for expected, phrases in extra.items():
        for text in phrases:
            decision = classify(text)
            assert str(decision.intent) == expected and decision.tool is None, (text, decision)
    report['routes'] = dict(existing=len(cases), additional=sum(map(len,extra.values())), expected=extra)
    for text, active, expected in [('停止播',True,'stop_speech'),('请停止播',True,'stop_speech'),
                                   ('停止播',False,'clarify_action'),('不要停止播报',True,'cloud_chat'),
                                   ('“停止播”是什么意思',True,'cloud_chat'),('停止播种',True,'cloud_chat')]:
        assert classify(text, during_playback=active).intent == expected, (text,active)

    class Source:
        scale = .001
        error = None
        def __init__(self):
            self.frames = Queue(1)

    source = Source()
    rgbd = RgbdCamera(source)
    rgb = np.zeros((480,640,3), np.uint8)
    far = np.full((480,640), 2200, np.uint16)
    box = far.copy()
    box[205:275,300:350] = 800
    pole = far.copy()
    pole[170:320,316:326] = 800
    blind = far.copy()
    blind[110:455,309:339] = 0
    seq = 0
    def feed(raw):
        nonlocal seq
        seq += 1
        source.frames.put_nowait(dict(raw=raw, rgb=rgb, observed_ns=time.monotonic_ns(), depth_frame=seq))
        return rgbd.obstruction()

    for label, raw in [('thin_pole',pole), ('blind_strip',blind), ('flat_near',np.full_like(far,800)),
                       ('no_depth',np.zeros_like(far)), ('complete_far',far), ('box',box)]:
        rgbd.surface.clear()
        for _ in range(3):
            fact = feed(raw)
        expected = {'complete_far':'clear','box':'blocked'}.get(label,'unknown')
        assert fact['status'] == expected, (label,fact)
        report.setdefault('depth',{})[label] = fact['status']
        metrics = fact['geometry']
        assert metrics['frames'] == 3 and metrics['stable_relative_near_pixels'] is not None
        if label == 'flat_near':
            assert metrics['central_near_pixels'] > 0 and metrics['relative_near_pixels'] == 0
        if label == 'thin_pole':
            assert metrics['stable_relative_near_pixels'] == 1500
        report.setdefault('geometry',{})[label] = metrics

    events = []
    async def note(e):
        events.append(dict(e, probe_time=time.monotonic()))

    def make(media):
        c = Conversation(media, note, fixture=True)
        c.prompts = prompts
        c.player = Player(None, muted=True)
        c.cloud = SimpleNamespace(picture=None)
        return c

    async def until(kind, start=0, timeout=6, **fields):
        async with asyncio.timeout(timeout):
            while True:
                for e in events[start:]:
                    if e['type']==kind and all(e.get(k)==v for k,v in fields.items()):
                        return e
                await asyncio.sleep(.012)

    async def drain_tasks(*tasks):
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def said(text):
        return Utterance(text, b'\0'*8000, time.monotonic(), 250)

    # 回放现场最终转写，覆盖本地回执和已在句首被打断的云端回答。
    class OneChunk:
        async def chunks(self):
            yield b'\0'*3200
            await asyncio.Event().wait()

    for source_label in ('local','cloud'):
        events.clear()
        c = make(OneChunk())
        c.speech = SimpleNamespace(accept=lambda _: [('onset',None),('final',said('停止播'))])
        rid = source_label + '_playing'
        c.active_id = rid
        c.local_id = rid if source_label == 'local' else None
        c.player.push(rid,prompts['clarify_safety'])
        task = asyncio.create_task(c.listen())
        try:
            route = await until('intent_selected', route='stop_speech')
            assert route['during_playback'] and c.player.rid is None and rid in c.discard
            assert c.query is None and not any(e['type'] in ('answer','cloud_routed') for e in events)
            report.setdefault('field_short_stop',{})[source_label] = dict(asr='停止播',
                route=route['route'], old_queue_cleared=True, additional_reply=False)
        finally:
            await drain_tasks(task)
            c.player.clear()

    for first, change in [('clear',None), ('clear','blocked'), ('blocked','clear')]:
        events.clear()
        media = SimpleNamespace(frame=rgbd.frame, obstruction=rgbd.obstruction)
        c = make(media)
        raw = {'clear':far, 'blocked':box}
        current = [raw[first]]
        rgbd.surface.clear()
        for _ in range(3):
            feed(current[0])
        async def stream():
            while True:
                feed(current[0])
                await asyncio.sleep(.063)
        sender = asyncio.create_task(stream())
        watch = asyncio.create_task(c.monitor())
        try:
            await c.handle_turn(said('前面挡住了吗'))
            first_id = (await until('obstruction_result', status=first))['id']
            if change:
                await asyncio.sleep(.17)
                at = time.monotonic()
                current[0] = raw[change]
                revoked = await until('obstruction_revoked', id=first_id)
                new = await until('obstruction_result', status=change)
                assert new['id'] != first_id and revoked['prior'] == first
                receipt = await until('playback_drained', id=new['id'])
                assert not any(e.get('id')==first_id and e['type']=='playback_drained' for e in events)
                report.setdefault('while_speaking',{})[first+'_to_'+change] = {
                    'revoke_after_change_ms':round(1000*(revoked['probe_time']-at)),
                    'correction':change, 'rendered_bytes':receipt['rendered_bytes']}
            else:
                receipt = await until('playback_drained',id=first_id)
                assert receipt['bytes']==receipt['rendered_bytes'] and not any(e['type']=='obstruction_revoked' for e in events)
                report.setdefault('while_speaking',{})['stable_clear_bytes']=receipt['rendered_bytes']
        finally:
            await drain_tasks(watch,sender,*c.jobs)
            c.player.clear()

    class Mic:
        def __init__(self, raw):
            self.raw = b'\0'*6400 + raw + b'\0'*64000
        async def chunks(self):
            for i in range(0,len(self.raw),3200):
                yield self.raw[i:i+3200]
                await asyncio.sleep(.1)
            await asyncio.Event().wait()

    events.clear()
    with wave.open(str(stage/'stop.wav')) as f:
        stop_pcm = f.readframes(f.getnframes())
    with wave.open('/home/mylin/Desktop/Eyes/online_realtime/tests/intent_round/samples/acceptance/1.wav') as f:
        volume_pcm = f.readframes(f.getnframes())
    conversation.PROMPT_DIR = prompt_dir
    recognizer, _ = await asyncio.to_thread(conversation.resources)
    for key, pcm in [('echo_control',volume_pcm),('voice_stop',stop_pcm)]:
        events.clear()
        c = make(Mic(pcm))
        c.vision = False
        c.speech = LocalSpeech(recognizer, 'paraformer', conversation.ASR_MODELS/'silero_vad.onnx')
        await c.speak_local('clarify_safety', c.turn, c.generation, time.monotonic())
        old = c.player.rid
        watch = asyncio.create_task(c.monitor())
        listen = asyncio.create_task(c.listen())
        try:
            if key=='voice_stop':
                cut = await until('interrupt', id=old, reason='voice_stop')
                decision = await until('intent_selected', route='stop_speech')
                assert c.player.rid is None and old in c.discard
                report[key]=dict(recognized=(await until('user_text'))['text'], route=decision['route'],
                                 old_completed=any(e['type']=='playback_drained' and e['id']==old for e in events))
                assert not report[key]['old_completed']
            else:
                await until('playback_drained',id=old)
                assert not any(e['type'] in ('tool_result','intent_selected') for e in events)
                report[key]='overlapping volume did not run a tool'
        finally:
            await drain_tasks(watch,listen)
            c.player.clear()

    # 使用冻结发布中真实的主控和发送器，独立抽象套接字只放行当前测试进程。
    release = Path((stage/'guidance_release.txt').read_text())
    sys.path.insert(0,str(release/'app/Main_Control/guidance_control'))
    from nuo_client import NuoClient
    from control import GuidanceControl
    instance='live-main-1234567890'
    clock='aieyes-monotonic-boot'
    address='\0a-eyes-probe-'+str(os.getpid())
    c = make(SimpleNamespace())
    events.clear()
    forwarded = []
    class Writer:
        def write(self, data):
            forwarded.append(json.loads(data[4:]))
        async def drain(self):
            pass
    client=NuoClient('',0,instance_id=instance,clock_id=clock,on_receipt=note)
    client.writer=Writer()
    client.ready=True
    send_copy=client._notify_ordinary_player
    client._notify_ordinary_player=lambda raw: send_copy(raw,address)
    control=GuidanceControl(instance_id=instance)
    control.clock_id,control.evidence_mode=clock,'live'
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_PASSCRED,1)
        sock.setblocking(False)
        sock.bind(address)
        assert not live_controller(os.getpid())
        reader=asyncio.create_task(receive(sock,c.preempt,lambda pid:pid==os.getpid()))
        try:
            await c.speak_local('clarify_action',0,0,time.monotonic())
            old=c.player.rid
            now=time.monotonic_ns()//1_000_000
            em=control._guidance(now,'请停步','emergency','test',now+450)
            for key,value in [('evidence_mode','synthetic'),('clock_id','wrong')]:
                send_copy(json.dumps(dict(em,**{key:value})).encode(),address)
            for data in [dict(em['data'],valid_until_mono_ms=now-1),dict(em['data'],priority='information')]:
                send_copy(json.dumps(dict(em,data=data)).encode(),address)
            await asyncio.sleep(.05)
            assert c.player.rid==old and not c.priority_until
            start=time.monotonic()
            await client.publish([em])
            cut=await until('interrupt',reason='guidance_emergency')
            assert c.player.rid is None and cut['id']==old and forwarded==[em]
            await c.speak_local('clarify_action',1,c.generation,time.monotonic())
            assert c.player.rid is None
            report['controller_priority']=dict(release=release.name, rejected_invalid=4, authentic_sender_code=True,
                isolated_sender_identity=True, queue_clear_ms=round((cut['probe_time']-start)*1000),
                formal_output_forwarded=len(forwarded), ordinary_held=True)
        finally:
            await drain_tasks(reader)
            c.player.clear()

    # 用可延迟的传输端准确复现握手前有图、发图前已过期。
    events.clear()
    messages=[]
    class Wire:
        closed=False
        async def send_json(self, msg):
            messages.append(msg['type'])
        async def close(self):
            self.closed=True
    live=CloudVoice(None)
    wire=Wire()
    async def connect():
        live.ws=wire
        return wire
    live._connect=connect
    old_picture=dict(sha256='previous',observed_mono=time.monotonic()-3)
    live.picture=old_picture
    async def stale():
        return time.monotonic()-2,b'old'
    assert not await live.ask(b'\0'*8000,stale,False,note)
    assert 'response.create' not in messages and 'input_audio_buffer.commit' not in messages and wire.closed
    c=make(SimpleNamespace(frame=lambda: None))
    c.cloud.picture=old_picture
    async def remember(pcm,take,previous,handle):
        assert previous and take is None
        await handle(dict(type='routed_to_cloud',previous=old_picture))
        return True
    c.cloud.ask=remember
    for s in ('它现在是什么颜色','再看看'):
        await c.handle_turn(said(s))
        assert events[-2]['text']=='我没有取得当前画面，请稍后再看一次。'
        c.player.clear()
    await c.handle_turn(said('刚才那张图里有什么'))
    await asyncio.gather(*c.jobs)
    assert any(e['type']=='frame_reused' and e['sha256']=='previous' for e in events)
    assert visual_reference('它是什么颜色')=='referent'
    report['image'] = dict(rejected_expired_before_commit=True, current_without_image_answered_locally=2,
                           history_hash_recorded=True)

    events.clear()
    c=make(SimpleNamespace())
    class LateCloud:
        async def ask(self,pcm,take,previous,handle):
            await handle({'type':'response.created','response':{'id':'late'}})
            await handle({'type':'response.audio.delta','response_id':'late','delta':base64.b64encode(b'\0'*1600).decode()})
            return True
    c.cloud=LateCloud()
    async def cut_on_audio(e):
        await note(e)
        if e['type']=='first_audio':
            await c.interrupt(reason='voice_stop')
    c.notify=cut_on_audio
    await c.cloud_turn(said('你好'),None,False,1,0,'cloud_chat')
    assert c.player.rid is None and c.drop_bytes==1600
    report['late_audio_discarded_bytes']=c.drop_bytes
    report['pass_all']=True
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--prompts',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    result=asyncio.run(verify(args.runtime,Path(__file__).resolve().parent,args.prompts))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='routes'},ensure_ascii=False))

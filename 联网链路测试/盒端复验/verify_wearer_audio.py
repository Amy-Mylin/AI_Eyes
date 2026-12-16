"""仅用两种合成普通话核对真实声纹提取、流式 ASR 与普通播报的打断路径。"""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import wave


async def run(runtime, stage, stress=False, matched_channel=False, alternate=False):
    sys.path.insert(0,str(runtime))
    import server
    import numpy as np
    from config import MODEL, WORK
    from conversation import Conversation
    from local_speech import LocalSpeech, load_recognizer
    from media import Player
    from voice_prompts import load_prompts
    from wearer_voice import LocalEncoder, Profiles, WearerGate, unit_vector

    model=stage/'models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx'
    encoder=LocalEncoder(model)
    assert encoder.model_id=='sha256:e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25'
    samples=stage/'synthetic_audio'
    root=Path(tempfile.mkdtemp(prefix='synthetic-acoustic-',dir=stage))
    matched_samples=Path(tempfile.mkdtemp(prefix='matched-tts-',dir=stage)) if matched_channel else None
    def bandlimit(pcm):
        kernel=np.sinc(2*3400/16000*(np.arange(97)-48))*np.hamming(97)
        kernel/=kernel.sum()
        filtered=np.convolve(np.frombuffer(pcm,dtype='<i2'),kernel,mode='same')*.5
        return np.clip(filtered,-32768,32767).astype('<i2').tobytes()
    for person in ('A','B'):
        files=[]
        for i in (1,2,3):
            path=samples/f'{person.lower()}-enroll{i}.wav'
            if matched_channel:
                with wave.open(str(path),'rb') as f:pcm=bandlimit(f.readframes(f.getnframes()))
                path=matched_samples/path.name
                with wave.open(str(path),'wb') as f:
                    f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(pcm)
            files.append(str(path))
        subprocess.run([sys.executable,'-B',str(runtime/'wearer_voice.py'),'--profiles',str(root),
                        'enroll',person,*files,'--model',str(model)],check=True,capture_output=True)
    store=Profiles(root)
    store.select('A')
    gate=WearerGate(store,encoder,.75)
    asr=WORK/'models/asr'
    recognizer=load_recognizer(asr/'paraformer','paraformer')
    prompts=load_prompts(WORK/'models/local_voice',MODEL)
    def read(name):
        with wave.open(str(samples/name),'rb') as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
            return f.readframes(f.getnframes())
    def mixed(first='a-stop.wav',second='b-stop.wav'):
        signals=[]
        for name in (first,second):
            x=np.frombuffer(read(name),dtype='<i2').astype(np.float32)
            voiced=np.flatnonzero(np.abs(x)>350)
            x=x[voiced[0]:voiced[-1]+1]
            signals.append(x/max(1,float(np.sqrt(np.mean(x*x)))))
        mix=np.zeros(max(map(len,signals)),np.float32)
        for x in signals:mix[:len(x)]+=x
        return (mix*(20000/np.max(np.abs(mix)))).astype('<i2').tobytes()

    rows=[]
    class NoNetwork:
        picture=ws=None
        def __init__(self):self.calls=0
        async def ask(self,pcm,picture,previous,handle):
            self.calls+=1
            await handle({'type':'routed_to_cloud'})
            return True

    async def exercise(active, source, word, expected, condition='clean'):
        store.select(active)
        if condition=='owner_chat_guest_stop':
            other='B' if active=='A' else 'A'
            raw=mixed(f'{active.lower()}-chat.wav',f'{other.lower()}-stop.wav')
        else:
            raw=mixed() if source=='mixed' else read(f'{source.lower()}-{word}.wav')
        if condition=='bandlimited':
            raw=bandlimit(raw)
        audio=b'\0'*6400+raw+b'\0'*35200
        events=[];info={}
        class SyntheticMic:
            async def chunks(self):
                start=time.monotonic()
                for offset in range(0,len(audio),3200):
                    await asyncio.sleep(max(0,start+offset/32000-time.monotonic()))
                    block=audio[offset:offset+3200].ljust(3200,b'\0')
                    if np.max(np.abs(np.frombuffer(block,dtype='<i2').astype(np.int32)))>350:
                        info['last_sound']=time.monotonic()+.1
                    yield block
                await asyncio.Event().wait()
        class MeasuredASR(LocalSpeech):
            def accept(self,pcm):
                records=super().accept(pcm)
                for kind,value in records:
                    if kind=='final':
                        info.update(asr=value.text,final=value.final_at,speech_ms=value.speech_ms,
                                    pcm=value.pcm,job=value.voice_check,has_parallel_job=value.voice_check is not None)
                return records
        async def note(e):events.append(dict(e,test_at=time.monotonic()))
        c=Conversation(SyntheticMic(),note,fixture=True)
        c.vision=False;c.cloud=NoNetwork();c.wearer=gate
        c.player=Player(None,muted=True);c.prompts=prompts
        c.speech=MeasuredASR(recognizer,'paraformer',asr/'silero_vad.onnx',gate)
        await c.speak_local('clarify_safety',0,0,time.monotonic())
        old=c.player.rid
        listen=asyncio.create_task(c.listen())
        watch=asyncio.create_task(c.monitor())
        try:
            async with asyncio.timeout(12):
                while not any(e['type']=='wearer_input' for e in events):
                    if listen.done():listen.result()
                    if watch.done():watch.result()
                    await asyncio.sleep(.005)
            if c.query:await c.query
            decision=next(e for e in events if e['type']=='wearer_input')
            route=next((e['route'] for e in events if e['type']=='intent_selected'),None)
            cut=next((e for e in events if e['type']=='interrupt' and e.get('id')==old),None)
            ref=store.current()
            if info['job'] and not info['job'].future.cancelled():
                await asyncio.wrap_future(info['job'].future)
            full_score=float(unit_vector(encoder.embed(info['pcm']))@ref.reference)
            row=dict(selected=active,source=source,command=word,condition=condition,asr=info['asr'],vad_speech_ms=info['speech_ms'],
                     embedding_parallel_with_final_asr=info['has_parallel_job'],accepted=decision['accepted'],
                     reason=decision.get('reason'),verify_ms=decision.get('verify_ms'),full_score=round(full_score,4),
                     route=route,cloud_calls=c.cloud.calls,old_interrupted=cut is not None)
            row['final_to_decision_ms']=round((decision['test_at']-info['final'])*1000,1)
            if cut:
                row['final_to_queue_clear_ms']=round((cut['test_at']-info['final'])*1000,1)
                row['approx_synthetic_voice_end_to_queue_clear_ms']=round((cut['test_at']-info['last_sound'])*1000,1)
            else:
                async with asyncio.timeout(9):
                    while not any(e['type']=='playback_drained' and e['id']==old for e in events):
                        if watch.done():watch.result()
                        await asyncio.sleep(.02)
                receipt=next(e for e in events if e['type']=='playback_drained' and e['id']==old)
                assert receipt['bytes']==receipt['rendered_bytes']
                row['original_played_bytes']=receipt['rendered_bytes']
            if expected=='stop':
                row['as_expected']=cut is not None and route=='stop_speech' and c.cloud.calls==0
            elif expected=='question':
                row['as_expected']=cut is not None and c.cloud.calls==1
            else:
                row['as_expected']=cut is None and route is None and c.cloud.calls==0
            rows.append(row)
            print(active,source,word,info['asr'],row['reason'],row['route'],row['full_score'],flush=True)
        finally:
            listen.cancel();watch.cancel()
            await asyncio.gather(listen,watch,return_exceptions=True)
            c.player.clear()
    try:
        if stress:
            for who,guest in (('A','B'),('B','A')):
                for word in (('alt1','alt2') if alternate else ('stop','hold2')):
                    await exercise(who,who,word,'stop','bandlimited')
                    await exercise(who,guest,word,'continue','bandlimited')
                if not alternate:
                    await exercise(who,'mixed','stop','continue','owner_chat_guest_stop')
        cases=() if stress else (
                ('A','A','stop','stop'),('A','B','stop','continue'),('A','A','chat','continue'),
                ('A','B','chat','continue'),('A','mixed','stop','continue'),
                ('B','B','stop','stop'),('B','A','stop','continue'),('B','B','question','question'))
        for active,source,word,expected in cases:
            await exercise(active,source,word,expected)
        if not stress and (samples/'a-hold1.wav').exists():
            for who,other in (('A','B'),('B','A')):
                await exercise(who,who,'hold1','stop')
                await exercise(who,other,'hold1','continue')
                await exercise(who,who,'hold2','stop')
                await exercise(who,who,'keep','continue')
    finally:
        gate.close()
    web_result=None if stress else await verify_web(runtime,root,model,samples)
    return dict(cases=rows,pass_all=all(r['as_expected'] for r in rows) and (web_result is None or web_result['pass_all']),
                candidate_web=web_result,model_sha256=encoder.model_id,
                dimension=encoder.dimension,threshold_for_trial=.75,model_bytes=model.stat().st_size,
                enrollment='3 distinct synthetic sentences per voice; held-out test phrases',
                enrollment_audio_channel='3.4 kHz low-pass and half amplitude' if matched_channel else 'original synthetic audio',
                A='Microsoft Huihui Desktop',B='Piper zh_CN huayan',physical_devices=False,
                output='GStreamer timed fakesink',cloud='counter only',template_directory=str(root))


async def verify_web(runtime, root, model, samples):
    """与正式网页相同的选人、启动与收音任务。输入和输出均在隔离测试进程中替换。"""
    import server
    import conversation
    import wearer_voice
    from aiohttp import ClientSession, web
    from config import PORT

    config=root/'synthetic_settings.json'
    config.write_text(json.dumps(dict(enabled=True,model=str(model),threshold=.75,window_threshold=.65)))
    wearer_voice.PROFILE_DIR=root
    wearer_voice.SETTINGS=config
    class SyntheticMedia:
        routes={}
        capture_mode='wearer_web_replay'
        def __init__(self):self.pending=b''
        async def start(self, vision):pass
        async def guard(self):pass
        def close(self):pass
        async def chunks(self):
            while True:
                part,self.pending=self.pending[:3200],self.pending[3200:]
                yield part.ljust(3200,b'\0')
                await asyncio.sleep(.1)
        def say(self, person):
            with wave.open(str(samples/f'{person.lower()}-stop.wav')) as f:
                self.pending=f.readframes(f.getnframes())
    class TestConversation(conversation.Conversation):
        def __init__(self, media, notify):
            super().__init__(media,notify,fixture=True)
    class OfflineCloud:
        def __init__(self,http):
            self.calls=0
        async def ask(self,*args):
            self.calls+=1
            raise AssertionError('声纹停播对照不需要云端')
        async def close(self):pass
    server.Media,server.Conversation,conversation.CloudVoice=SyntheticMedia,TestConversation,OfflineCloud
    runner=web.AppRunner(server.app,access_log=None)
    await runner.setup()
    await web.TCPSite(runner,'127.0.0.1',0).start()
    url=f'http://127.0.0.1:{runner.addresses[0][1]}'
    headers={'Host':f'127.0.0.1:{PORT}','Origin':f'http://127.0.0.1:{PORT}'}
    result=[]
    try:
        async with ClientSession() as http:
            for owner,guest in (('A','B'),('B','A')):
                async with asyncio.timeout(3):
                    while server.owner is not None:await asyncio.sleep(.01)
                async with http.get(url+'/api/status',headers=headers) as status:
                    assert (await status.json())['wearer']['names']==['A','B']
                async with http.ws_connect(url+'/control',headers=headers) as ws:
                    async def until(kind, timeout=12):
                        events=[]
                        async with asyncio.timeout(timeout):
                            while True:
                                event=await ws.receive_json()
                                events.append(event)
                                if event['type']=='error' and kind!='error':raise RuntimeError(event['text'])
                                if event['type']==kind:return events
                    await until('panel')
                    await ws.send_json(dict(type='start',wearer=owner,vision=False))
                    ready=(await until('ready'))[-1]
                    assert ready['wearer_verification']
                    c=server.owner.turn
                    assert c.session_profile.person==owner
                    for person in (guest,owner):
                        await c.speak_local('clarify_safety',c.turn,c.generation,time.monotonic())
                        old=c.player.rid
                        server.owner.media.say(person)
                        events=await until('wearer_input')
                        decision=events[-1]
                        row=dict(selected=owner,source=person,accepted=decision['accepted'],
                                 cloud_calls=c.cloud.calls,ready=ready['run_id'],reason=decision.get('reason'))
                        if person==guest:
                            assert not decision['accepted'] and not any(e['type'] in ('user_text','partial_text','interrupt') for e in events)
                            played=next((e for e in events if e['type']=='playback_drained'),None)
                            if played is None:played=(await until('playback_drained'))[-1]
                            assert played['id']==old and played['bytes']==played['rendered_bytes']
                            row['rendered_bytes']=played['rendered_bytes']
                        else:
                            assert decision['accepted'] and old in c.discard and c.player.rid is None
                            assert any(e['type']=='intent_selected' and e['route']=='stop_speech' for e in events)
                        assert not c.cloud.calls
                        result.append(row)
                    if owner=='A':
                        wearer_voice.Profiles(root).select('B')
                        error=(await until('error'))[-1]
                        assert '档案已切换' in error['text']
                    else:
                        await ws.send_json({'type':'end'})
                        await until('stopped')
    finally:
        await runner.cleanup()
    return dict(cases=result,pass_all=True,admin_change_ends_old_session=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--stress',action='store_true')
    parser.add_argument('--matched-channel',action='store_true')
    parser.add_argument('--alternative',action='store_true')
    args=parser.parse_args()
    result=asyncio.run(run(args.runtime,args.report.parent,args.stress,args.matched_channel,args.alternative))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')
    print('observed pass',result['pass_all'])

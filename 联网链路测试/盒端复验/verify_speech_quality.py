"""回放同一组合成普通话与现场最终转写，比较句尾和云端回答的打断时机。"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import wave


async def check(runtime):
    sys.path.insert(0,str(runtime))
    import server
    import numpy as np
    from config import WORK,MODEL
    from conversation import Conversation
    from intent import Intent, clear_interruption, fragment
    from local_speech import LocalSpeech, Utterance, load_recognizer
    from media import Player
    from voice_prompts import load_prompts
    asr=WORK/'models/asr'
    rec=load_recognizer(asr/'paraformer','paraformer')
    rows=[]
    inputs=[('target_distance_20261122/distance_question.wav','它离我多远'),
            ('intent_round/samples/acceptance/5.wav','眼前有什么'),
            ('intent_round/samples/acceptance_sapi/5.wav','眼前有什么'),
            ('obstruction_candidate_20261119/audio/obstruction.wav','前面挡住了吗'),
            ('field_carton_20261122/stop.wav','停止播报'),
            ('intent_round/samples/acceptance_sapi/1.wav','音量低一点')]
    for name,reference in inputs:
        with wave.open(str(WORK/'tests'/name)) as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
            samples=np.frombuffer(f.readframes(f.getnframes()),'<i2')
        for gain in (1.,.12):
            raw=bytes(6400)+np.rint(samples*gain).astype('<i2').tobytes()+bytes(48000)
            speech=LocalSpeech(rec,'paraformer',asr/'silero_vad.onnx')
            finals=[v for i in range(0,len(raw),3200) for k,v in speech.accept(raw[i:i+3200]) if k=='final']
            rows.append(dict(input=name,reference=reference,gain=gain,first=[u.first_pass or u.text for u in finals],final=[u.text for u in finals]))
    assert any(row['first']==['眼前有什'] and row['final']==['眼前有什么'] for row in rows)
    assert all(row['final']==row['first'] or row['final']==[row['reference']] for row in rows)
    prompts=load_prompts(WORK/'models/local_voice',MODEL)
    attempts=[]
    for phrase,action in [('嗯的','keep'),('眼写a','keep'),('是一个','keep'),('画面右侧','keep'),
                          ('停止播报','stop'),('眼前有什么','ask')]:
        events=[]
        gate=asyncio.Event()
        async def notify(event):events.append(event)
        async def chunks():
            yield bytes(3200)
            await gate.wait()
            yield bytes(3200)
            await asyncio.Event().wait()
        c=Conversation(SimpleNamespace(chunks=chunks),notify,fixture=True)
        c.player=Player(None,muted=True)
        c.prompts=prompts;c.vision=False
        c.cloud=SimpleNamespace(picture=None)
        class Decoder:
            first=True
            def accept(self,pcm):
                if self.first:
                    self.first=False
                    return [('onset',None),('partial',phrase[:1])]
                return [('final',Utterance(phrase,b'',time.monotonic(),900))]
        c.speech=Decoder()
        old=c.active_id='cloud_queued'
        c.player.push(old,prompts['clarify_safety']);c.player.finish(old)
        worker=asyncio.create_task(c.listen())
        try:
            await asyncio.sleep(.04)
            assert c.player.rid==old and not any(e['type']=='interrupt' for e in events)
            gate.set()
            async with asyncio.timeout(3):
                while not any(e['type'] in ('input_ignored','intent_selected') for e in events):
                    if worker.done():worker.result()
                    await asyncio.sleep(.01)
            if action=='keep':
                assert c.player.rid==old and not c.query and not any(e['type']=='interrupt' for e in events)
            else:
                assert old in c.discard
                assert next(e['route'] for e in events if e['type']=='intent_selected')==('stop_speech' if action=='stop' else 'cloud_vision')
            attempts.append(dict(phrase=phrase,expected=action,interrupted=old in c.discard))
        finally:
            worker.cancel();await asyncio.gather(worker,return_exceptions=True);c.player.clear()
    # 不把现场误转写擅自补成物体名，下一句清楚的回答仍能接上原来的测距问题。
    c=Conversation(SimpleNamespace(),notify,fixture=True);c.prompts=prompts;c.player=Player(None,muted=True)
    c.awaiting_target=Intent.LOCAL_DISTANCE;c.visual_subject='地上有纸箱，旁边有椅子。'
    async def local_query(text,subject,ref,turn,generation,started,route,*,requested_name=''):
        assert text=='箱子' and route==Intent.LOCAL_DISTANCE and '纸箱' in subject
        assert requested_name=='箱子'
    c.ask_target=local_query
    for text in ('这样','直下','嗯的','箱子'):
        c.turn+=1
        await c.handle_turn(Utterance(text,b'',time.monotonic(),600))
        if text!='箱子':
            assert c.awaiting_target==Intent.LOCAL_DISTANCE and not c.query
            c.player.clear()
    await c.query
    return dict(pass_all=True,asr=rows,interruptions=attempts,clarification_preserved=True,
                physical_audio=False,real_asr=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    args=parser.parse_args()
    result=asyncio.run(check(args.runtime))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    print(json.dumps(result,ensure_ascii=False))

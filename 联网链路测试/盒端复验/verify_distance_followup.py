"""在盒端核对连续测距的话题范围、指定物体校验和断网缺深度时的本地反馈。"""
import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


async def verify(runtime, prompts, sample_dir=None):
    sys.path.insert(0, str(runtime))
    import server  # 使用与盒端服务一致的依赖路径。
    import numpy as np
    import target_path
    from cloud_voice import CloudError
    from config import MODEL
    from conversation import Conversation
    from intent import Intent, IntentRouter, classify, target_selection
    from local_speech import Utterance
    from voice_prompts import load_prompts

    events, sent, contacts = [], [], []
    async def notify(e):
        events.append(e)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((6, 6), 1400, dtype=np.uint16)
    front = [200, 215, 325, 335]
    side = [440, 110, 515, 245]
    seq = 0
    camera = SimpleNamespace(target_frames=lambda: ('fixture', [dict(raw=depth,depth_frame=seq)], {}))
    c = Conversation(SimpleNamespace(frame=lambda:(time.monotonic(),b'image'),rgbd=camera),notify,fixture=True)
    c.cloud = SimpleNamespace(http=None)
    c.player = SimpleNamespace(push=lambda *args: None, finish=lambda rid: None, clear=lambda:None)
    c.prompts = load_prompts(prompts,MODEL)
    c.target_supported = lambda claim, measure=False: bool(depth.any())
    async def snapshot():
        nonlocal seq
        seq += 1
        items = [dict(box=box,z=z,range_m=z,position='side') for box,z in ((front,1.4),(side,2.6))]
        return dict(session='fixture',stamp=time.monotonic_ns(),depth_seq=seq,rgb=rgb,raw=depth,
                    jpeg=b'fixture',candidates=items)
    c.target_snapshot = snapshot
    chosen = dict(state='found',name='纸箱',box=front)
    offline = drop_at_upload = False
    async def locate(http,take_image,question,prior,image_sent,*,focus):
        contacts.append(question)
        if offline:
            raise CloudError('simulated network failure')
        if drop_at_upload:
            depth.fill(0)
        await take_image()
        await image_sent()
        sent.append(seq)
        return chosen
    async def ask(text):
        c.turn += 1
        start = len(events)
        await c.handle_turn(Utterance(text,b'',time.monotonic(),600))
        if c.query:
            await c.query
        return events[start:]
    def event(rows,kind):
        return next(e for e in rows if e['type']==kind)
    results = {}
    with patch.object(target_path,'locate',locate):
        c.visual_subject='地上有纸箱，旁边还有椅子。'
        c.visual_reference=(rgb,None)
        for text in ('请问它现在离我多远','再量一次','那现在呢','再亮一次'):
            result=event(await ask(text),'target_result')
            assert result['distance_m']==1.4 and result['verified_depth_seq']>result['depth_seq']
        assert len(set(sent))==4
        results['four_independent_measurements']=sent.copy()

        wrong=await ask('我问的是纸箱旁边的椅子')
        bad=event(wrong,'target_result')
        assert bad['requested_name']=='纸箱旁边的椅子' and bad['clarification_reason']=='requested_name_mismatch'
        assert bad['distance_m'] is None and bad['spoken_prompt']=='target_carton_chair'
        attempts=len(contacts)
        repeated=await ask('它现在离我多远')
        assert len(contacts)==attempts and '纸箱、椅子' in event(repeated,'answer')['text']
        chosen=dict(state='found',name='办公椅',box=side)
        right=await ask('右边那把椅子')
        assert event(right,'target_result')['distance_m']==2.6 and '看到了椅子' in event(right,'answer')['text']
        results['wrong_class_refused_then_chair_m']=2.6

        offline=True
        depth.fill(0)
        attempts=len(contacts)
        empty=event(await ask('那现在呢'),'target_result')
        assert len(contacts)==attempts and empty['prompt']=='distance_unknown' and empty['distance_m'] is None
        results['offline_empty_depth_cloud_calls']=len(contacts)-attempts
        offline=False
        depth.fill(1400)
        retried=event(await ask('现在呢'),'target_result')
        assert len(contacts)==attempts+1 and retried['distance_m']==2.6
        results['resumed_after_missing_depth_m']=retried['distance_m']
        drop_at_upload=True
        uploads=len(sent)
        lost=event(await ask('椅子离我多远'),'target_result')
        assert len(sent)==uploads and lost['selection_state']=='depth_unavailable' and lost['distance_m'] is None
        results['depth_lost_at_upload_sent_images']=len(sent)-uploads
        drop_at_upload=False
        depth.fill(1400)
        c.visual_subject='纸箱'; c.visual_reference=(rgb,None)
        await c.interrupt(manual=False,reason='guidance_emergency')
        attempts=len(contacts)
        fresh=await ask('请问它现在离我多远')
        assert len(contacts)==attempts and event(fresh,'target_clarification')['reason']=='no_prior_target'
        results['empty_reference_cloud_calls']=len(contacts)-attempts
        stopped=await ask('不用再量了')
        assert event(stopped,'intent_selected')['route']=='stop_speech' and c.awaiting_target is None
        assert len(contacts)==attempts
        results['cancelled_pending_measurement']=True

    c.visual_turn=True
    c.visual_subject='纸箱'
    c.router.distance_until=time.monotonic()+30
    c.query=asyncio.create_task(asyncio.sleep(10))
    await c.set_vision(False)
    await asyncio.gather(c.query,return_exceptions=True)
    assert c.query.cancelled() and not c.visual_subject and c.router.distance_until==0
    c.query=asyncio.create_task(asyncio.sleep(.01))
    await c.set_vision(True)
    await c.query
    assert not c.query.cancelled()
    results['camera_switch_invalidated_visual_turn']=True

    router=IntentRouter()
    router.distance_until=time.monotonic()+30
    for text in ('复述“再量一次”','调亮屏幕','不要再测了','如果我问那现在呢','再量一次体温','“再亮一次”'):
        assert router.choose(text,target_context=True).intent!=Intent.LOCAL_DISTANCE,text
    router.distance_until=time.monotonic()-1
    assert router.choose('那现在呢',target_context=True).intent==Intent.CLOUD_CHAT
    assert router.choose('再亮一次',target_context=True).intent!=Intent.LOCAL_DISTANCE
    router.distance_until=time.monotonic()+30
    router.update(classify('聊聊天'))
    assert router.choose('再量一次',target_context=True).intent==Intent.CLARIFY_DISTANCE
    assert target_selection('我问的是为什么要调音量','纸箱') is None
    results['negation_quotation_topic_and_expiry']=True
    if sample_dir:
        from scipy.signal import resample_poly
        from config import WORK
        from local_speech import LocalSpeech, load_recognizer
        from media import Player
        from voice_prompts import distance_reply
        weights=WORK/'models/asr'
        recognizer=load_recognizer(weights/'paraformer','paraformer')
        with wave.open(str(sample_dir/'repeat.wav')) as f:
            repeat=f.readframes(f.getnframes())
        clips=c.prompts
        _, reply_pcm=distance_reply(1.3,clips)
        echo=np.rint(resample_poly(np.frombuffer(reply_pcm,'<i2').astype(float),2,3)).clip(-32768,32767).astype('<i2').tobytes()
        for label, injection in [('wearer_repeat',repeat),('own_reply',echo)]:
            events.clear()
            captured=bytes(6400)+injection+bytes(32000)
            done=asyncio.Event()
            async def blocks():
                for start in range(0,len(captured),3200):
                    yield captured[start:start+3200].ljust(3200,b'\0')
                    await asyncio.sleep(.10)
                done.set()
                await asyncio.Event().wait()
            m=SimpleNamespace(chunks=blocks,frame=lambda:(time.monotonic(),b'fixture'),rgbd=camera,depth_health=lambda:'receiving')
            talk=Conversation(m,notify,fixture=True)
            talk.turn=1
            talk.cloud=SimpleNamespace(http=None)
            talk.visual_subject,talk.visual_reference='纸箱',(rgb,front)
            talk.prompts=clips
            talk.player=Player(None,muted=True)
            talk.target_supported=lambda claim,measure=False:True
            talk.target_snapshot=snapshot
            decoder=LocalSpeech(recognizer,'paraformer',weights/'silero_vad.onnx')
            finals=[]
            def decode(block):
                sequence=decoder.accept(block)
                finals.extend(value.text for kind,value in sequence if kind=='final')
                return sequence
            talk.speech=SimpleNamespace(accept=decode)
            chosen=dict(state='found',name='纸箱',box=front)
            with patch.object(target_path,'locate',locate):
                await talk.speak_local('distance_measured',1,0,time.monotonic(),distance_m=1.3,
                                       prefix='target_carton',target_claim=('fixture',front))
                rid=talk.local_id
                mic=asyncio.create_task(talk.listen())
                speaker=asyncio.create_task(talk.monitor())
                try:
                    await asyncio.wait_for(done.wait(),9)
                    if talk.query:
                        await talk.query
                    assert finals, label
                    cuts=[e for e in events if e['type']=='interrupt' and e.get('id')==rid]
                    measurements=[e for e in events if e['type']=='target_result']
                    if label=='wearer_repeat':
                        assert len(cuts)==1 and cuts[0]['reason']=='distance_followup' and len(measurements)==1
                        assert measurements[0]['distance_m']==1.4
                    else:
                        assert not cuts and not measurements
                    results[label]=dict(transcripts=finals,old_response_cancelled=bool(cuts),
                                        fresh_measurements=len(measurements))
                finally:
                    mic.cancel();speaker.cancel()
                    await asyncio.gather(mic,speaker,return_exceptions=True)
                    talk.player.clear()
    return dict(pass_all=True,physical_devices=False,controlled_cloud=True,cases=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('runtime','prompts','report'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sample-dir',type=Path)
    args=p.parse_args()
    out=asyncio.run(verify(args.runtime,args.prompts,args.sample_dir))
    args.report.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(out,ensure_ascii=False))

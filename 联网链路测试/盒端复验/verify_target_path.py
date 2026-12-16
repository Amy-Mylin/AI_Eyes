"""在盒端以自制彩深场景核对真实千问定位、本地几何、追问和静音播报。"""
import argparse
import asyncio
import json
from pathlib import Path
import hashlib
from queue import Queue
import sys
import time
from types import SimpleNamespace
import wave
from zipfile import ZipFile


async def run(runtime,prompts):
    sys.path.insert(0,str(runtime))
    import server
    from aiohttp import ClientSession
    import cv2
    import numpy as np
    import target_path
    from cloud_voice import CloudVoice
    from config import MODEL,WORK
    from conversation import Conversation
    from intent import classify
    from local_speech import Utterance, LocalSpeech, load_recognizer
    from media import Player
    from rgbd import RgbdCamera
    from voice_prompts import PROMPTS, distance_reply, load_prompts

    intr=dict(fx=450,fy=450,cx=320,cy=240)
    cal=dict(depth=intr,color=intr,depth_scale_m=.001,
             depth_to_color=dict(rotation=np.eye(3).ravel().tolist(),translation=[0,0,0]))
    src=SimpleNamespace(error=None,calibration=cal,scale=.001,frames=Queue(1))
    camera=RgbdCamera(src)
    y,x=np.mgrid[:480,:640]
    floor=1.3/np.maximum(.02,.45+.893*(y-240)/450)
    floor=np.where(floor<6,np.round(floor*1000),0).astype('uint16')
    def scene(left,missing=False):
        raw=floor.copy()
        rgb=np.full((480,640,3),[208,206,197],np.uint8)
        rgb[:155]=[227,232,233]
        cv2.rectangle(rgb,(left,253),(left+112,350),(170,113,65),-1)
        cv2.rectangle(rgb,(left,253),(left+112,350),(88,57,36),2)
        cv2.rectangle(rgb,(left+47,254),(left+63,297),(221,183,129),-1)
        cv2.putText(rgb,'BOX',(left+21,329),cv2.FONT_HERSHEY_SIMPLEX,.8,(56,40,31),2)
        raw[253:351,left:left+113]=1700
        if missing:raw[:]=0
        return raw,rgb

    events=[]
    async def note(e): events.append(e)
    media=SimpleNamespace(rgbd=camera,frame=camera.frame)
    c=Conversation(media,note,fixture=True)
    c.player=Player(None,muted=True)
    c.prompts=load_prompts(prompts,MODEL)
    asr_dir=WORK/'models/asr'
    speech=LocalSpeech(load_recognizer(asr_dir/'paraformer','paraformer'),'paraformer',asr_dir/'silero_vad.onnx')
    def transcribe(name):
        with wave.open(str(Path(__file__).with_name(name))) as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
            pcm=b'\0'*6400+f.readframes(f.getnframes())+b'\0'*48000
        finals=[v.text for i in range(0,len(pcm),3200) for k,v in speech.accept(pcm[i:i+3200]) if k=='final']
        assert len(finals)==1,finals
        return finals[0]
    finals=[transcribe('target_question.wav')]
    assert len(finals)==1 and classify(finals[0]).intent=='target_path',finals
    active=[scene(264)]
    def measured_scene(distance, *, visible=True, depth=True):
        raw,rgb=scene(264,missing=not depth)
        if not visible:
            # 原纸箱退出画面，深度仍有 1.7 米的凸起物。
            rgb[253:351,264:377]=[83,118,171]
            cv2.circle(rgb,(316,304),27,(44,76,119),5)
        if depth:
            raw[253:351,264:377]=round(distance*1000)
        return raw,rgb
    async def feed():
        seq=0
        while True:
            seq+=1
            raw,rgb=active[0]
            src.frames.put_nowait(dict(raw=raw,rgb=rgb,depth_frame=seq,observed_ns=time.monotonic_ns()))
            camera.frame()
            await asyncio.sleep(.064)
    stream=asyncio.create_task(feed())
    async def ask(text,pcm=b''):
        start=len(events);c.turn+=1
        await c.handle_turn(Utterance(text,pcm,time.monotonic(),1000))
        if c.query:await c.query
        async with asyncio.timeout(28):
            while not (receipt:=c.player.poll()):await asyncio.sleep(.03)
        assert receipt['bytes']==receipt['rendered_bytes']>0
        c.active_id=c.local_id=None
        recent=events[start:]
        result=next((e for e in recent if e['type']=='target_result'),{})
        return dict(text=text,answer=next(e['text'] for e in recent if e['type']=='answer'),
                    route=next(e['route'] for e in recent if e['type']=='intent_selected'),
                    result=result,pcm_bytes=receipt['bytes'],pcm_sha256=receipt['sha256'])
    try:
        async with ClientSession() as http:
            c.cloud=CloudVoice(http)
            try:
                await asyncio.sleep(.25)
                with wave.open(str(WORK/'tests/intent_round/samples/acceptance_sapi/5.wav')) as f:
                    pcm=f.readframes(f.getnframes())
                report=[await ask('眼前有什么',pcm)]
                assert c.visual_subject
                subject,reference=c.visual_subject,c.visual_reference
                from_scene=await ask('它离我多远')
                assert from_scene['result']['prompt']=='distance_measured',from_scene
                assert from_scene['result']['reference']==subject
                report.append(from_scene)
                c.visual_subject,c.visual_reference=subject,reference
                for label,command,pair,expected in (
                    ('center',finals[0],scene(264),'target_center'),
                    ('side','这个纸箱挡路吗',scene(414),'target_side'),
                    ('missing_depth','这个纸箱挡路吗',scene(264,True),'target_uncertain')):
                    active[0]=pair
                    await asyncio.sleep(.32)
                    row=await ask(command);report.append(row);print(label,row,flush=True)
                    assert row['result'].get('prompt')==expected,row
                    if label=='center':assert row['result']['reference']==report[0]['answer'][:350]
                c.visual_subject=''
                row=await ask('它挡我的路吗')
                assert row['answer']=='请说想找的物体，也可以问我，眼前有什么。'
                report.append(row)
                active[0]=scene(264);await asyncio.sleep(.25)
                chosen=await ask('纸箱');report.append(chosen);assert chosen['result']['prompt']=='target_center'
                distance_question=transcribe('distance_question.wav')
                assert classify(distance_question,target_context=True).intent=='local_distance',distance_question
                assert classify('他距离我多').intent=='distance_clarify'
                assert classify('他距离我多',target_context=True).intent=='local_distance'
                subject=c.visual_subject
                c.visual_subject=''
                clipped=await ask('他距离我多')
                assert clipped['route']=='distance_clarify' and not clipped['result']
                report.append(clipped)
                c.visual_subject=subject
                readings=[]
                for measured_depth in (1.25,1.70):
                    active[0]=measured_scene(measured_depth)
                    await asyncio.sleep(.32)
                    row=await ask(distance_question)
                    report.append(row)
                    result=row['result']
                    assert row['route']=='local_distance' and result['prompt']=='distance_measured',row
                    assert '纸箱' in result['reference'] and '纸箱' in result['object_name'],row
                    assert result['verified_depth_seq']>result['depth_seq'],row
                    print('distance',round(result['distance_m'],3),row['answer'],flush=True)
                    distance=result['distance_m']
                    assert measured_depth <= distance < measured_depth+.06,row
                    assert f'{int(distance*10+.5)/10:g} 米' in row['answer'],row
                    expected_text, expected_pcm=distance_reply(distance,c.prompts,'target_carton')
                    assert expected_text==row['answer'] and hashlib.sha256(expected_pcm).hexdigest()==row['pcm_sha256']
                    readings.append(dict(synthetic_axial_m=measured_depth,range_m=round(distance,3),answer=row['answer']))
                assert readings[1]['range_m']>readings[0]['range_m']+.35
                active[0]=measured_scene(1.70,depth=False);await asyncio.sleep(.32)
                unknown=await ask(distance_question)
                assert unknown['result']['prompt']=='distance_unknown' and unknown['result']['distance_m'] is None,unknown
                report.append(unknown)
                active[0]=measured_scene(1.70,visible=False);await asyncio.sleep(.32)
                absent=await ask(distance_question)
                assert absent['result']['prompt'] in ('target_missing','target_which') and absent['result']['distance_m'] is None,absent
                after_swap=await c.target_snapshot()
                assert not target_path.same_appearance(reference,after_swap['rgb'],[264,253,377,351])
                report.append(absent)
                c.visual_subject=''
                active[0]=scene(264);await asyncio.sleep(.32)
                clarify=await ask('它离我多远')
                assert c.awaiting_target=='local_distance' and clarify['answer']==PROMPTS['target_which'],clarify
                named=await ask('纸箱')
                assert named['route']=='local_distance' and named['result']['prompt']=='distance_measured',named
                report.extend((clarify,named))
                snap=await c.target_snapshot()
                assert target_path.decide(snap,dict(snap,session='other'),{'state':'found'})=='target_changed'
                obj=next(o for o in snap['candidates'] if o['position']=='center')
                claim=(snap,obj)
                assert c.target_supported(claim)
                c.turn+=1
                start=len(events)
                await c.speak_local('target_center',c.turn,c.generation,time.monotonic(),target_claim=claim)
                old=c.player.rid
                watch=asyncio.create_task(c.monitor())
                try:
                    active[0]=scene(414)
                    async with asyncio.timeout(6):
                        while not any(e['type']=='playback_drained' for e in events[start:]):
                            await asyncio.sleep(.03)
                    changed=events[start:]
                    assert any(e['type']=='interrupt' and e['id']==old and e['reason']=='depth_changed' for e in changed)
                    assert any(e['type']=='answer' and e['text']==PROMPTS['target_changed'] for e in changed)
                    assert not any(e['type']=='playback_drained' and e['id']==old for e in changed)
                finally:
                    watch.cancel()
                    await asyncio.gather(watch,return_exceptions=True)
                assert not c.target_supported(claim)
                assert classify('前面挡住了吗').intent=='local_obstruction'
                assert classify('这里能过吗').intent=='local_passage'
                original_cases=json.loads((WORK/'tests/intent_round/intent_cases.json').read_text())['test']
                assert all(classify(text,ctx).intent==expected for _,text,expected,ctx in original_cases)
                archive=WORK.parent/'experience_stage1/data'
                metadata=[json.loads(line) for line in (archive/'events.jsonl').read_text().splitlines()]
                source=next(x for x in metadata if x.get('kind')=='source')
                coeff=json.loads((archive/'calibration.json').read_text())
                coeff.update(depth=source['depthIntrinsics'],color=source['colorIntrinsics'],depth_scale_m=source['depthScaleM'])
                frames=[]
                with ZipFile(archive/'depth.zip') as z, ZipFile(archive/'rgb.zip') as color:
                    for row in (x for x in metadata if x.get('seq') in (3155,3156,3157)):
                        n=row['seq']
                        raw=cv2.imdecode(np.frombuffer(z.read(f'{n:06}.png'),np.uint8),-1)
                        rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer(color.read(f'{n:06}.jpg'),np.uint8),1),cv2.COLOR_BGR2RGB)
                        frames.append(dict(raw=raw,rgb=rgb,observed_ns=row['observedNs'],depth_frame=row['original']['depthFrame']))
                replay=target_path.snapshot(('archived',frames,coeff))
                return dict(cases=report,physical_devices=False,inputs='synthetic RGB/Z16; saved/synthetic Mandarin; real Qwen',
                            target_asr=finals[0],distance_asr=distance_question,distance_readings=readings,
                            archive_frames=[f['depth_frame'] for f in frames],archive_local_surfaces=replay['candidates'],
                            old_routes=len(original_cases),withdrawal_during_playback=True,pass_all=True)
            finally:
                await c.cloud.close()
    finally:
        stream.cancel()
        await asyncio.gather(stream,return_exceptions=True)
        c.player.clear()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('runtime','prompts','report'):ap.add_argument('--'+name,required=True,type=Path)
    args=ap.parse_args()
    result=asyncio.run(run(args.runtime,args.prompts))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')

"""核对目标表面的深度补测，以及语音包损坏时的本地重听提示。"""
import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


async def verify(runtime, prompts):
    sys.path.insert(0,str(runtime))
    import server  # 复用正式程序的依赖路径。
    import numpy as np
    import target_path
    from config import MODEL
    from conversation import Conversation
    from intent import Intent, classify
    from local_speech import Utterance
    from media import Player, speech_packet_error
    from voice_prompts import PROMPTS, load_prompts

    phrase = '你现调用一下深度信息看一下'
    assert classify(phrase,target_context=True).intent==Intent.LOCAL_DISTANCE
    assert classify(phrase).intent==Intent.CLARIFY_DISTANCE
    broken = '有有我一下深度信息看一'
    assert classify(broken,target_context=True).intent==Intent.LOCAL_DISTANCE
    assert classify(broken).intent==Intent.CLARIFY_DISTANCE
    for sentence in ('不要调用深度信息','如果调用深度信息','解释调用深度信息是什么意思','复述“调用深度信息”',
                     '请介绍一下深度信息的用处','不要给我一下深度信息看一下','给我看一下深度学习新闻'):
        assert classify(sentence,target_context=True).intent!=Intent.LOCAL_DISTANCE,sentence

    intrinsics=dict(fx=450,fy=450,cx=320,cy=240)
    calibration=dict(depth=intrinsics,color=intrinsics,depth_scale_m=.001,
                     depth_to_color=dict(rotation=np.eye(3).ravel().tolist(),translation=[0,0,0]))
    rgb=np.full((480,640,3),200,np.uint8)
    nearest=np.full((480,640),2600,np.uint16)
    box=[214,195,344,321]
    nearest[195:322,214:345]=1650
    def batch(data, start):
        now=time.monotonic_ns()-100_000_000
        return ('fixture',tuple(dict(raw=data,rgb=rgb,depth_frame=start+i,observed_ns=now+i*25_000_000)
                                for i in range(3)),calibration)
    old=target_path.snapshot(batch(nearest,11))
    current=target_path.snapshot(batch(nearest,14))
    assert not old['candidates'] and not current['candidates']
    valid=target_path.target_depth_measurement(old,current,box)
    assert valid and 1.65<=valid['range_m']<1.7
    assert target_path.still_supported((current,valid),batch(nearest,17),measure=True)
    assert not target_path.target_depth_measurement(current,current,box)
    wrong_cases={}
    for name,data in (
        ('plain_wall',np.full_like(nearest,2600)),
        ('all_invalid',np.zeros_like(nearest)),
        ('target_replaced',np.where(nearest==1650,1950,nearest).astype('uint16')),
        ('mixed_depth',np.where((np.indices(nearest.shape)[0]//12)%2==1,nearest,2600).astype('uint16')),
    ):
        view=target_path.snapshot(batch(data,20))
        assert not target_path.target_depth_measurement(old,view,box),name
        wrong_cases[name]='distance_not_reported'
    assert not target_path.still_supported((current,valid),batch(np.full_like(nearest,2600),23),measure=True)

    events=[]
    async def record(event):
        events.append(event)
    call=Conversation(SimpleNamespace(),record,fixture=True)
    call.prompts=load_prompts(prompts,MODEL)
    call.player=Player(None,muted=True)
    original='对千古流有一个指'
    window=(78701.0,78703.1)
    try:
        # 驱动日志用原字段和原时戳结构回放，不依赖系统保留旧日志的时长。
        async def journal(*args,**kwargs):
            return b'{"__MONOTONIC_TIMESTAMP":"78702256012","MESSAGE":"rtk_btusb: hci0 corrupted SCO packet"}\n'
        with patch('media.command',journal):
            assert await speech_packet_error(window)
            assert not await speech_packet_error((78706,78707))
            await call.handle_turn(Utterance(original,b'',time.monotonic(),1768,uncertain_audio_window=window))
        assert any(e['type']=='input_ignored' and e['reason']=='uncertain_asr_with_sco_error' for e in events)
        assert any(e['type']=='answer' and e['text']=='这句没听清，请再说一遍。' and e['source']=='local' for e in events)
        assert call.query is None
    finally:
        call.player.clear()

    # 从真实测距回执建立话题，重放错字和一次普通聊天。后续必须取新帧。
    events.clear()
    sequence=30
    camera=SimpleNamespace(target_frames=lambda:batch(nearest,sequence))
    call=Conversation(SimpleNamespace(frame=lambda:(time.monotonic(),b'image'),rgbd=camera),record,fixture=True)
    call.prompts=load_prompts(prompts,MODEL)
    call.player=Player(None,muted=True)
    call.cloud=SimpleNamespace(http=None)
    cloud_turns=[]
    requests=[]
    visual=rgb.copy()
    visual[195:322,214:345]=(40,80,120)
    async def snapshot():
        nonlocal sequence
        sequence+=3
        _,frames,cal=batch(nearest,sequence)
        frames=tuple(dict(frame,rgb=visual) for frame in frames)
        return target_path.snapshot(('fixture',frames,cal))
    call.target_snapshot=snapshot
    call.target_supported=lambda *args, **kwargs:True
    async def locate(http,take_image,question,subject,image_sent,*,focus):
        await take_image()
        await image_sent()
        requests.append((question,subject,focus))
        return dict(state='found',name='棕色纸箱',box=box)
    async def chat(utterance,*args,**kwargs):
        cloud_turns.append(utterance.text)
    call.cloud_turn=chat
    async def ask(text):
        call.turn+=1
        start=len(events)
        await call.handle_turn(Utterance(text,b'',time.monotonic(),900))
        if call.query:
            await call.query
        return events[start:]
    def measurement(rows):
        item=next(e for e in rows if e['type']=='target_result')
        assert item['distance_m'] and item['verified_depth_seq']>item['depth_seq'],item
        return item
    try:
        with patch.object(target_path,'locate',locate):
            first=measurement(await ask('这个纸箱离我多远'))
            second=measurement(await ask(broken))
            assert second['depth_seq']>first['verified_depth_seq'] and second['reference']=='棕色纸箱'
            assert requests[-1]==('它离我多远','棕色纸箱','棕色纸箱')
            assert broken not in cloud_turns
            await ask('今天是什么日子')
            assert not call.visual_subject and call.measured_target.turn==2
            assert (await ask('现在呢')) and cloud_turns[-1]=='现在呢'
            resumed=await ask('调用一下深度信息看一下')
            restored=next(e for e in resumed if e['type']=='distance_context_restored')
            third=measurement(resumed)
            assert restored['source_turn']==2 and third['depth_seq']>second['verified_depth_seq']
            assert third['object_name']==second['object_name']=='棕色纸箱'
            assert cloud_turns==['今天是什么日子','现在呢']
            await ask('取消测距')
            cleared=await ask(phrase)
            assert any(e['type']=='answer' and e['text']==PROMPTS['target_which'] for e in cleared)
            assert not any(e['type']=='target_result' for e in cleared)
            await ask('这个纸箱离我多远')
            await ask('今天是什么日子')
            call.measured_target=replace(call.measured_target,expires_at=time.monotonic()-1)
            expired=await ask(phrase)
            assert not any(e['type'] in ('target_result','distance_context_restored') for e in expired)
            assert call.measured_target is None
            await ask('这个纸箱离我多远')
            await call.set_vision(False)
            assert call.measured_target is None
            off=await ask(phrase)
            assert not any(e['type'] in ('target_result','distance_context_restored') for e in off)
    finally:
        call.player.clear()
    return dict(pass_all=True,physical_devices=False,distance_m=valid['range_m'],rejections=wrong_cases,
                packet_error_route='local_repeat',depth_request=str(classify(phrase,target_context=True).intent),
                measured_frames=[[m['depth_seq'],m['verified_depth_seq']] for m in (first,second,third)],
                restored_target=restored['target'],wrong_transcript_remeasured=True,
                cancelled_expired_camera_off_prevented=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('runtime','prompts','report'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=asyncio.run(verify(args.runtime,args.prompts))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))

"""回放现场转写，核对指代、澄清、旧图追问和错误对象的处理。"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


async def verify(runtime):
    sys.path.insert(0, str(runtime))
    import server  # 注册与正式网页相同的盒端依赖路径。
    import numpy as np
    import target_path
    from conversation import Conversation
    from intent import Intent, classify, target_name_answer, target_selection
    from local_speech import Utterance

    description = '地上有两个叠着的纸箱，旁边还有一把黑色的办公椅。'
    assert target_path.main_subject(description) == '地上有两个叠着的纸箱'
    assert not target_path.main_subject('地上有两个分开放的纸箱，旁边还有一把椅子。')
    for phrase in ('看离我多','他距离我多','离我多少'):
        assert classify(phrase, target_context=True).intent == Intent.LOCAL_DISTANCE
        assert classify(phrase).intent == Intent.CLARIFY_DISTANCE
    for phrase in ('翻译“看离我多”','不要测它离我多远','离机场还有多远'):
        assert classify(phrase, target_context=True).intent != Intent.LOCAL_DISTANCE
    assert all(target_name_answer(x, description) for x in ('纸箱','中间那摞','一整摞','整摞纸箱','左边那个','右边那把办公椅'))
    assert all(target_name_answer(x, description) for x in (
        '意子','靠前那把','右边靠前的那把','最近的那把椅子','离我最近的那把椅子','距离镜头最近的那把'))
    assert not target_name_answer('中间是什么',description)
    long_request='你帮我看一下离我最近的那把椅子距离我多远'
    available='那能测出来的是那把椅子'
    assert classify(long_request).intent==classify(available).intent==Intent.LOCAL_DISTANCE
    assert target_selection('你帮我看一下离我最近的那把椅子','',explicitly_named=True)==('离我最近的那把椅子','椅子')
    for phrase in ('翻译“哪把椅子能测出来”','如果哪把椅子能测出来','你能教我怎么测椅子的高度吗','哪把椅子最近坏了',
                   '拿把椅子给我','我最近买的椅子','哪把椅子能测血压','翻译“你帮我看一下离我最近的那把椅子”'):
        assert classify(phrase).intent!=Intent.LOCAL_DISTANCE
    both=target_path.parse_selection('{"state":"ambiguous","choices":[{"name":"纸箱","side":"center"},{"name":"办公椅","side":"right"}]}')
    assert target_path.choice_prompt('','',both['choices'])=='target_carton_chair'
    assert target_path.choice_prompt('','',[dict(name='背包',side='left'),dict(name='推车',side='right')])=='target_left_right'
    for sides,prompt in [(('left','center'),'target_left_middle'),(('center','right'),'target_middle_right')]:
        choices=[dict(name='椅子',side=side) for side in sides]
        assert target_path.choice_prompt('左边有一把，右边也有一把','',choices)==prompt

    events, spoken, requests, suffixes = [], [], [], []
    async def notify(e): events.append(e)
    rgb = np.zeros((480,640,3),dtype=np.uint8)
    ref = (rgb,None)
    carton = [170,210,300,330]
    chair = [420,110,520,230]
    surfaces = [dict(box=box,position='side',z=distance,range_m=distance)
                for box,distance in [(carton,1.4),(chair,2.6)]]
    camera = SimpleNamespace(target_frames=lambda:('local_replay',[{'raw':np.ones((4,4),'uint16'),'depth_frame':1}],{}))
    c = Conversation(SimpleNamespace(frame=lambda:(time.monotonic(),b'fixture'), rgbd=camera),notify,fixture=True)
    seq = 0
    async def snapshot():
        nonlocal seq
        seq += 1
        return dict(stamp=time.monotonic_ns(),session='local_replay',depth_seq=seq,rgb=rgb,
                    jpeg=b'fixture',candidates=surfaces)
    c.target_snapshot = snapshot
    async def speak(prompt,*args,**kwargs):
        spoken.append((prompt,kwargs.get('distance_m'),kwargs.get('prefix')))
        suffixes.append(kwargs.get('suffix'))
    c.speak_local = speak
    c.player = SimpleNamespace(finish=lambda rid:None)
    async def previous_image(pcm,take_picture,previous,handle):
        assert previous and take_picture is None
        await handle({'type':'response.created','response':{'id':'color'}})
        await handle({'type':'response.audio_transcript.done','response_id':'color','transcript':'它是棕色的。'})
        await handle({'type':'response.done','response':{'id':'color','status':'completed'}})
        return True
    c.cloud = SimpleNamespace(http=None, picture={'sha256':'previous'}, ask=previous_image)
    answer = dict(state='found',name='纸箱',box=carton)
    async def select(http,take_image,question,context,image_sent,*,focus,chair_group=False):
        await take_image()
        await image_sent()
        requests.append((question,context,focus))
        return group if chair_group else answer
    async def ask(phrase):
        c.turn += 1
        await c.handle_turn(Utterance(phrase,b'',time.monotonic(),750))
        if c.query:
            await c.query
    report = {}
    with patch.object(target_path,'locate',select):
        c.visual_subject,c.visual_reference = description,ref
        await ask('它是什么颜色')
        assert c.visual_subject == description and c.visual_reference is ref
        await ask('看离我多')
        assert requests[-1] == ('它离我多远',description,'地上有两个叠着的纸箱')
        assert spoken[-1] == ('distance_measured',1.4,'target_carton')
        report['color_then_clipped_distance'] = spoken[-1]

        c.visual_subject,c.visual_reference = description,ref
        answer = dict(state='found',name='办公椅',box=chair)
        await ask('他离我多远')
        assert spoken[-1][0:2] == ('target_which',None) and c.visual_reference is ref
        assert any(e.get('clarification_reason')=='focus_mismatch' for e in events)
        report['background_substitution_refused'] = True
        await ask('右边那把办公椅')
        assert requests[-1][0]=='右边那把办公椅' and not requests[-1][2]
        assert spoken[-1]==('distance_measured',2.6,'target_chair')
        report['explicit_chair_after_clarification'] = spoken[-1]

        c.visual_subject,c.visual_reference = description,ref
        answer = dict(state='ambiguous')
        await ask('它离我多远')
        assert spoken[-1][0:2] == ('target_stack_choice',None)
        answer = dict(state='found',name='纸箱',box=carton)
        await ask('一整摞')
        assert requests[-1][0]=='一整摞' and spoken[-1] == ('distance_measured',1.4,'target_carton')
        report['ambiguous_stack_then_whole_group'] = spoken[-1]

        parallel = '左边有一个纸箱，右边也有一个纸箱。'
        c.visual_subject,c.visual_reference = parallel,ref
        count = len(requests)
        await ask('它离我多远')
        assert len(requests)==count and spoken[-1][0:2]==('target_left_right',None)
        assert c.awaiting_target==Intent.LOCAL_DISTANCE and c.visual_reference is ref
        answer = dict(state='found',name='纸箱',box=carton)
        await ask('左边那个')
        assert requests[-1][0:2] == ('左边那个',parallel)
        assert spoken[-1]==('distance_measured',1.4,'target_carton')
        report['parallel_then_left'] = spoken[-1]

        c.visual_subject,c.visual_reference = description,ref
        answer = dict(state='found',name='纸箱',box=carton)
        await ask('意子离我多远')
        assert requests[-1][0]=='椅子离我多远'
        assert spoken[-1][1] is None and any(e.get('clarification_reason')=='requested_name_mismatch' for e in events)
        assert any(e['type']=='distance_target_normalized' and e['transcript']=='意子' and e['target']=='椅子' for e in events)
        report['homophone_cannot_return_carton_m']=spoken[-1][1]

        answer = dict(state='found',name='棕色纸箱',box=carton)
        await ask('小风扇离我多远')
        assert spoken[-1][1] is None
        report['other_named_target_cannot_return_carton_m']=spoken[-1][1]

        answer = dict(state='ambiguous',choices=[dict(name='椅子',side='right'),dict(name='椅子',side='right')])
        await ask('椅子离我多远')
        assert spoken[-1]==('target_chair_where',None,None)
        before=len(requests)
        await ask('椅子')
        assert spoken[-1]==('target_chair_where',None,None) and len(requests)==before
        answer = dict(state='found',name='椅子',box=chair)
        await ask('右边靠前的那把')
        assert requests[-1][0]=='右边靠前的那把椅子'
        assert spoken[-1]==('distance_measured',2.6,'target_chair')
        report['right_chair_after_position']=spoken[-1]

        c.visual_subject='中间有纸箱，右边还能看到几把黑色办公椅的局部。'
        before=len(requests)
        await ask('意子离我多远')
        assert spoken[-1]==('target_chair_where',None,None) and len(requests)==before
        report['known_multiple_chairs_asked_position']=True

        # 复现现场原话。它是上一轮的选物回答，选中后要完成原测距。
        far = [423,15,507,82]
        surfaces.append(dict(box=far,position='side',z=3.9,range_m=3.9))
        answer = dict(state='found',name='椅子',box=chair)
        group = dict(state='chairs',complete=True,items=[dict(state='found',name='椅子',box=far),answer])
        await ask('离我最近的那把椅子')
        assert requests[-1][0]=='离我最近的那把椅子'
        assert spoken[-1]==('distance_measured',2.6,'chair_lower')
        assert next(e for e in reversed(events) if e['type']=='target_result')['requested_name']=='椅子'
        await ask('离我多远')
        assert requests[-1]==('它离我多远','镜头视野偏下的椅子','镜头视野偏下的椅子')
        assert spoken[-1]==('distance_measured',2.6,'target_chair')
        await ask(long_request)
        assert spoken[-1]==('distance_measured',2.6,'chair_lower')
        def fact():
            return next(e for e in reversed(events) if e['type']=='target_result')
        assert fact()['requested_name']=='椅子' and fact()['chair_comparison']['ranking_confirmed']
        report['closest_chair_selection_continued_measurement']=spoken[-1]
        answer = group['items'][0]
        await ask('离我多远')
        assert fact()['distance_m'] is None and fact()['clarification_reason']=='chair_reference_mismatch'
        assert spoken[-1][0]=='target_chair_where'
        answer = group['items'][1]

        edges=[[522.24,81.6,640,228],[581.12,126.24,640,324]]
        group['items']=[dict(state='found',name='椅子',box=b) for b in edges]
        await ask(long_request)
        assert spoken[-1]==('chairs_edge_right',None,None) and not fact()['chair_comparison']['ranking_confirmed']
        await ask(available)
        assert spoken[-1]==('chairs_edge_right',None,None) and fact()['chair_comparison']['mode']=='available'
        assert all(c['reason']=='frame_edge' for c in fact()['chair_comparison']['checks'])
        group['items'][0]=answer
        await ask('它离我多远')
        assert fact()['distance_m']==2.6 and fact()['chair_comparison']['mode']=='available'
        await ask(long_request)
        assert fact()['distance_m']==2.6 and not fact()['chair_comparison']['ranking_confirmed'] and suffixes[-1]=='chair_rank_unknown'
        group['items'][1]=dict(state='found',name='椅子',box=far)
        surfaces[-1]['range_m']=2.62
        await ask(long_request)
        assert not fact()['chair_comparison']['ranking_confirmed'] and suffixes[-1]=='chair_rank_unknown'
        await ask('哪把能测')
        assert fact()['chair_comparison']['mode']=='available' and suffixes[-1] is None
        group['items']=[answer]
        await ask(long_request)
        assert fact()['distance_m']==2.6 and suffixes[-1]=='chair_rank_unknown'
        for phrase in ('哪把椅子离我最近','离我最近的椅子距离我多远'):
            await ask(phrase)
            assert fact()['chair_comparison']['mode']=='nearest' and suffixes[-1]=='chair_rank_unknown'
        group['items']=[dict(state='found',name='纸箱',box=carton)]
        await ask(available)
        assert fact()['distance_m'] is None and fact()['chair_comparison']['checks'][0]['reason']=='different_object'
        report['natural_question_edge_retry_and_partial_comparison']=True

        before=len(requests)
        await ask('让我多远')
        assert len(requests)==before and spoken[-1]==('target_which',None,None)
        report['unresolved_name_clarified_without_upload']=True

        # 11:51 的连续转写和三把椅子的实际定位框。原对话只有纸箱取得距离。
        c.clear_target_context()
        answer=dict(state='found',name='棕色纸箱',box=carton)
        await ask('棕色纸箱离我多远')
        assert spoken[-1]==('distance_measured',1.4,'target_carton')
        boxes=[[480,0,638.72,146.88],[514.56,74.88,640,226.56],[577.92,146.88,640,323.04]]
        group=dict(state='chairs',complete=True,items=[dict(state='found',name='椅子',box=b) for b in boxes])
        field=[]
        for phrase,mode in [('你帮我看一下离我最近的那把椅子','nearest'),('距离我多远呢','nearest'),
                            ('离我最近的那把椅子','nearest'),('拿把椅子可以测出来呢','available'),
                            ('那你看一下它距离我多远','available')]:
            await ask(phrase)
            result=fact()
            assert result['turn']==c.turn and result['chair_comparison']['mode']==mode
            assert result['requested_name']=='椅子' and len(result['chair_comparison']['checks'])==3
            assert spoken[-1]==('chairs_edge_right',None,None)
            assert all(e['route']=='local_distance' for e in events if e['type']=='intent_selected' and e['turn']==c.turn)
            field.append(dict(question=phrase,mode=mode,result=spoken[-1][0],distance_m=None))
        assert target_path.chair_edge_prompt([[0,20,70,140]],640)=='chairs_edge_left'
        assert target_path.chair_edge_prompt([[0,10,60,100],boxes[-1]],640)=='distance_edge'
        centered=[260,108,360,226]
        surfaces.append(dict(box=centered,position='center',z=2.6,range_m=2.6))
        group['items'][0]=dict(state='found',name='椅子',box=centered)
        await ask('那你再帮我看看它距离我多远')
        assert fact()['distance_m']==2.6 and fact()['chair_comparison']['mode']=='available'
        await ask('那你看一下它距离我多远')
        assert fact()['clarification_reason']=='focus_mismatch' and fact()['distance_m'] is None
        report['field_1151']=field
        report['reframed_chair_measured_and_substitute_carton_refused']=True

        # 合成语音的“哪把”被转成“雷把”。只在已经谈椅子、且整句询问可测性时兼容。
        noisy='雷把椅子可以测出来呢'
        assert classify(noisy).intent==Intent.CLARIFY_DISTANCE
        assert classify(noisy,chair_context=True).intent==Intent.LOCAL_DISTANCE
        for phrase in ('雷把椅子搬过来','翻译“雷把椅子可以测出来呢”','如果雷把椅子可以测出来呢'):
            assert classify(phrase,chair_context=True).intent!=Intent.LOCAL_DISTANCE
        group['items']=[dict(state='found',name='椅子',box=b) for b in boxes]
        await ask('哪把椅子能测出来')
        await ask(noisy)
        assert fact()['turn']==c.turn and fact()['chair_comparison']['mode']=='available'
        before=len(requests)
        c.router.distance_until=time.monotonic()+30
        await ask('这些椅子到底能测出来呢')
        assert len(requests)==before and spoken[-1][0]=='distance_clarify'
        await ask('那你看一下它距离我多远')
        assert len(requests)==before+1 and fact()['chair_comparison']['mode']=='available'
        c.router.distance_until=time.monotonic()+30
        await ask('这些椅子到底能测出来呢')
        c.router.distance_until=time.monotonic()-1
        await ask('那你看一下它距离我多远')
        assert len(requests)==before+1 and spoken[-1][0]=='target_which'
        await ask('哪把椅子能测出来')
        c.router.distance_until=time.monotonic()+30
        await ask('右边那把椅子能测出来吗')
        assert c.target_choice_prompt=='target_which'
        assert len(requests)==before+2
        report['asr_determiner_and_recovery_after_clarification']=True

        # 15:17 实机第一句停在“椅”，之后两次的三个候选都在镜头右侧，只有两个贴右边界。
        c.clear_target_context()
        boxes=[[429.44,0,513.28,41.28],[488.96,0,640,117.6],[512,47.52,640,254.88]]
        group['items']=[dict(state='found',name='椅子',box=b) for b in boxes]
        right_only=[]
        for phrase,mode in [('小路帮我看一下离我最近的那把椅','nearest'),('拿把椅子可以测出来呢','available'),
                            ('那你看一下他距离我多远','available')]:
            await ask(phrase)
            result=fact()
            assert result['turn']==c.turn and result['chair_comparison']['mode']==mode
            assert result['distance_m'] is None and spoken[-1]==('chairs_edge_right',None,None)
            right_only.append(dict(question=phrase,mode=mode,spoken=spoken[-1][0]))
        for phrase in ('翻译“离我最近的那把椅”','我昨天买的办公椅','如果我问离我最近的那把椅'):
            assert classify(phrase).intent!=Intent.LOCAL_DISTANCE
        group['items'][0]['box']=[80,0,140,41]
        await ask('哪把椅子能测出来')
        assert spoken[-1]==('chairs_unmeasured',None,None)
        group['items'][0]=dict(state='found',name='纸箱',box=boxes[0])
        await ask('哪把椅子能测出来')
        assert spoken[-1]==('chairs_unmeasured',None,None)
        report['field_1517_audible_direction']=right_only
    return dict(pass_all=True,physical_devices=False,cloud='controlled object selections',cases=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    args = parser.parse_args()
    result = asyncio.run(verify(args.runtime))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))

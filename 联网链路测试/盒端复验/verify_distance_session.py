"""经正式网页启停协议验证视景、连续两次目标测距与缺测。输入均为合成素材。"""
import argparse
import asyncio
import json
from pathlib import Path
from queue import Empty, Queue
import sys
import time
from types import SimpleNamespace
import wave


async def verify(runtime, report_dir, *, stacked=False, prompts=None, followups=None, reported_texts=False,
                 target_depth=False):
    sys.path.insert(0,str(runtime))
    import server
    import conversation
    if prompts is not None:
        conversation.PROMPT_DIR = prompts
    import cv2
    import numpy as np
    from aiohttp import ClientSession, web
    from config import PORT, WORK
    from conversation import Conversation
    from local_speech import Utterance
    from rgbd import RgbdCamera

    intr=dict(fx=450,fy=450,cx=320,cy=240)
    cal=dict(depth=intr,color=intr,depth_scale_m=.001,
             depth_to_color=dict(rotation=np.eye(3).ravel().tolist(),translation=[0,0,0]))
    y,x=np.mgrid[:480,:640]
    ground=1.3/np.maximum(.02,.45+.893*(y-240)/450)
    floor=np.where(ground<6,np.round(ground*1000),0).astype('uint16')
    if target_depth:
        floor.fill(3000)
    def scene(z, depth=True, *, removed=False):
        # 同一箱面的像素宽度随距离增加而缩小。渲染、内参和原生深度使用同一坐标系。
        width=round(.36*450/z)
        left,right=320-width//2,320+width//2
        bottom=round(240+(1.3/z-.45)*450/.893)
        bottom=min(bottom,445)
        top=bottom-round(.31*450/z)
        rgb=np.full((480,640,3),[205,203,195],np.uint8);rgb[:135]=[227,231,233]
        cv2.rectangle(rgb,(left,top),(right,bottom),(173,115,64),-1)
        cv2.rectangle(rgb,(left,top),(right,bottom),(83,52,33),2)
        cv2.rectangle(rgb,(320-width//12,top+1),(320+width//12,top+width//3),(226,191,139),-1)
        cv2.putText(rgb,'BOX',(left+width//5,bottom-width//6),cv2.FONT_HERSHEY_SIMPLEX,width/150,(51,39,31),2)
        raw=floor.copy()
        raw[top:bottom+1,left:right+1]=int(z*1000)
        if stacked:
            # 对照现场的主次关系。中间两箱相接，右侧另有一把距离不同的黑椅。
            mid = (top+bottom)//2
            cv2.rectangle(rgb,(left,top),(right,mid),(181,132,81),-1)
            cv2.rectangle(rgb,(left,top),(right,mid),(91,59,32),2)
            cv2.rectangle(rgb,(316,top+1),(325,mid-2),(225,189,134),-1)
            cv2.line(rgb,(left+2,mid+2),(right-2,mid+2),(65,48,34),2)
            if removed:
                rgb[top-2:bottom+3,left-2:right+3]=[205,203,195]
                raw[top:bottom+1,left:right+1]=floor[top:bottom+1,left:right+1]
            cv2.rectangle(rgb,(536,132),(620,211),(35,37,41),-1)
            cv2.fillConvexPoly(rgb,np.array([[526,208],[609,204],[630,221],[541,233]]),(48,51,54))
            for foot in ((514,277),(559,282),(612,272)):
                cv2.line(rgb,(571,256),foot,(53,54,55),4)
                cv2.circle(rgb,foot,4,(37,37,37),-1)
            cv2.line(rgb,(572,228),(571,257),(59,60,62),6)
            raw[133:212,537:621]=2600
        if not depth:raw.fill(0)
        return raw,rgb
    def load(path):
        with wave.open(str(path)) as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
            return f.readframes(f.getnframes())
    first=load(WORK/'tests/intent_round/samples/acceptance_sapi/5.wav')
    distance=load(WORK/'tests/target_distance_20261122/distance_question.wav')
    class ReplayMedia:
        capture_mode='distance_web_replay'
        routes={}
        def __init__(self):
            self.source=SimpleNamespace(error=None,calibration=cal,scale=.001,frames=Queue(1))
            self.rgbd=RgbdCamera(self.source)
            self.scene=scene(1.25);self.pending=b'';self.feeder=None
        async def start(self, enabled):
            assert enabled
            self.feeder=asyncio.create_task(self.feed())
        async def feed(self):
            seq=0
            while True:
                if self.source.frames.full():
                    try:self.source.frames.get_nowait()
                    except Empty:pass
                seq+=1;raw,rgb=self.scene
                self.source.frames.put_nowait(dict(raw=raw,rgb=rgb,observed_ns=time.monotonic_ns(),depth_frame=seq))
                await asyncio.sleep(.064)
        async def guard(self):pass
        def frame(self):return self.rgbd.frame()
        async def chunks(self):
            while True:
                part,self.pending=self.pending[:3200],self.pending[3200:]
                yield part.ljust(3200,b'\0')
                await asyncio.sleep(.1)
        def close(self):
            if self.feeder:self.feeder.cancel()
    class MutedConversation(Conversation):
        def __init__(self, media, notify):
            super().__init__(media,notify,fixture=True)
    server.Media,server.Conversation=ReplayMedia,MutedConversation
    runner=web.AppRunner(server.app,access_log=None)
    await runner.setup()
    await web.TCPSite(runner,'127.0.0.1',0).start()
    origin=f'http://127.0.0.1:{PORT}'
    url=f'http://127.0.0.1:{runner.addresses[0][1]}'
    rows=[]
    try:
        async with ClientSession() as http, http.ws_connect(url+'/control',headers={'Host':origin[7:],'Origin':origin}) as ws:
            async def until(kind):
                events=[]
                async with asyncio.timeout(32):
                    while True:
                        e=await ws.receive_json();events.append(e)
                        if e['type']=='error':raise RuntimeError(e['text'])
                        if e['type']==kind:return events
            await until('panel')
            await ws.send_json(dict(type='start',vision=True))
            run=(await until('ready'))[-1]['run_id']
            media=server.owner.media
            rounds=[('description',1.25,True,first),('closer',1.25,True,distance),
                    ('further',1.70,True,distance),('missing_depth',1.70,False,distance)]
            if stacked:
                rounds.insert(2,('field_transcript',1.25,True,None))
                if reported_texts:
                    rounds[3:3]=[('field_fragment',1.25,True,None),('field_request',1.25,True,None)]
                rounds.append(('removed',1.70,True,distance))
            if target_depth:
                rounds[2:2]=[('field_depth_noisy',1.25,True,None),('field_depth_request',1.25,True,None)]
            if followups is not None:
                rounds[0:0] = [('initial_description',1.25,True,first),('initial_measure',1.25,True,distance),
                                ('remeasure',1.70,True,load(followups/'repeat.wav')),
                                ('ask_now',1.25,True,load(followups/'now.wav')),
                                ('correct_object',1.25,True,load(followups/'change.wav'))]
            for label,z,valid,pcm in rounds:
                media.scene=scene(z,valid,removed=label=='removed')
                await asyncio.sleep(.34)
                if label.startswith('field_'):
                    # 现场未保存原声。这一轮仅重放已记录的文本，其他轮均经正常语音入口。
                    c=server.owner.turn
                    prior=await c.target_snapshot()
                    if label=='field_transcript':
                        c.visual_subject='地上有两个叠着的纸箱，旁边还有一把黑色的办公椅。'
                        c.visual_reference=(prior['rgb'],None)
                    c.turn+=1
                    phrase={'field_transcript':'这两个纸项离我都远' if reported_texts else '看离我多',
                            'field_fragment':'现在这两一','field_request':'先生帮我量一下',
                            'field_depth_noisy':'有有我一下深度信息看一',
                            'field_depth_request':'你现调用一下深度信息看一下'}[label]
                    await c.handle_turn(Utterance(phrase,b'',time.monotonic(),900))
                else:
                    media.pending=pcm
                events=await until('playback_drained')
                if label=='field_fragment':
                    assert any(e['type']=='input_ignored' for e in events)
                    assert not any(e['type'] in ('cloud_routed','frame_sent') for e in events)
                    rows.append(dict(scene=label,text=next(e['text'] for e in events if e['type']=='answer'),
                                     prompt='distance_clarify',range_m=None,sent_frames=0))
                    continue
                if stacked and label in ('closer','initial_measure'):
                    selection=next((e for e in events if e['type']=='target_result'),{})
                    if selection.get('prompt')=='target_which':
                        # 并列描述允许澄清一次。明确交代主次的现场原句必须直接测距。
                        assert not selection['focus'] and selection['clarification_reason']=='ambiguous_in_frame',selection
                        assert selection['spoken_prompt'] in ('target_carton_chair','target_left_right','target_middle_right'),selection
                        rows.append(dict(scene='clarification',text=next(e['text'] for e in events if e['type']=='answer'),
                                         prompt=selection['spoken_prompt'],range_m=selection['distance_m']))
                        c=server.owner.turn
                        c.turn+=1
                        await c.handle_turn(Utterance('纸箱',b'',time.monotonic(),600))
                        events=await until('playback_drained')
                result=next((e for e in events if e['type']=='target_result'),{})
                answer=next(e for e in events if e['type']=='answer')
                receipt=events[-1]
                row=dict(scene=label,synthetic_z_m=z if valid else None,
                         asr=next(e['text'] for e in events if e['type']=='user_text'),
                         route=next(e['route'] for e in events if e['type']=='intent_selected'),
                         text=answer['text'],object_name=result.get('object_name'),range_m=result.get('distance_m'),
                         subject=result.get('reference'),focus=result.get('focus'),reason=result.get('clarification_reason'),
                         requested_name=result.get('requested_name'),selection=result.get('selection_state'),
                         method=result.get('distance_method'),
                         sent_frames=sum(e['type']=='frame_sent' for e in events),
                         prompt=result.get('prompt'),depth=result.get('depth_seq'),verified=result.get('verified_depth_seq'),
                         input_to_first_pcm_ms=next(e['after_vad_ms'] for e in events if e['type']=='first_audio'),
                         played_bytes=receipt['rendered_bytes'])
                rows.append(row);print(label,row,flush=True)
                assert receipt['bytes']==row['played_bytes']>0
                if label in ('description','initial_description'):
                    assert row['route']=='cloud_vision' and '箱' in row['text']
                elif label=='removed':
                    assert row['range_m'] is None and row['prompt'] in ('target_missing','target_which','target_changed'),row
                elif label=='correct_object':
                    assert row['route']=='local_distance' and '椅' in row['requested_name'] and '椅' in row['object_name'],row
                    assert '椅' in row['text'] and row['prompt'] in ('distance_measured','distance_unknown'),row
                    assert row['range_m'] is None or row['range_m'] > 2.5,row
                elif valid:
                    assert row['route']=='local_distance' and row['prompt']=='distance_measured'
                    assert row['verified']>row['depth'] and z<=row['range_m']<z+.14 and '米' in row['text']
                    if target_depth:
                        assert row['method']=='target_depth',row
                    if stacked:
                        assert '箱' in row['object_name'] and '纸箱' in row['text'],row
                        if label=='field_transcript':
                            if not reported_texts:
                                assert '纸箱' in row['focus'] and '椅' not in row['focus'],row
                else:
                    assert row['route']=='local_distance' and row['range_m'] is None and row['prompt']=='distance_unknown'
                    if followups is not None:
                        assert row['selection']=='depth_unavailable' and row['sent_frames']==0,row
            await ws.send_json({'type':'end'})
            await until('stopped')
    finally:
        await runner.cleanup()
    return dict(pass_all=True,run=run,websocket_start=True,physical_devices=False,
                input='synthetic Mandarin and matching synthetic RGB/Z16',stacked_with_chair=stacked,cloud='real Qwen',cases=rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--stacked',action='store_true')
    ap.add_argument('--prompts',type=Path)
    ap.add_argument('--followups',type=Path)
    ap.add_argument('--reported-texts',action='store_true')
    ap.add_argument('--target-depth',action='store_true')
    args=ap.parse_args()
    result=asyncio.run(verify(args.runtime,args.report.parent,stacked=args.stacked,prompts=args.prompts,
                             followups=args.followups,reported_texts=args.reported_texts,target_depth=args.target_depth))
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')

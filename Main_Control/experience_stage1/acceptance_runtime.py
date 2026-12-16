"""阶段一原地验收运行器。通过面板明确开始后才启动采集、收音和实体输出。"""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
import uuid

import cv2

from camera_source import CameraSource
from contract_output import ContractOutput, FAILED_PLAYBACK, uses_dialogue_source
from object_naming import ObjectNamer,load_client
from run_async_probe import project_roi
from stage1_core import StageOne
from light_classifier import LightClassifier
from floor_obstacle import FloorObstacle
from scene_question import SceneQuestion


BOX=Path('/home/mylin/Desktop/Eyes/experience_stage1')
CONFIG=Path('/home/mylin/Downloads/peizhi/experience_stage1')
RELEASE=Path('/home/mylin/Desktop/Eyes/control_stack/releases/classroom_guidance_9acb61af9543')
OUTPUT_PYTHON='/home/mylin/Desktop/Eyes/control_stack/.venv/bin/python'
NUO=Path('/home/mylin/Desktop/Nuo')


def local_control_reply(request_id, *, error=None):
    """私有口令通道必须原样回送请求身份，受理与实际完成分别记录。"""
    if error is not None:
        return dict(request_id=request_id,status='error',reason=str(error))
    return dict(request_id=request_id,status='ok',data=dict(operation_state='pending'))


class AcceptanceRun:
    def __init__(self, *, replay_dir=None, foundation=False):
        self.replay_dir=replay_dir
        self.foundation=foundation
        self.running=False
        self.stop_requested=False
        self.reset_round()

    def reset_round(self):
        self.commands=queue.Queue(maxsize=16)
        self.state=dict(phase='standby',text='已准备，等待开始原地验收',camera=False,microphone=False)
        self.preview=None
        self.processes=[]
        self.file=None
        self.session=None
        self.epoch=1
        self.query_text=None
        self.voice=self.core=self.namer=None

    def record(self, value):
        if self.file:
            self.file.write(json.dumps(value,ensure_ascii=False)+'\n');self.file.flush()

    def launch(self, command, name, env=None):
        log=(self.run_dir/f'{name}.log').open('x')
        process=subprocess.Popen(command,cwd=BOX,stdout=log,stderr=subprocess.STDOUT,env=env)
        self.processes.append((process,log))
        return process

    async def deliver_answer(self, output, scene, voice, answer, fact):
        active = output.active
        same_event = active is not None and active['key'] == answer['key']
        if not same_event:
            self.record(dict(kind='scene_answer',**answer))
        if uses_dialogue_source(answer):
            state=await output.maintain_dialogue(answer)
        else:
            state=await output.maintain(answer['text'],answer['key'],fact)
        if state == 'pending':
            output.active['scene_answer'] = answer
        if state=='completed':
            self.state['completed_count']=self.state.get('completed_count',0)+1
            if voice:scene.remember_completed(answer);voice.dialogue.completed('answer')
            scene.cancel()
        elif state in FAILED_PLAYBACK:
            self.record(dict(kind='answer_not_completed',key=answer['key'],state=state))
            if (state == 'stale' and answer.get('basis') == 'current_view' and
                    scene.lost_delivery_source(answer, same_event and active['playback_started'])):
                return state
            scene.cancel()
            if voice:voice.dialogue.reset()
            self.query_text=None
        return state

    async def update_answer(self, output, scene, voice, frame, source_ref):
        active = output.active
        answer = active.get('scene_answer') if active else None
        if answer:
            if active['id'] in output.terminals:
                if (active.get('expired_at_receipt') and answer.get('basis') == 'current_view'
                        and scene.lost_delivery_source(answer, active['playback_started'])):
                    await output.maintain(None, active['key'], {})
                    self.record(dict(kind='answer_source_expired', key=answer['key'],
                                     playback_started=active['playback_started']))
                else:
                    await self.deliver_answer(output, scene, voice, answer, {})
                    return None
            elif active['playback_started']:
                scene.begin_delivery(answer)
        answer = scene.update(frame, source_ref)
        if answer and answer.get('silent'):
            self.record(dict(kind='chat_reply_suppressed', question_id=answer['question_id']))
            scene.cancel()
            self.query_text = None
            if voice:
                voice.dialogue.listen()
            return None
        return answer

    async def deliver_observation(self, output, core, scene, voice, scene_answer, fact, decision, text):
        key = ('observation', decision['delivery_key'])
        active_notice = output.active and output.active['key'] == key and text
        if scene_answer and not active_notice:
            self.query_text = scene_answer['text']
            state = await self.deliver_answer(output, scene, voice, scene_answer, fact)
            return scene_answer['text'], state
        if active_notice:
            text = output.active['text']
        elif decision['state'] != 'blocked' and voice and voice.dialogue.status() != 'waiting':
            text = None
        state = await output.maintain(text, key, fact)
        if state == 'completed':
            self.state['completed_count'] = self.state.get('completed_count', 0) + 1
            core.policy.delivered(decision['delivery_key'])
        return text, state

    def save_frame(self, sequence, rgb, raw):
        cv2.imwrite(str(self.run_dir/f'{sequence:06}.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(self.run_dir/f'{sequence:06}.png'),raw)

    @staticmethod
    def encode_preview(rgb, roi):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if roi:
            left, top, right, bottom = roi
            cv2.rectangle(image, (left,top), (right,bottom), (0,180,255), 2)
        ok, jpeg = cv2.imencode('.jpg', image)
        return jpeg.tobytes() if ok else None

    async def wait_ready(self, path, process, seconds=25):
        until=time.monotonic()+seconds
        while time.monotonic()<until:
            if self.stop_requested:raise RuntimeError('已取消启动')
            if process.poll() is not None:raise RuntimeError('耳机输出未就绪，请连接倍思耳机后重新开始，详情已保存。')
            try:
                data=json.loads(path.read_text())
                output_ok=(data.get('audioStreamOpened') is True if self.replay_dir is None else
                           data.get('evidence_mode')=='replay' and data.get('output_kind')=='timed_null_sink')
                if data.get('status')=='listening' and output_ok:
                    return data
            except (OSError,ValueError):pass
            await asyncio.sleep(.1)
        raise TimeoutError('耳机输出未就绪，请连接已知倍思耳机后重试')

    async def model_ready(self, process):
        import urllib.request
        for _ in range(100):
            if self.stop_requested:raise RuntimeError('已取消启动')
            if process.poll() is not None:raise RuntimeError('模型启动失败')
            try:
                def health():
                    with urllib.request.urlopen('http://127.0.0.1:8086/health',timeout=.3) as response:
                        return response.status==200
                if await asyncio.to_thread(health):return
            except OSError:pass
            await asyncio.sleep(.1)
        raise TimeoutError('模型准备超时')

    async def start(self):
        if self.running or self.stop_requested:return
        self.reset_round()
        self.running=True
        self.preview=None
        self.session='stage1_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:4]
        self.run_dir=BOX/'results'/self.session;self.run_dir.mkdir(parents=True,exist_ok=False)
        self.file=(self.run_dir/'events.jsonl').open('x')
        self.state=dict(phase='starting',text='正在准备耳机、模型和彩深输入',run=str(self.run_dir),camera=False,microphone=False)
        camera=namer=client=core=output=light=scene=voice=None
        socket_server=None
        speech_refresh=None
        try:
            for path in Path('/proc').glob('[0-9]*/cmdline'):
                try:parts=path.read_bytes().split(b'\0')
                except OSError:continue
                names={Path(value.decode(errors='replace')).name for value in parts[:4]}
                if names & {'llama-server','serve_output.py','serve_live_output.py','run_live_contract.py'}:
                    raise RuntimeError('已有采集或输出任务，请先结束原轮次')
            sys.path[:0]=[str(BOX/'modules'),str(RELEASE/'receiver/src')]
            from front_surface import FrontSurface
            from nuo_client import NuoClient
            from aieyes.clock import CLOCK_ID
            from aieyes.contract.schema import parse_message
            base=json.loads((CONFIG/'output.json').read_text())
            base['results_dir']=str(self.run_dir/'output')
            config=self.run_dir/'output.json';config.write_text(json.dumps(base))
            script=BOX/('silent_acceptance_output.py' if self.replay_dir else 'output/serve_live_output.py')
            process=self.launch([OUTPUT_PYTHON,str(script),'--config',str(config),'--start'],'output')
            ready=await self.wait_ready(self.run_dir/'output/ready.json',process)
            async def receipt(message):
                await output.receipt(message)
                if voice:voice.playback(message)
            client=NuoClient('127.0.0.1',ready['port'],instance_id=self.session,clock_id=CLOCK_ID,
                             on_receipt=receipt,guidance_refresh=True,
                             evidence_mode='replay' if self.replay_dir else 'live')
            output=ContractOutput(client,self.record,validator=parse_message)
            await client.connect()
            if not client.guidance_refresh_ready:raise RuntimeError('播放器缺少连续新证据刷新能力')
            if self.foundation:
                from voice_session import VoiceSession
                voice=VoiceSession(self,output,CLOCK_ID)
                self.voice=voice
                await voice.start()
            model_cfg=json.loads((CONFIG/'model.json').read_text())
            model=self.launch(model_cfg['command'],'model',env=dict(os.environ,**model_cfg['environment']))
            try:await self.model_ready(model)
            except Exception as exc:
                self.record(dict(kind='model_unavailable',reason=str(exc)))
                # 通用告知继续有用，后台请求会有界失败并报告未知。
            vlm,prefix=load_client(NUO,'http://127.0.0.1:8086')
            namer=ObjectNamer(vlm,prefix)
            scene_client,object_prefix=load_client(NUO,'http://127.0.0.1:8086')
            from vlm_adapter import VISUAL_PREFIX
            if self.foundation:
                from question_answer import QuestionAnswer
                scene=QuestionAnswer(scene_client,VISUAL_PREFIX,object_prefix=object_prefix)
            else:scene=SceneQuestion(scene_client,VISUAL_PREFIX,object_prefix=object_prefix)
            def is_current_answer(answer):
                return (not self.stop_requested and self.commands.empty() and scene.current is not None
                        and scene.current['id'] == answer['key'][1])
            speech_refresh = asyncio.create_task(output.keep_dialogue(is_current_answer))
            self.namer=namer
            core=StageOne(FrontSurface(),namer)
            self.core=core
            light_log=(self.run_dir/'light.log').open('x')
            try:
                light=LightClassifier(BOX,light_log)
                self.record(dict(kind='light_ready',value=await asyncio.to_thread(light.wait_ready)))
            except Exception as exc:
                self.record(dict(kind='light_unavailable',reason=str(exc)))
                if light:await asyncio.to_thread(light.close)
                light=None
            if self.stop_requested:raise RuntimeError('已取消启动')
            if self.replay_dir:
                from file_camera import FileCamera
                camera=FileCamera(self.replay_dir)
            else:camera=CameraSource()
            await asyncio.to_thread(camera.start)
            self.record(dict(kind='calibration',value=camera.calibration))
            core.floor=FloorObstacle(camera.calibration['depth'])
            self.state.update(phase='starting',text='等待第一组有效彩深画面',camera=self.replay_dir is None,
                              evidence_mode='replay' if self.replay_dir else 'live')
            source=dict(depthIntrinsics=camera.calibration['depth'],colorIntrinsics=camera.calibration['color'],
                        depthScaleM=camera.scale)
            started=time.monotonic();last_frame=time.monotonic_ns();sequence=0
            first_frame_grace=time.monotonic()+3
            paused=False
            health_announced=False
            mic_fault_announced=False
            confirmation=None
            light_requested=set()
            notice_due={}
            confirmed_names={}
            socket_path=self.run_dir/'control.sock'

            async def voice_command(reader, writer):
                request_id=None
                try:
                    line=await asyncio.wait_for(reader.readline(),1)
                    if len(line)>4096:raise ValueError('控制消息过长')
                    message=json.loads(line);data=message.get('data') or {}
                    request_id=message.get('request_id')
                    if not isinstance(request_id,str) or not request_id:raise ValueError('缺少口令请求编号')
                    now=time.monotonic_ns()//1_000_000
                    if (message.get('session_id')!=self.session or message.get('clock_id')!=CLOCK_ID
                            or not now<=message.get('deadline_mono_ms',0)<=now+1500
                            or data.get('source_kind')!='final_asr'):
                        raise ValueError('控制来源或期限失效')
                    action={'pause_guidance':'pause','resume_guidance':'resume',
                            'end_guidance':'end','query_obstacle':'query','query_scene':'scene'}.get(data.get('action'))
                    if action is None:raise ValueError('该口令不在阶段一范围')
                    self.commands.put_nowait(action)
                    self.record(dict(kind='voice_command',action=action,transcript=data.get('final_transcript')))
                    answer=local_control_reply(request_id)
                except Exception as exc:answer=local_control_reply(request_id,error=exc)
                writer.write((json.dumps(answer)+'\n').encode());await writer.drain();writer.close()

            live_ready=self.run_dir/'mic_live.json'
            if voice:
                await voice.boot_complete()
                paused=voice.paused
                if paused:self.state.update(phase='paused',text='已暂停告知，继续或结束可用')
                mic=voice.microphone
            else:
                socket_server=await asyncio.start_unix_server(voice_command,path=str(socket_path),limit=4096)
                live_ready.write_text(json.dumps(dict(schema='eyes-live-control.v1',mode='live',
                    session_id=self.session,clock_id=CLOCK_ID,socket=str(socket_path))))
                mic=None if self.replay_dir else self.launch(
                    [OUTPUT_PYTHON,str(BOX/'speech_controls.py'),'--live-ready',str(live_ready)],'microphone')
            while not self.stop_requested and time.monotonic()-started<180:
                try:action=self.commands.get_nowait()
                except queue.Empty:action=None
                question=action.get('question') if isinstance(action,dict) else None
                prompt=action.get('prompt') if isinstance(action,dict) else None
                if isinstance(action,dict):action=action['action']
                if voice:voice.write_state()
                if action=='end':break
                if action=='wake_ack':
                    scene.cancel()
                    await output.cancel('explicit_wake')
                    confirmation=dict(text='我在。',key=action,dialogue_kind='ack')
                if action=='confirm_scene':
                    scene.cancel()
                    await output.cancel('confirm_question')
                    confirmation=dict(text=prompt,key='confirm_scene',dialogue_kind='confirm')
                if action=='pause':
                    scene.cancel()
                    if voice:voice.dialogue.reset()
                    paused=True;await output.cancel('user_pause');core.invalidate()
                    self.query_text=None
                    confirmation=dict(text='已暂停。',key='control_pause')
                    self.state.update(phase='paused',text='已暂停告知，继续或结束可用')
                if action=='resume' and paused:
                    scene.cancel()
                    if voice:voice.dialogue.reset()
                    paused=False;self.epoch+=1;core.invalidate()
                    await output.cancel('user_resume')
                    confirmation=dict(text='已继续，正在重新确认。',key='control_resume')
                    self.query_text=None
                    self.state.update(phase='observing',text='重新检查新画面')
                if action in ('ask','scene','query'):
                    active_key = output.active['key'] if output.active else None
                    if not (isinstance(active_key, tuple) and active_key[0] == 'observation'):
                        await output.cancel('new_question')
                    confirmation=None
                    scene.ask(question or ('这是什么' if action == 'query' else '前方有什么？'))
                    self.query_text=None
                    self.record(dict(kind='scene_question',request=scene.current['id'],
                                     question=scene.current['question']))
                mic_ready={}
                try:
                    mic_ready=json.loads((self.run_dir/'microphone/ready.json').read_text())
                    self.state['microphone']=bool(mic and mic.poll() is None and mic_ready.get('microphoneStarted'))
                except (OSError,ValueError):self.state['microphone']=False
                mic_fault=bool(mic and (mic.poll() is not None or mic_ready.get('consecutive_failures',0)>=3))
                if mic_fault:
                    self.state['control_warning']='语音暂不可用，请使用页面暂停或结束'
                    if not mic_fault_announced:
                        mic_fault_announced=True
                        scene.cancel();await output.cancel('microphone_unavailable')
                        if voice:voice.dialogue.reset()
                        confirmation=dict(text='语音暂不可用，请使用页面暂停或结束。',key='microphone_unavailable')
                        self.record(dict(kind='microphone_unavailable',ready=mic_ready))
                elif mic_ready.get('control_transport_ok',True):
                    self.state.pop('control_warning',None)
                    mic_fault_announced=False
                if confirmation:
                    now=time.monotonic_ns()
                    control_fact=dict(observedNs=now,deadlineNs=now+500_000_000,
                                      sourceRef=self.session+':current_control_state')
                    status=await output.maintain(confirmation['text'],confirmation['key'],control_fact)
                    if status=='completed':
                        if voice and confirmation.get('dialogue_kind'):voice.dialogue.completed(confirmation['dialogue_kind'])
                        confirmation=None
                    elif status in FAILED_PLAYBACK:
                        self.record(dict(kind='confirmation_not_completed', key=confirmation['key'], state=status))
                        if voice and confirmation.get('dialogue_kind'):
                            voice.dialogue.reset()
                        confirmation=None
                try:frame=camera.frames.get_nowait()
                except queue.Empty:
                    if self.replay_dir and camera.exhausted:break
                    if sequence==0 and time.monotonic()<first_frame_grace:
                        await asyncio.sleep(.02);continue
                    if time.monotonic_ns()-last_frame>500_000_000:
                        core.invalidate()
                        unanswered=await self.update_answer(output,scene,voice,None,None)
                        self.state.update(text=camera.error or '彩深暂不可用，当前无法判断')
                        engaged=bool(voice and voice.dialogue.status() in ('acknowledging','listening','answering'))
                        if not confirmation and (unanswered or (not paused and not engaged)):
                            now=time.monotonic_ns()
                            health=dict(observedNs=now,deadlineNs=now+500_000_000,
                                        sourceRef=self.session+':current_camera_health')
                            health_text=None if health_announced else '当前看不清前方。'
                            status=(await self.deliver_answer(output,scene,voice,unanswered,health) if unanswered else
                                    await output.maintain(health_text,'health_unknown',health))
                            if status=='completed':
                                if not unanswered:health_announced=True
                    await asyncio.sleep(.02);continue
                last_frame=time.monotonic_ns();sequence+=1
                if not paused:self.state['phase']='observing'
                health_announced=False
                rgb=frame['rgb'];raw=frame['raw']
                # 文件压缩与空间计算不能堵住收音回执和播放器续证。
                await asyncio.to_thread(self.save_frame,sequence,rgb,raw)
                source_ref = f'{self.session}:epoch{self.epoch}:{sequence}'
                if paused:
                    scene_answer = await self.update_answer(output,scene,voice,frame,source_ref)
                    if not confirmation and scene_answer:
                        stamp=frame['observed_ns']
                        basis=dict(observedNs=stamp,deadlineNs=stamp+500_000_000,sourceRef=scene_answer['source'] or 'scene_unknown')
                        await self.deliver_answer(output,scene,voice,scene_answer,basis)
                    continue
                meta=dict(session=self.session,epoch=self.epoch,seq=sequence,sdk_frame=frame['depth_frame'],
                          observed_ns=frame['observed_ns'],now_ns=time.monotonic_ns())
                result=await asyncio.to_thread(core.observe,raw,rgb,camera.scale,meta,
                    lambda fact:project_roi(raw,fact,source,camera.calibration))
                fact,decision=result['fact'],result['decision']
                self.preview = await asyncio.to_thread(self.encode_preview, rgb, result['roi'])
                target=result['target']
                need_light = target and light and target not in light_requested
                need_focus = target and scene.current and scene.current['focused'] and scene.current['source'] is None
                focus_roi = (await asyncio.to_thread(project_roi, raw, fact, source, camera.calibration, context=False)
                             if need_light or need_focus else None)
                subject_frame = dict(frame, focus_roi=focus_roi,
                                     obstacle_id=target.object_id if target else None)
                scene_answer = await self.update_answer(output,scene,voice,subject_frame,source_ref)
                text=decision['text']
                light_name=light.poll(target,time.monotonic_ns()) if light else None
                if light_name and light_name.get('name'):
                    confirmed_names[target] = (light_name['name'], time.monotonic()+5)
                cached_name, name_until = confirmed_names.get(target, (None, 0))
                if time.monotonic() >= name_until:
                    cached_name = None
                if need_light:
                    if focus_roi is not None:
                        light.submit(target,self.run_dir/f'{sequence:06}.jpg',focus_roi,fact)
                    light_requested.add(target)
                    notice_due[target]=time.monotonic()+.18
                if text and target and light:
                    if cached_name:
                        text=f'前方有{cached_name}。'
                    elif light_name is None and time.monotonic()<notice_due.get(target,0):
                        text=None
                if confirmation:
                    playback_text, state = confirmation['text'], None
                else:
                    playback_text, state = await self.deliver_observation(
                        output, core, scene, voice, scene_answer, fact, decision, text)
                if target and (not light or time.monotonic()>=notice_due.get(target,0)):
                    if not cached_name:
                        core.request_name(rgb,result['roi'])
                self.record(dict(kind='observation',seq=sequence,source={k:v for k,v in frame.items() if k not in ('raw','rgb')},
                    fact=fact,target=target.__dict__ if target else None,text=playback_text,output_state=state))
                naming=namer.poll()
                if naming and (not target or naming['target']!=target.__dict__ or
                               time.monotonic()-naming['requested_s']>=namer.max_age_s):
                    naming=None
                self.state.update(text=playback_text or ('前方有障碍，正在观察' if target else fact['reason']),
                    observation=fact['status'],seq=sequence,query=self.query_text,
                    naming=naming,depth_valid_fraction=fact.get('validFraction'),
                    last_frame_mono_ns=last_frame)
        except Exception as exc:
            self.record(dict(kind='error',reason=f'{type(exc).__name__}: {exc}'))
            self.state.update(phase='error',text=str(exc))
        finally:
            if speech_refresh is not None:
                speech_refresh.cancel()
                await asyncio.gather(speech_refresh, return_exceptions=True)
            if voice:await voice.close()
            if core:core.invalidate()
            if socket_server:
                socket_server.close();await socket_server.wait_closed()
                socket_path.unlink(missing_ok=True)
            if output:
                try:await output.cancel('session_end')
                except Exception:pass
            if camera:await asyncio.to_thread(camera.close)
            if client and output and self.state['phase']!='error' and self.replay_dir is None:
                self.state.update(phase='ending',text='相机已停止，正在结束确认',camera=False)
                try:
                    until=time.monotonic()+4
                    while time.monotonic()<until:
                        now=time.monotonic_ns()
                        control_fact=dict(observedNs=now,deadlineNs=now+500_000_000,
                                          sourceRef=self.session+':ended_control_state')
                        if await output.maintain('已结束。','control_end',control_fact)=='completed':break
                        await asyncio.sleep(.05)
                    else:self.record(dict(kind='end_confirmation',state='not_confirmed'))
                except Exception as exc:self.record(dict(kind='end_confirmation',state='failed',reason=str(exc)))
            if client:await client.close()
            if namer:
                await asyncio.to_thread(namer.close)
                self.record(dict(kind='naming_log',entries=namer.log));namer.client.close()
            if scene:await asyncio.to_thread(scene.close)
            if light:await asyncio.to_thread(light.close)
            if 'light_log' in locals():light_log.close()
            for process,log in reversed(self.processes):
                if process.poll() is None:
                    process.terminate()
                    try:await asyncio.to_thread(process.wait,5)
                    except subprocess.TimeoutExpired:process.kill();await asyncio.to_thread(process.wait,3)
                log.close()
            self.processes=[]
            self.state.update(camera=False,microphone=False)
            if self.state['phase']!='error':self.state.update(phase='ended',text='本轮已结束，设备已释放')
            self.record(dict(kind='finished',state=self.state,
                             evidence_mode='replay' if self.replay_dir else 'live'))
            if self.file:self.file.close();self.file=None
            self.running=False

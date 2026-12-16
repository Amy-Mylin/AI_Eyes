"""欢迎、唤醒确认和主控问题使用同一合同播放器。"""
import asyncio
import json
from pathlib import Path
import re
import time

from dialogue import Dialogue, WELCOME, ACK, clean_transcript
from contract_output import FAILED_PLAYBACK


ACK_FOLLOWUP = re.compile(r'(?:前{1,2}方|前面|眼前|面前)(?:有什(?:么)?|是什(?:么)?|有啥)|(?:这|这个)是什么')


class VoiceSession:
    def __init__(self, run, output, clock_id):
        self.run, self.output, self.clock_id = run, output, clock_id
        self.dialogue = Dialogue()
        self.active_outputs = set()
        self.last_wake_audio = None
        self.written_state = None
        self.socket = None
        self.done_boot = False
        self.boot_question = None
        self.pending_ack = False
        self.pending_confirmation = None
        self.pending_control = None
        self.paused = False
        self.welcome_completed = False
        self.state_file = run.run_dir/'voice_state.json'
        self.ready_file = run.run_dir/'voice_ready.json'
        self.driver = None
        self.microphone = None
        self.write_state()

    def write_state(self):
        value = dict(speaking=bool(self.active_outputs),phase=self.dialogue.status(),
                     welcome_completed=self.welcome_completed)
        if value != self.written_state:
            file = self.state_file.with_suffix('.tmp')
            file.write_text(json.dumps(value))
            file.replace(self.state_file)
            self.written_state = value
        self.run.state['dialogue'] = value['phase']
        self.run.state['speaking'] = value['speaking']

    def playback(self, message):
        data = message.get('data') or {}
        event_id = data.get('source_event_id')
        if not event_id:return
        state = data.get('state')
        stamp = data.get('occurred_mono_ms')
        active = self.output.active
        if (state == 'started' and type(stamp) is int and active
                and active['id'] == event_id and active['key'] == 'wake_ack'):
            self.last_wake_audio = (event_id, stamp, None)
        if state in ('queued','started'):
            self.active_outputs.add(event_id)
        elif state in ('completed','cancelled','failed','dropped_stale'):
            self.active_outputs.discard(event_id)
            if self.last_wake_audio and self.last_wake_audio[0] == event_id and type(stamp) is int:
                self.last_wake_audio = (event_id, self.last_wake_audio[1], stamp)
        self.write_state()

    def remove_ack_echo(self, text, start, end, own_speech):
        if start is not None and self.last_wake_audio and text.startswith('我在'):
            _, ack_start, ack_end = self.last_wake_audio
            if end >= ack_start and start <= (ack_end if ack_end is not None else ack_start + 1700) + 300:
                suffix = clean_transcript(text[2:])
                if not suffix:
                    return '', own_speech
                if ACK_FOLLOWUP.fullmatch(suffix):
                    return suffix, False
        return text, own_speech

    async def receive(self, reader, writer):
        request_id = None
        try:
            raw = await asyncio.wait_for(reader.readline(),1)
            if len(raw)>4096:raise ValueError('语音消息过长')
            message = json.loads(raw)
            request_id = message.get('request_id')
            now = time.monotonic_ns()//1_000_000
            data = message.get('data') or {}
            if (not request_id or message.get('session_id')!=self.run.session or
                    message.get('clock_id')!=self.clock_id or
                    not now<=message.get('deadline_mono_ms',0)<=now+1500 or
                    data.get('source_kind')!=('final_asr_file_replay' if self.run.replay_dir else 'final_asr')):
                raise ValueError('语音来源或期限无效')
            start = data.get('speech_started_ms')
            if start is None:
                start = data.get('audio_start_ms')
            end = data.get('audio_end_ms')
            if any(value is not None for value in (start, end)):
                if not (type(start) is int and type(end) is int and now-45_000 <= start <= end <= now):
                    raise ValueError('语音采集时间无效')
            transcript = clean_transcript(data.get('final_transcript'))
            text, own_speech = self.remove_ack_echo(transcript, start, end, data.get('own_speech') is True)
            if text != transcript:
                self.run.record(dict(kind='ack_echo_filtered', text=transcript, retained=text, received_ms=now))
            decision = self.dialogue.accept(text, keyword_hit=data.get('keyword_hit') is True,
                own_speech=own_speech, speech_start=None if start is None else start/1000,
                speech_end=None if end is None else end/1000)
            if decision:
                self.run.record(dict(kind='dialogue_input',text=data.get('final_transcript'),decision=decision,**{
                    k:data.get(k) for k in ('keyword_hit','own_speech','audio_start_ms','speech_started_ms',
                                          'audio_end_ms','asr_final_ms','submitted_ms')},
                    received_ms=now))
                if not self.done_boot:
                    if decision['action']=='wake_ack':
                        self.pending_ack=True
                        self.pending_confirmation=None;self.boot_question=None
                    elif decision['action']=='confirm_scene':
                        self.pending_confirmation=decision
                        self.pending_ack=False;self.boot_question=None
                    elif decision['action']=='ask':
                        self.boot_question=decision
                        self.pending_ack=False;self.pending_confirmation=None
                    elif decision['action']=='end':self.run.stop_requested=True
                    elif decision['action'] in ('pause','resume'):
                        self.paused=decision['action']=='pause'
                        self.pending_control=decision['action']
                elif decision['action'] != 'listen':
                    self.run.commands.put_nowait(decision)
            self.write_state()
            response=dict(request_id=request_id,status='ok',data=dict(operation_state='pending',accepted=bool(decision)))
        except Exception as exc:response=dict(request_id=request_id,status='error',reason=str(exc))
        writer.write((json.dumps(response)+'\n').encode());await writer.drain();writer.close()

    async def start(self):
        path = self.run.run_dir/'voice.sock'
        self.socket = await asyncio.start_unix_server(self.receive,path=str(path),limit=4096)
        self.ready_file.write_text(json.dumps(dict(socket=str(path),clock_id=self.clock_id,session_id=self.run.session)))
        from acceptance_runtime import OUTPUT_PYTHON
        if self.run.replay_dir:
            self.driver=asyncio.create_task(self.boot_driver())
            return
        mic = self.run.launch([OUTPUT_PYTHON,str(Path(__file__).with_name('voice_input.py')),
                              '--ready',str(self.ready_file)],'microphone')
        self.microphone=mic
        for _ in range(200):
            if self.run.stop_requested:raise RuntimeError('启动已取消')
            if mic.poll() is not None:raise RuntimeError('小鹿收音启动失败')
            try:
                if json.loads((self.run.run_dir/'microphone/ready.json').read_text())['microphoneStarted']:break
            except (OSError,ValueError,KeyError):pass
            await asyncio.sleep(.1)
        else:raise TimeoutError('小鹿收音准备超时')
        self.run.state['microphone']=True
        self.driver=asyncio.create_task(self.boot_driver())

    async def boot_driver(self):
        text = WELCOME if self.dialogue.phase == 'preparing' else None
        key,kind = 'startup_welcome','welcome'
        while not self.run.stop_requested:
            if self.pending_control:
                action=self.pending_control;self.pending_control=None
                await self.output.cancel('startup_user_control')
                self.dialogue.reset()
                text='已暂停。' if action=='pause' else '已继续，正在重新确认。'
                key,kind='boot_control_'+action,'control'
            if text is not None:
                self.run.state['text']=text
                now=time.monotonic_ns()
                fact=dict(observedNs=now,deadlineNs=now+500_000_000,sourceRef='current_startup_dialogue_state')
                state=await self.output.maintain(text,key,fact)
                if state=='completed':
                    if kind=='welcome':self.welcome_completed=True
                    self.dialogue.completed(kind);text=None;self.write_state()
                elif state in FAILED_PLAYBACK:
                    self.run.record(dict(kind='confirmation_not_completed',key=key,state=state))
                    self.dialogue.reset()
                    text=None
                    self.write_state()
            if text is None and self.pending_ack:
                self.pending_ack=False;text,key,kind=ACK,'wake_ack','ack'
            if text is None and self.pending_confirmation:
                text,key,kind=self.pending_confirmation['prompt'],'confirm_scene','confirm'
                self.pending_confirmation=None
            if self.done_boot and text is None:break
            await asyncio.sleep(.05)

    async def boot_complete(self):
        self.done_boot=True
        await self.driver
        if self.boot_question:self.run.commands.put_nowait(self.boot_question)

    async def close(self):
        self.run.stop_requested=True
        if self.driver:
            self.driver.cancel()
            await asyncio.gather(self.driver,return_exceptions=True)
        if self.socket:self.socket.close();await self.socket.wait_closed()
        self.ready_file.unlink(missing_ok=True)
        (self.run.run_dir/'voice.sock').unlink(missing_ok=True)

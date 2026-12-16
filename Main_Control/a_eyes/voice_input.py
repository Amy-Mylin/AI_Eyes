"""一个麦克风前端并行运行关键词和完整语音分段，向主控提交带证据的话语。"""
import argparse
import asyncio
from collections import deque
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from dialogue import SHORT_WAKE, clean_transcript

BOX = Path('/home/mylin/Desktop/Eyes/experience_stage1')
CONFIG = Path('/home/mylin/Downloads/peizhi/experience_stage1/microphone.json')
NUO = Path('/home/mylin/Desktop/Nuo')


class IntentDelivery:
    """一次话语只提交一次；回执超时不等于未受理，不能自动重发。"""
    def __init__(self, sender):
        self.sender = sender
        self.failures = 0

    async def submit(self, message, socket):
        try:
            response = await self.sender(message, socket)
        except (TimeoutError, OSError, ValueError, RuntimeError) as exc:
            self.failures += 1
            return dict(request_id=message['request_id'], status='unknown',
                        reason=f'{type(exc).__name__}: {exc}', retry_sent=False)
        self.failures = 0
        return response


def prepare():
    config = json.loads(CONFIG.read_text())
    sys.path.insert(0, config['receiver_src'])
    spec = importlib.util.spec_from_file_location('xiaolu_existing_mic', BOX/'modules/serve_control_mic.py')
    mic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mic)
    return config, mic


class Tap:
    def __init__(self, source, kws, state_file):
        self.source, self.kws, self.state_file = source, kws, state_file
        self.hits = deque(maxlen=16)
        self.own_audio = deque(maxlen=4000)

    def frame(self, frame, callback):
        try:
            speaking = json.loads(self.state_file.read_text()).get('speaking', True)
        except (OSError, ValueError):
            speaking = True
        if speaking:
            self.own_audio.append(frame.t_start_ms)
            self.kws.reset()
        else:
            hit = self.kws.accept(frame)
            if hit:
                self.hits.append(frame.t_start_ms)
        callback(frame)

    def start(self, callback):
        self.source.start(lambda frame:self.frame(frame, callback))

    def stop(self):
        self.source.stop()
        self.kws.close()

    def evidence(self, utterance, speech_started_ms=None):
        start, end = utterance.t_audio_start_ms, utterance.t_audio_end_ms
        onset = speech_started_ms if speech_started_ms is not None else start
        return dict(keyword_hit=any(start-300 <= hit <= end+300 for hit in self.hits),
                    own_speech=any(onset <= tick <= end for tick in self.own_audio))


def wake_vad(config, tap):
    from aieyes.audio.vad import EnergyVad

    class WakeVad(EnergyVad):
        speech_started_ms = None
        partial = ''

        def _enter_speech(self):
            self.speech_started_ms = int(self._cand[0].t_start_ms)
            self.partial = ''
            return super()._enter_speech()

        def remember_partial(self, text, timestamp):
            self.partial = clean_transcript(text)

        def _accept_in_speech(self, frame, level, duration):
            silence_ms = self.cfg.min_silence_ms
            start = self.speech_started_ms
            short_call = (start is not None and (self.partial == '小' or SHORT_WAKE.fullmatch(self.partial))
                          and frame.t_start_ms - start <= 2000
                          and any(start - 100 <= hit <= frame.t_start_ms for hit in tap.hits))
            if short_call:
                self.cfg.min_silence_ms = min(300, silence_ms)
            try:
                return super()._accept_in_speech(frame, level, duration)
            finally:
                self.cfg.min_silence_ms = silence_ms

    return WakeVad(config)


async def serve(args):
    config, mic = prepare()
    from aieyes.config import AudioConfig, VadConfig
    from aieyes.audio.capture import SoundDeviceSource
    from aieyes.speech.kws import SherpaKws
    ready = json.loads(args.ready.read_text())
    folder = args.ready.parent/'microphone'
    folder.mkdir(exist_ok=False)
    kws = SherpaKws(model_dir=NUO/'models/kws/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01',
                   keywords_file=CONFIG.parent/'xiaolu_keywords.txt')
    checked = mic.preflight(config)
    os.environ.update(XDG_RUNTIME_DIR=f'/run/user/{os.getuid()}',
                      PIPEWIRE_NODE=checked['source']['node_name'],
                      PIPEWIRE_ALSA='{ node.dont-fallback=true node.dont-reconnect=true }')
    audio = AudioConfig(sample_rate=16000, frame_ms=20, input_device=checked['portaudio_pipewire_device_index'])
    source = SoundDeviceSource(audio, sample_rate=16000, frame_ms=20,
                               device=checked['portaudio_pipewire_device_index'])
    tap = Tap(source, kws, args.ready.parent/'voice_state.json')
    vad = wake_vad(VadConfig(), tap)
    frontend = mic.make_complete_frontend_class()(tap, kws=None, vad=vad,
                   asr=mic.make_final_asr_class()(model_dir=config['asr_model_dir']))
    frontend.on_partial = vad.remember_partial
    loop = asyncio.get_running_loop()
    pending = asyncio.Queue(maxsize=4)
    stopped = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stopped.set)
    def received(utterance):
        onset = vad.speech_started_ms
        evidence = tap.evidence(utterance, onset)
        def enqueue():
            if pending.full():pending.get_nowait()
            pending.put_nowait((utterance, evidence, onset))
        loop.call_soon_threadsafe(enqueue)
    frontend.on_utterance = received
    try:
        # 关键词先加载，避免第一个真实音频块承担当次冷启动。
        from aieyes.interfaces import AudioFrame
        kws.accept(AudioFrame(np.zeros(320, np.float32), 0))
        kws.reset()
        frontend.start()
        until = time.monotonic()+2
        while time.monotonic()<until:
            route = mic.check_input_route(os.getpid(), checked['source']['id'], mic.pipewire_dump())
            if route['verified']:break
            await asyncio.sleep(.05)
        if not route['verified']:raise RuntimeError('小鹿麦克风声路未核对通过')
        frontend.set_listening(True)
        (folder/'ready.json').write_text(json.dumps(dict(microphoneStarted=True, route=route)))
        number = 0
        delivery = IntentDelivery(mic.send_intent)
        while not stopped.is_set():
            try:utterance, evidence, onset = await asyncio.wait_for(pending.get(), .5)
            except asyncio.TimeoutError:
                if not args.ready.is_file():break
                continue
            number += 1
            now = time.monotonic_ns()//1_000_000
            timing = dict(audio_start_ms=utterance.t_audio_start_ms, speech_started_ms=onset,
                          audio_end_ms=utterance.t_audio_end_ms,
                          asr_final_ms=utterance.t_final_ms, submitted_ms=now)
            if now-utterance.t_final_ms>1000:
                with (folder/'utterances.jsonl').open('a') as log:
                    log.write(json.dumps(dict(text=utterance.text, **evidence, **timing,
                        response=dict(status='expired_before_submit')),ensure_ascii=False)+'\n')
                continue
            message = dict(request_id=f'voice-{os.getpid()}-{number}',session_id=ready['session_id'],
                clock_id=ready['clock_id'],deadline_mono_ms=now+1000,
                data=dict(action='speech_utterance',source_kind='final_asr',
                          final_transcript=utterance.text,**evidence,**timing))
            response = await delivery.submit(message, ready['socket'])
            health = dict(microphoneStarted=True, route=route,
                          control_transport_ok=response.get('status') != 'unknown',
                          consecutive_failures=delivery.failures)
            temporary = folder/'ready.tmp'
            temporary.write_text(json.dumps(health));temporary.replace(folder/'ready.json')
            with (folder/'utterances.jsonl').open('a') as log:
                log.write(json.dumps(dict(text=utterance.text,**evidence,**timing,
                    replied_ms=time.monotonic_ns()//1_000_000,response=response),ensure_ascii=False)+'\n')
    finally:
        frontend.stop()
        (folder/'ready.json').write_text(json.dumps(dict(microphoneStarted=False)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ready',type=Path,required=True)
    asyncio.run(serve(parser.parse_args()))

"""真实本机TCP及交互引擎的普通提示续期核对，假TTS/静音出口。"""
import asyncio
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))
sys.path.insert(0, str(HERE.parents[1]))
from nuo_client import NuoClient, mono_ms


async def run(actual_tts=False):
    spec = importlib.util.spec_from_file_location('receiver_fixture',
        HERE / 'tests/integration/test_contract_engine.py')
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)

    class Sink(f.FakeSink):
        def __init__(self):
            super().__init__(total_ms=1800)
            self.starts = []

        def play(self, pcm, sample_rate, *, piece_id='', text=''):
            self.starts.append((mono_ms(), piece_id, text))
            if actual_tts:
                self.total_ms = round(len(pcm) * 1000 / sample_rate)
            return super().play(pcm, sample_rate, piece_id=piece_id, text=text)

    sink = Sink()
    cfg = f._cfg(f._free_port())
    tts = f.FakeTts()
    durations = {}
    if actual_tts:
        from aieyes.speech.tts import PiperTts
        from aieyes.config import TtsConfig
        piper = PiperTts(TtsConfig(),
            model_dir=Path('/home/mylin/Desktop/Eyes/control_stack/models/tts/piper-zh_CN-huayan-medium'),
            voice_path='/home/mylin/Desktop/Eyes/control_stack/models/tts/piper-zh_CN-huayan-medium/zh_CN-huayan-medium.onnx')
        phrases = ['前方有障碍，建议从右侧绕。', '前方有障碍，建议从左侧绕。',
                   '请向右转头，我确认一下前方空间。', '停！', '我在']
        audio = {text: piper.synth(text) for text in phrases}
        durations = {text: round(len(item.pcm)*1000/item.sample_rate)
                     for text,item in audio.items()}
        class CachedTts:
            def synth(self, text):
                return audio[text]
        tts = CachedTts()
    engine = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
        sink=sink, tts=tts, chat=f.FakeChat())
    link = f.ContractLink(cfg, engine=engine)
    engine.attach_contract(link)
    receipts = []
    async def receipt(message):
        receipts.append(message)
    client = NuoClient('127.0.0.1', cfg.contract.port, instance_id='ordinary-refresh-fixture',
        clock_id=f.CLOCK_ID, evidence_mode='synthetic', guidance_refresh=True,
        on_receipt=receipt)
    serial = 0
    def message(event_id, priority, text, issued, *, refresh=False):
        nonlocal serial
        serial += 1
        data = dict(event_id=event_id, sequence=serial, priority=priority,
            issued_mono_ms=issued, valid_until_mono_ms=mono_ms()+400,
            state_id='proof-'+event_id, text=text, supersedes_event_id=None,
            interrupt_policy='preempt_ordinary' if priority=='emergency' else 'replace_navigation')
        if refresh:
            data['refresh'] = True
        return client._envelope('guidance.event', data)
    def states(event_id):
        return [m['data']['state'] for m in receipts if m.get('type')=='playback.status'
                and m.get('data',{}).get('source_event_id')==event_id]
    results = []
    sink.start()
    try:
        await engine.start()
        await link.start()
        await client.connect()
        for priority, text in [('navigation','前方有障碍，建议从右侧绕。'),
                               ('information','请向右转头，我确认一下前方空间。')]:
            issued = mono_ms()
            event_id = 'long-'+priority
            await client.publish([message(event_id, priority, text, issued)])
            await f._wait_for(lambda: 'started' in states(event_id))
            for _ in range(70):
                if 'completed' in states(event_id):
                    break
                await asyncio.sleep(.10)
                await client.publish([message(event_id, priority, text, issued, refresh=True)])
            await f._wait_for(lambda: 'completed' in states(event_id))
            assert states(event_id).count('started')==1, states(event_id)
            assert states(event_id).count('completed')==1, states(event_id)
            results.append(dict(priority=priority, states=states(event_id)))
            before = len(sink.starts)
            await client.publish([message(event_id, priority, text, issued, refresh=True)])
            assert len(sink.starts)==before
        issued = mono_ms()
        await client.publish([message('expires','navigation','前方有障碍，建议从左侧绕。',issued)])
        await f._wait_for(lambda:'started' in states('expires'))
        await f._wait_for(lambda:'cancelled' in states('expires'), timeout_s=2)
        assert 'completed' not in states('expires')
        await f._wait_for(lambda:engine.state is f.InteractionState.LISTENING)
        issued = mono_ms()
        await client.publish([message('preempted','navigation','前方有障碍，建议从右侧绕。',issued)])
        await f._wait_for(lambda:'started' in states('preempted'))
        await client.publish([message('urgent','emergency','停！',mono_ms())])
        await f._wait_for(lambda:'cancelled' in states('preempted'))
        await f._wait_for(lambda:'started' in states('urgent'))
        return dict(evidence_mode='synthetic_tcp_silent_sink', deviceOpened=False,
                    actualPiperSynthesis=actual_tts, pcmDurationMs=durations,
                    continuous=results, expiredCancelled=True, emergencyPreempted=True)
    finally:
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--actual-tts', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args.actual_tts))
    if args.out:
        args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))

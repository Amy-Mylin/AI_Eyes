"""将本轮实际告知送队友真实交互引擎与TCP，终端为按PCM时长计时的静音替身。"""
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import wave

import numpy as np


async def run(root, nuo):
    sys.path.insert(0,str(nuo/'src'))
    path=nuo/'tests/integration/test_contract_engine.py'
    spec=importlib.util.spec_from_file_location('stage1_output_fixture',path)
    f=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    out=root/'results/output_engine_02'
    out.mkdir(exist_ok=False)
    events=json.loads((root/'results/nx_async_02/vlm_True.json').read_text())['receipts']
    operations=[]

    class TimedSink(f.FakeSink):
        def play(self,pcm,sample_rate,*,piece_id='',text=''):
            self.total_ms=round(len(pcm)*1000/sample_rate)
            operations.append(dict(text=text,piece_id=piece_id,pcm_samples=len(pcm),
                sample_rate=sample_rate,seconds=len(pcm)/sample_rate,
                pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),output='timed_null_sink'))
            return super().play(pcm,sample_rate,piece_id=piece_id,text=text)

    class SavedTts(f.FakeTts):
        def synth(self,text):
            manifest=json.loads((root/'assets/manifest.json').read_text())
            meta=manifest[text]
            wav=root/'assets'/meta['file']
            if hashlib.sha256(wav.read_bytes()).hexdigest()!=meta['sha256']:
                raise ValueError('缓存摘要不一致')
            with wave.open(str(wav)) as sound:
                rate=sound.getframerate();data=sound.readframes(sound.getnframes())
            return f.TtsAudio(pcm=np.frombuffer(data,dtype='<i2').astype(np.float32)/32768,
                              sample_rate=rate,text=text)

    cfg=f._cfg(f._free_port())
    cfg.tts.max_segment_chars=100
    sink=TimedSink()
    engine=f.InteractionEngine(cfg=cfg,bus=f.EventBus(),frontend=f.FakeFrontend(),sink=sink,
        tts=SavedTts(),chat=f.FakeChat(),evidence=f.JsonlEvidenceLogger(out/'engine.jsonl'))
    link=f.ContractLink(cfg,engine=engine,record=engine._record)
    engine.attach_contract(link)
    client=f.FixtureClient('127.0.0.1',cfg.contract.port,clock_id=f.CLOCK_ID,evidence_mode='synthetic')
    try:
        sink.start()
        await engine.start();await link.start();await client.connect()
        await f._wait_for(lambda:link.peer_clock_ok)
        for event in events:
            await client.send_guidance(event_id=event['event_id'],priority='information',
                interrupt_policy='queue',text=event['text'],valid_for_ms=500)
            await f._wait_for(lambda:any(msg.type=='playback.status' and
                msg.data.get('source_event_id')==event['event_id'] and
                msg.data.get('state')=='completed' for msg in client.events),timeout_s=6)
        statuses=[dict(type=m.type,data=m.data) for m in client.events if m.type=='playback.status']
        (out/'summary.json').write_text(json.dumps(dict(mode='real_Nuo_engine_TCP_saved_PCM_timed_null_sink',
            events=events,operations=operations,statuses=statuses,real_sound=False,
            engine_sha256=hashlib.sha256((nuo/'src/aieyes/interaction/engine.py').read_bytes()).hexdigest()),
            ensure_ascii=False,indent=2))
    finally:
        await client.close();await link.stop();await engine.stop();sink.close()


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    asyncio.run(run(root,Path('/home/mylin/Desktop/Nuo')))

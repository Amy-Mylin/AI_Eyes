"""仅在盒端独立试验目录运行：现有离线Piper、合同TCP与计时静音出口。"""
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import wave

ROOT=Path(__file__).resolve().parent
STAGE=Path('/home/mylin/Desktop/Eyes/experience_stage1')

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

async def main(request):
    began=time.monotonic()
    config=json.loads(Path('/home/mylin/Downloads/peizhi/experience_stage1/output.json').read_text())
    sys.path[:0]=[config['receiver_src'],str(STAGE)]
    output=module('cloud_existing_output',STAGE/'output/serve_output.py')
    f=module('cloud_existing_fixture',Path('/home/mylin/Desktop/Nuo/tests/integration/test_contract_engine.py'))
    from contract_output import ContractOutput
    from aieyes.contract.schema import Message
    import numpy as np
    folder=ROOT/'数据'/request['run_id'];folder.mkdir(parents=True,exist_ok=False)
    operations=[]
    class Sink(f.FakeSink):
        def play(self,pcm,sample_rate,*,piece_id='',text=''):
            self.total_ms=round(len(pcm)*1000/sample_rate)
            operations.append(dict(text=text,pcm_samples=len(pcm),sample_rate=sample_rate,
                sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),started_mono=time.monotonic()))
            with wave.open(str(folder/f'{len(operations)}.wav'),'wb') as wav:
                wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(sample_rate)
                wav.writeframes((np.clip(pcm,-1,1)*32767).astype('<i2').tobytes())
            return super().play(pcm,sample_rate,piece_id=piece_id,text=text)
    cfg=f._cfg(f._free_port());cfg.tts.max_segment_chars=100
    sink=Sink();tts=output.CachedPiperTts(config,{})
    class Engine(output.make_output_engine_class()):
        def contract_capabilities(self):
            value=super().contract_capabilities();value['supported_evidence_modes']=['synthetic']
            return value
    engine=Engine(cfg=cfg,bus=f.EventBus(),frontend=f.FakeFrontend(),sink=sink,
        tts=tts,chat=f.FakeChat(),evidence=f.JsonlEvidenceLogger(folder/'engine.jsonl'))
    link=f.ContractLink(cfg,engine=engine,record=engine._record);engine.attach_contract(link)
    client=f.FixtureClient('127.0.0.1',cfg.contract.port,clock_id=f.CLOCK_ID,evidence_mode='synthetic')
    client.responder.capabilities.update(guidance_refresh=True,guidance_single_segment=True)
    receipts=[]
    try:
        sink.start();await engine.start();await link.start();await client.connect()
        await f._wait_for(lambda:link.peer_clock_ok)
        # 使用现有普通问答续证出口；回答属于保存图，不借用当前相机有效期。
        class Adapter:
            evidence_mode='synthetic';instance_id='cloud-trial';clock_id=f.CLOCK_ID
            async def publish(self,messages):
                for message in messages: await client.send(Message.from_dict(message))
        adapter=Adapter()
        delivery=ContractOutput(adapter,receipts.append)
        answer=dict(text=request['text'],key=('cloud_saved_image',request['run_id']),source='voice_only',basis='snapshot')
        seen=0;deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            for event in client.events[seen:]:
                if event.type=='playback.status':
                    await delivery.receipt(dict(type=event.type,data=event.data))
            seen=len(client.events)
            state=await delivery.maintain_dialogue(answer)
            if state=='completed':break
            if state in ('failed','cancelled','stale','not_sent','dropped_stale'):raise RuntimeError(state)
            await asyncio.sleep(.05)
        else:raise TimeoutError('silent_output_timeout')
        end=time.monotonic()
        result=dict(status='completed',output='real_engine_TCP_Piper_timed_null_sink',
            physical_audio=False,audio_stream_opened=False,operations=operations,
            playback=[dict(type=e.type,data=e.data) for e in client.events if e.type=='playback.status'],
            bridge_to_null_sink_start_ms=round((operations[0]['started_mono']-began)*1000,3),
            start_to_return_ms=round((end-operations[0]['started_mono'])*1000,3),
            reused_sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                STAGE/'contract_output.py',STAGE/'output/serve_output.py',
                Path(config['receiver_src'])/'aieyes/interaction/engine.py']})
        (folder/'playback.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False))
        return result
    finally:
        await client.close();await link.stop();await engine.stop();sink.close()

if __name__=='__main__':
    request=json.load(sys.stdin)
    if not request['run_id'].replace('_','').isalnum() or len(request['text'])>350:raise ValueError('invalid_input')
    asyncio.run(main(request))

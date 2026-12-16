"""启动限时私有交互引擎供文件回放联调，输出为静音PCM计时器。"""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from guidance_tts import GuidanceTts
from nuo_client import mono_ms


async def serve(args):
    sys.path.insert(0,str(args.nuo/'src'))
    path=args.nuo/'tests/integration/test_contract_engine.py'
    spec=importlib.util.spec_from_file_location('silent_nuo_fixture',path)
    fixture=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    operations=[]
    class Output(fixture.FakeSink):
        def play(self,pcm,sample_rate,*,piece_id='',text=''):
            self.total_ms=round(len(pcm)*1000/sample_rate)
            operations.append({'op':'silent_start','at':mono_ms(),'piece':piece_id,'text':text})
            return super().play(pcm,sample_rate,piece_id=piece_id,text=text)
        def cancel(self):
            operations.append({'op':'silent_cancel','at':mono_ms(),'active':self.is_playing})
            super().cancel()
    cfg=fixture._cfg(fixture._free_port())
    sink=Output()
    tts=GuidanceTts(fixture.FakeTts(),args.assets,fixture.TtsAudio)
    engine=fixture.InteractionEngine(cfg=cfg,bus=fixture.EventBus(),frontend=fixture.FakeFrontend(),
        sink=sink,tts=tts,chat=fixture.FakeChat(),scene=None,identity=None,
        evidence=fixture.JsonlEvidenceLogger(args.out/'engine.jsonl'))
    link=fixture.ContractLink(cfg,engine=engine,record=engine._record)
    engine.attach_contract(link)
    talk=None
    try:
        sink.start()
        await engine.start()
        await link.start()
        endpoint={'host':'127.0.0.1','port':cfg.contract.port,'clock_id':fixture.CLOCK_ID,
                  'evidence_mode':'synthetic','source':'private silent Nuo engine',
                  'engine_sha256':hashlib.sha256((args.nuo/'src/aieyes/interaction/engine.py').read_bytes()).hexdigest()}
        (args.out/'endpoint.json').write_text(json.dumps(endpoint))
        print(json.dumps(endpoint),flush=True)
        await fixture._wait_for(lambda:link.peer_clock_ok,timeout_s=args.seconds)
        sentence=json.loads((args.assets/'phrases.json').read_text())['ground_seen']
        talk=asyncio.create_task(engine._speak(sentence,kind='answer'))
        await fixture._wait_for(lambda:link.peer is None,timeout_s=args.seconds)
        await asyncio.sleep(.2)
    finally:
        await link.stop()
        await engine.stop()
        if talk:
            await asyncio.gather(talk,return_exceptions=True)
        sink.close()
        (args.out/'output.json').write_text(json.dumps({'mode':'silent PCM output, no audio hardware',
                                                     'operations':operations},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('nuo','assets','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=180)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    asyncio.run(serve(args))

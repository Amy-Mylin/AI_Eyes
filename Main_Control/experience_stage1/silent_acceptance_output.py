"""冻结播放器内核的显式replay出口，按实际PCM长度计时，不导入物理AudioSink。"""
import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import signal
import sys


async def serve(config):
    sys.path.insert(0,config['receiver_src'])
    root=Path(__file__).resolve().parent
    spec=importlib.util.spec_from_file_location('stage1_frozen_output',root/'output/serve_output.py')
    output=importlib.util.module_from_spec(spec);spec.loader.exec_module(output)
    fixture_path=Path('/home/mylin/Desktop/Nuo/tests/integration/test_contract_engine.py')
    spec=importlib.util.spec_from_file_location('stage1_timed_sink',fixture_path)
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    from aieyes.clock import CLOCK_ID
    from aieyes.config import AppConfig
    cfg=AppConfig();cfg.contract.enabled=True;cfg.contract.host='127.0.0.1';cfg.contract.port=config['port']
    cfg.evidence_mode='replay';cfg.tts.max_segment_chars=100
    assets=output.cached_phrases(config['assets_dir'],expected_voice=config['expected_voice'],
                                expected_manifest=config['expected_manifest'])[0]
    tts=output.CachedPiperTts(config,assets)
    class Sink(f.FakeSink):
        def play(self,pcm,sample_rate,*,piece_id='',text=''):
            self.total_ms=round(len(pcm)*1000/sample_rate)
            return super().play(pcm,sample_rate,piece_id=piece_id,text=text)
    class Engine(output.make_output_engine_class()):
        def contract_capabilities(self):
            data=super().contract_capabilities()
            data['supported_evidence_modes']=['replay']
            data['service']['backend']='stage1-replay-timed-null-sink'
            return data
    folder=Path(config['results_dir']);folder.mkdir(parents=True,exist_ok=False)
    sink=Sink()
    engine=Engine(cfg=cfg,bus=f.EventBus(),frontend=f.FakeFrontend(),sink=sink,tts=tts,chat=f.FakeChat(),
                  evidence=f.JsonlEvidenceLogger(folder/'engine.jsonl'))
    link=f.ContractLink(cfg,engine=engine,record=engine._record);engine.attach_contract(link)
    stopped=asyncio.Event()
    loop=asyncio.get_running_loop()
    for sig in (signal.SIGINT,signal.SIGTERM):loop.add_signal_handler(sig,stopped.set)
    try:
        sink.start();await engine.start();await link.start()
        (folder/'ready.json').write_text(json.dumps(dict(status='listening',port=config['port'],
            clock_id=CLOCK_ID,evidence_mode='replay',output_kind='timed_null_sink',audioStreamOpened=False)))
        await stopped.wait()
    finally:
        await link.stop();await engine.stop();sink.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--start',action='store_true')
    args=parser.parse_args()
    if args.start:asyncio.run(serve(json.loads(args.config.read_text())))

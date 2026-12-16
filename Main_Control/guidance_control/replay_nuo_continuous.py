"""保存的逐帧风险驱动私有 Nuo TCP 引擎，音频仅交静音计时出口。"""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import wave
from threading import Event

import numpy as np
from nuo_client import NuoClient, mono_ms
from guidance_tts import GuidanceTts


async def replay(args):
    sys.path.insert(0, str(args.nuo / 'src'))
    fixture_path = args.nuo / 'tests/integration/test_contract_engine.py'
    spec = importlib.util.spec_from_file_location('private_nuo_fixture', fixture_path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    saved = json.loads(args.trace.read_text())
    rows = [row for row in saved['rows'] if 3187 <= row['seq'] <= 3249]
    assert len(rows) == 63
    text = json.loads((args.assets / 'phrases.json').read_text())['ground_blocked']
    wav_path = args.assets / 'ground_blocked.wav'
    with wave.open(str(wav_path)) as wav:
        rate = wav.getframerate()
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype('float32') / 32768
    busy = Event()
    class RecordedTts(fixture.FakeTts):
        def synth(self, sentence):
            if args.case == 'tts_busy' and sentence == '这是一段正在进行的普通回答。':
                busy.set()
                import time
                time.sleep(3)
            if sentence.rstrip('。') == text.rstrip('。'):
                return fixture.TtsAudio(pcm=pcm, sample_rate=rate, text=sentence)
            return super().synth(sentence)
    operations = []
    class SilentOutput(fixture.FakeSink):
        def play(self, data, sample_rate, *, piece_id='', text=''):
            self.total_ms = round(len(data) * 1000 / sample_rate)
            operations.append({'op':'start', 'at':mono_ms(), 'piece':piece_id, 'text':text})
            return super().play(data, sample_rate, piece_id=piece_id, text=text)
        def cancel(self):
            operations.append({'op':'cancel', 'at':mono_ms(), 'active':self.is_playing})
            super().cancel()
    sink = SilentOutput()
    cfg = fixture._cfg(fixture._free_port())
    engine = fixture.InteractionEngine(cfg=cfg, bus=fixture.EventBus(), frontend=fixture.FakeFrontend(),
        sink=sink, tts=GuidanceTts(RecordedTts(),args.assets,fixture.TtsAudio), chat=fixture.FakeChat(), scene=None, identity=None,
        evidence=fixture.JsonlEvidenceLogger(args.out / 'engine.jsonl'))
    link = fixture.ContractLink(cfg, engine=engine, record=engine._record)
    engine.attach_contract(link)
    receipts = []
    coordinator = None
    control = None
    source = None
    async def collect(message):
        receipts.append({'at':mono_ms(), 'message':message})
        if coordinator is not None:
            await coordinator.on_receipt(message)
    client = NuoClient('127.0.0.1',cfg.contract.port,instance_id='continuous-private',
                      clock_id=fixture.CLOCK_ID,on_receipt=collect,evidence_mode='synthetic',
                      guidance_refresh=args.case != 'legacy')
    sent = []
    task = None
    pump_task = None
    pump_errors = []
    try:
        sink.start()
        await engine.start()
        await link.start()
        if args.pipeline:
            from control import GuidanceControl
            from producer import CandidateCoordinator, ObstacleContractPlayer
            control = GuidanceControl(instance_id=client.instance_id, fixture_mode=True)
            source = ObstacleContractPlayer(session=saved['session'], producer_id=client.instance_id,
                clock_id=fixture.CLOCK_ID,evidence_mode='synthetic')
            coordinator = CandidateCoordinator(source,control,client)
            await coordinator.connect_output()
            # 仍保留原文回执，主控在自己的事件泵消费，不在网络回调中重入发送。
            client.on_receipt = collect
            await coordinator.pump()
            async def pump():
                try:
                    while True:
                        await coordinator.pump()
                        await coordinator.handle({'type':'guidance.tick','timestamp_mono_ms':mono_ms()})
                        await asyncio.sleep(.02)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    pump_errors.append(repr(error))
            now=mono_ms()
            start={'schema_version':'interaction.v0.1','type':'control.intent','message_id':'fixture-start',
                   'request_id':'fixture-start','session_id':'private-session','timestamp_mono_ms':now,
                   'deadline_mono_ms':now+1000,'clock_id':fixture.CLOCK_ID,
                   'producer':{'role':'test_fixture','instance_id':'private-fixture-button'},'evidence_mode':'synthetic',
                   'data':{'action':'start_guidance','utterance_id':'fixture-button-start',
                           'final_transcript':'开始引导','asr_stage':'final','source_kind':'synthetic_fixture',
                           'user_confirmed':True,'target_ref':{'kind':'local','route_id':None,'name':None}}}
            started = await coordinator.handle(start)
            assert control.mode=='active_local', started
            pump_task=asyncio.create_task(pump())
        else:
            await client.connect()
        await fixture._wait_for(lambda:link.peer_clock_ok)
        task = asyncio.create_task(engine._speak('这是一段正在进行的普通回答。',kind='answer'))
        await fixture._wait_for(lambda:busy.is_set() if args.case=='tts_busy' else sink.is_playing)
        anchor = mono_ms() + 100
        original_start = rows[0]['observedNs'] // 1_000_000
        first = None
        cutoff = None
        for row in rows:
            observed = anchor + row['observedNs']//1_000_000 - original_start
            evaluated = anchor + row['emittedNs']//1_000_000 - original_start
            await asyncio.sleep(max(0,(evaluated-mono_ms())/1000))
            if row['nearGround'] != 'blocked':
                continue
            if args.case in ('gap','withdraw','disconnect') and row['seq'] >= 3199:
                cutoff = mono_ms()
                if args.case == 'withdraw':
                    if coordinator is not None:
                        source.cancel('保存片段的撤销注入')
                        await coordinator.pump()
                        break
                    cancel=client._envelope('output.cancel',dict(scope='guidance_event',
                        target_event_id='first-real-risk',target_request_id=None,
                        old_generation=None,new_generation=None,reason='risk_withdrawn'),request_id='withdraw-3199')
                    cancel['deadline_mono_ms']=mono_ms()+1000
                    await client.publish([cancel])
                elif args.case == 'disconnect':
                    await client.close()
                break
            if coordinator is not None:
                if source.active_key is None:
                    source.rearm('ground_blocked',1)
                source.request('ground_blocked',1,row['seq'],(observed+500)*1_000_000)
                sent.append({'originalSeq':row['seq'],'originalObservedNs':row['observedNs'],
                             'mappedObservedMs':observed,'evaluatedMs':evaluated})
                await coordinator.pump()
                continue
            if first is None:
                first={'event_id':'first-real-risk','sequence':row['seq'],'priority':'emergency',
                       'issued_mono_ms':mono_ms(),'valid_until_mono_ms':observed+500,
                       'state_id':'same-physical-risk','text':text,'interrupt_policy':'preempt_ordinary',
                       'supersedes_event_id':None}
                data=dict(first)
            else:
                if args.case=='legacy':
                    continue
                data=dict(first,sequence=row['seq'],valid_until_mono_ms=observed+500,refresh=True)
            message=client._envelope('guidance.event',data)
            sent.append({'originalSeq':row['seq'],'originalObservedNs':row['observedNs'],
                         'mappedObservedMs':observed,'sentAt':mono_ms(),'message':message})
            await client.publish([message])
        await asyncio.sleep(3)
        if task:
            await asyncio.gather(task,return_exceptions=True)
        states=[r['message']['data']['state'] for r in receipts if r['message']['type']=='playback.status']
        starts=[o for o in operations if o['op']=='start' and o['piece'].startswith('guidance')]
        result={'mode':'stored decisions, original intervals mapped to private replay clock, actual TCP engine, recorded PCM and silent timed output',
                'case':args.case,'session':saved['session'],'inputRange':[3187,3249],
                'inputSha256':hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                'wavSha256':hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                'engineSha256':hashlib.sha256((args.nuo/'src/aieyes/interaction/engine.py').read_bytes()).hexdigest(),
                'clientSha256':hashlib.sha256(Path(sys.modules['nuo_client'].__file__).read_bytes()).hexdigest(),
                'guidanceStarts':len(starts),'states':states,'cutoffMs':cutoff,'operations':operations,
                'receipts':receipts,'sourceMapping':sent,'deliveryLog':client.delivery_log}
        if coordinator is not None:
            assert not pump_errors, pump_errors
            result['pipeline']={'fixtureTaskStartAccepted':True,'mode':control.mode,
                'singleSegmentFromHandshake':control.single_segment_confirmed,
                'dangerDelivery':control.danger_delivery,'sourceClosed':source.closed,
                'outputs':list(coordinator.outputs),'deliveryErrors':list(coordinator.delivery_errors),
                'pumpErrors':pump_errors}
        (args.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print({'case':args.case,'guidanceStarts':len(starts),'states':states})
    finally:
        if pump_task is not None:
            pump_task.cancel()
            await asyncio.gather(pump_task,return_exceptions=True)
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('nuo','assets','trace','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--case',choices=('continuous','gap','withdraw','disconnect','legacy','tts_busy'),required=True)
    parser.add_argument('--pipeline',action='store_true',help='使用主控任务入口、风险生产队列、控制器和原回执')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    asyncio.run(replay(args))

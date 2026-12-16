"""验证正常网页协议：保存语音、真实 PipeWire 写入读回、固定音色与真实千问问景。"""
import argparse
import asyncio
from array import array
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen
import wave

import check_media

TEST = Path(__file__).resolve().parent
WORK = check_media.WORK
IMAGE = WORK.parent/'cloud_image_trial'/'数据'/'自制场景.png'
IMAGE_SHA = 'ed51d83bac0d4226325c8b0f1924f445ebec120d73f4a6bdb44f7e6fb9a06c1b'


async def verify(runtime, label, fixture_dir, hardware=False):
    sys.path.insert(0,str(runtime))
    import server
    from aiohttp import ClientSession, ClientTimeout, web
    from PIL import Image
    from config import MODEL, PORT
    from media import Media, command, legacy_available
    from volume import sink_id

    no_cloud = label == 'no_cloud'
    cloud_attempts = []
    if no_cloud:
        import cloud_voice
        from conversation import Conversation
        def unavailable():
            cloud_attempts.append('credential_request')
            raise FileNotFoundError('本进程模拟未配置千问')
        cloud_voice.credentials = unavailable
        server.configured = lambda: False
        server.Conversation = lambda media, notify: Conversation(media, notify, fixture=True)
    headset = None
    if hardware:
        legacy_available()
        with urlopen(f'http://127.0.0.1:{PORT}/api/status',timeout=2) as state:
            assert not json.load(state)['active']
        headset=Media()
        await headset.prepare_headset()
        serial=headset.routes['Audio/Sink']
        node=await sink_id(serial)
        assert node is not None
    else:
        graph=json.loads(await command('pw-dump','-N'))
        nodes=[]
        for row in graph:
            prop=(row.get('info') or {}).get('props') or {}
            if prop.get('media.class')=='Audio/Sink':
                nodes.append((prop.get('node.name'),str(row['id']),str(prop['object.serial'])))
        assert len(nodes)==1 and nodes[0][0]=='eyes-test-sink',nodes
        _,node,serial=nodes[0]
    async def get_volume():
        level=await command('wpctl','get-volume',node)
        return round(float(level.decode().strip().split()[1])*100)
    before=await get_volume()
    initial=before if hardware else 72
    if hardware:
        assert 10<=initial<=100,initial
    else:
        await command('wpctl','set-volume',node,'.72')
        assert await get_volume()==72

    fixtures=json.loads((fixture_dir/'manifest.json').read_text('utf-8'))
    original=IMAGE.read_bytes()
    assert hashlib.sha256(original).hexdigest()==IMAGE_SHA
    encoded=io.BytesIO()
    Image.open(io.BytesIO(original)).convert('RGB').save(encoded,format='JPEG',quality=82)

    class SampleMedia:
        last=None
        capture_mode='headset_sample' if hardware else 'pipewire_sample'
        def __init__(self):
            SampleMedia.last=self
            self.routes={'Audio/Sink':serial}
            self.transport=headset.transport if headset else {'simulated':True,'profile_reopened':False,'tx_packets':0}
            self.pending=b''
            self.vision_on=False
            self.closed=False
            self.sample_ends=0
            self.voiced_left=0
        async def start(self,enabled):
            self.vision_on=enabled
        async def vision(self,enabled):
            self.vision_on=enabled
        def frame(self):
            return (time.monotonic(), encoded.getvalue()) if self.vision_on else None
        async def guard(self):
            pass
        def close(self):
            self.closed=True
        def say(self,number):
            with wave.open(str(fixture_dir/f'{number}.wav'),'rb') as wav:
                assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(16000,1,2)
                self.pending=wav.readframes(wav.getnframes())
            assert hashlib.sha256(self.pending).hexdigest()==fixtures[number-1]['sha256']
            samples=array('h',self.pending)
            # 记录合成文件最后一段非静音，文件末尾可能自带长空白。
            voiced=[i+len(samples[i:i+320]) for i in range(0,len(samples),320)
                    if sum(s*s for s in samples[i:i+320])>320*180**2]
            self.voiced_left=(voiced[-1] if voiced else len(samples))*2
        async def chunks(self):
            deadline=time.monotonic()
            while True:
                await asyncio.sleep(max(0,deadline-time.monotonic()))
                head,self.pending=self.pending[:3200],self.pending[3200:]
                if self.voiced_left>0:
                    if len(head)>=self.voiced_left:
                        self.sample_ends=time.monotonic()+self.voiced_left/32000
                    self.voiced_left-=len(head)
                yield head.ljust(3200,b'\0')
                deadline+=.10

    server.Media=SampleMedia
    runner=web.AppRunner(server.app,access_log=None)
    await runner.setup()
    site=web.TCPSite(runner,'127.0.0.1',0)
    await site.start()
    addr=f'http://127.0.0.1:{runner.addresses[0][1]}'
    headers={'Host':f'127.0.0.1:{PORT}','Origin':f'http://127.0.0.1:{PORT}'}
    summary=dict(mode='saved synthetic speech and image; real PipeWire volume and Qwen',
                 target='physical Bluetooth headset' if hardware else 'private PipeWire sink',
                 model=MODEL, label=label,initial=initial,turns=[],pass_all=False)
    if no_cloud:
        summary.update(mode='synthetic speech; isolated PipeWire volume; no Qwen credentials', cloud_attempts=cloud_attempts)
    events=[]
    try:
        async with ClientSession(timeout=ClientTimeout(total=100)) as http:
            async with http.ws_connect(addr+'/control',headers=headers) as ws:
                async def until(name,limit=18):
                    async with asyncio.timeout(limit):
                        while True:
                            event=await ws.receive_json()
                            event['local_seen']=time.monotonic()
                            events.append(event)
                            if event['type']=='error':raise RuntimeError(event['text'])
                            if event['type']==name:return event

                panel = await until('panel')
                if no_cloud:
                    assert not panel['configured']
                await ws.send_json(dict(type='start',vision=True))
                start=await until('starting')
                summary['run_id']=start['run_id']
                await until('ready')
                expected=['volume_down','volume_up','volume_down','volume_up','cloud_vision','clarify_action']
                indices = (1,2,3,4) if no_cloud else ((1,2,3,4,5) if hardware else (1,2,3,4,5,2))
                for step,index in enumerate(indices):
                    begin=len(events)
                    SampleMedia.last.say(index)
                    await until('playback_drained', 35)
                    seen=events[begin:]
                    routed=next(r for r in seen if r['type']=='intent_selected')
                    spoken=next(r for r in seen if r['type']=='user_text')
                    sent=[r for r in seen if r['type']=='cloud_routed']
                    tool=[r for r in seen if r['type']=='tool_result']
                    first=next(r for r in seen if r['type']=='first_audio')
                    answer=next(r for r in seen if r['type']=='answer')
                    now=await get_volume()
                    row=dict(asr=spoken['text'],route=routed['route'],tool=tool,
                             answer=answer['text'],source=answer.get('source'),system_volume=now,
                             from_sample_voiced_end_to_pcm_ms=round((first['local_seen']-SampleMedia.last.sample_ends)*1000),
                             from_final_asr_to_pcm_ms=first.get('after_vad_ms'),actual_cloud_routes=len(sent))
                    summary['turns'].append(row)
                    print(step+1,row,flush=True)
                    assert routed['route']==expected[step], (expected[step],row)
                    if step<4:
                        assert not sent and len(tool)==1 and tool[0]['status']=='completed'
                        expected_previous=initial if step%2==0 else initial-8
                        expected_now=initial-8 if step%2==0 else initial
                        assert (tool[0]['before'],tool[0]['after'],now)==(expected_previous,expected_now,expected_now)
                        assert answer['source']=='local'
                    elif step==4:
                        done=next(r for r in seen if r['type']=='response_done')
                        usage=done.get('usage') or {}
                        image_tokens=(usage.get('input_tokens_details') or {}).get('video_tokens',0)
                        row['image_tokens']=image_tokens
                        assert not tool and len(sent)==1 and sent[0]['route']=='cloud_vision'
                        assert answer['source']=='cloud' and image_tokens>0 and now==initial
                    else:
                        assert not tool and not sent and answer['source']=='local' and now==initial
                await ws.send_json(dict(type='end'))
                await until('ended')
                await until('stopped')
                assert SampleMedia.last.closed
                assert not cloud_attempts
                summary['pass_all']=True
    finally:
        await runner.cleanup()
        if await sink_id(serial)==node and await get_volume()!=before:
            await command('wpctl','set-volume',node,f'{before/100:.2f}')
        if headset:
            headset.close()
        output=WORK/'results'/'intent_selection_20261119'
        report = TEST/'volume_no_cloud.json' if no_cloud else output/f'flow_{label}.json'
        report.write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--fixtures',type=Path,default=TEST/'intent_round/samples/acceptance')
    parser.add_argument('--label',choices=('candidate','deployed','headset','no_cloud'),required=True)
    args=parser.parse_args()
    if args.label=='headset':
        asyncio.run(verify(args.runtime,args.label,args.fixtures,hardware=True))
    else:
        check_media.main(lambda _:verify(args.runtime,args.label,args.fixtures),log_name='intent_'+args.label+'_driver.log')

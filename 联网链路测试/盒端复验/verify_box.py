"""只在NX上运行：测试替换物理媒体，仍走已安装的入口、真实千问和同一PCM播放器。"""
import asyncio
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time
import wave

RUN = Path('/home/mylin/Desktop/A_Eyes_Online')
sys.path.insert(0, str(RUN))
import server
from aiohttp import ClientSession, ClientTimeout, web
from PIL import Image
from config import PORT, MODEL, WORK
from conversation import Conversation
from media import Player

FIXTURES = Path('/home/mylin/Desktop/Eyes/cloud_image_trial/数据')
AUDIO_SHA = (
    '56d0d2b9e0ea1ed80fa91e55ce9371a173745cf2b46c5e14e9c050ac1b770f8b',
    '2cf9db15858ac7a2730f7d119cc649eeeb52a4b3e16601c1d1ec7aab9e1de2e1',
    '6725379ddca8159e511effe2355fe1eff6e5d845f440771001669ae5a5f80e46',
)
PIC_SHA = 'ed51d83bac0d4226325c8b0f1924f445ebec120d73f4a6bdb44f7e6fb9a06c1b'
seen = []
instance = None


class SavedMedia:
    def __init__(self):
        global instance
        instance = self
        self.routes = {}
        self.input, self.offset = b'', 0
        self.with_picture = False
        self.end_input = None
        self.closed = False
        original = (FIXTURES/'自制场景.png').read_bytes()
        assert hashlib.sha256(original).hexdigest()==PIC_SHA
        image = io.BytesIO()
        Image.open(io.BytesIO(original)).convert('RGB').save(image, format='JPEG', quality=80)
        self.jpeg = image.getvalue()

    def say(self, n):
        wav = (FIXTURES/'realtime_inputs'/f'{n}.wav').read_bytes()
        assert hashlib.sha256(wav).hexdigest()==AUDIO_SHA[n-1]
        with wave.open(io.BytesIO(wav)) as f:
            assert f.getframerate()==16000 and f.getnchannels()==1 and f.getsampwidth()==2
            self.input = f.readframes(f.getnframes())
        self.offset = 0
        self.end_input = None

    async def vision(self,on):
        self.with_picture = on

    async def start(self,on):
        self.closed = False
        await self.vision(on)

    def frame(self):
        return (time.monotonic(), self.jpeg) if self.with_picture else None

    async def guard(self):
        return

    async def chunks(self):
        deadline = time.monotonic()
        while True:
            await asyncio.sleep(max(0,deadline-time.monotonic()))
            raw = self.input[self.offset:self.offset+3200]
            if raw:
                self.offset += len(raw)
                if self.offset==len(self.input):
                    self.end_input = time.monotonic()+len(raw)/32000
            yield raw.ljust(3200,b'\0')
            deadline += .1

    def close(self):
        self.closed = True
        self.with_picture = False


class SampleConversation(Conversation):
    def __init__(self, media, notify):
        super().__init__(media, notify, fixture=True)


async def main():
    assert platform.machine()=='aarch64' and platform.node()=='ai-eyes'
    # 仅本次验证进程替换，没有可远程触发样例/静音模式的产品入口。
    server.Media, server.Conversation = SavedMedia, SampleConversation
    runner = web.AppRunner(server.app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    port = runner.addresses[0][1]
    base=f'http://127.0.0.1:{port}'
    headers={'Host':f'127.0.0.1:{PORT}','Origin':f'http://127.0.0.1:{PORT}'}
    summary={'model':MODEL,'host':platform.node(),'arch':platform.machine(),'actual_cloud':True,
             'inputs':'approved synthetic Piper speech and self-drawn scene',
             'output':'box GStreamer native-PCM player, clocked fakesink, no physical device',
             'turns':[]}
    run_id = None
    try:
        async with ClientSession(timeout=ClientTimeout(total=90)) as http:
            async with http.ws_connect(base+'/control', headers=headers) as ws:
                async def until(kind, seconds=18):
                    async with asyncio.timeout(seconds):
                        while True:
                            e = await ws.receive_json()
                            e['observed_mono'] = time.monotonic()
                            seen.append(e)
                            if e['type']=='error':
                                raise RuntimeError(e['text'])
                            if e['type']==kind:
                                return e
                await until('panel')
                await ws.send_json(dict(type='start',vision=False))
                run_id = (await until('starting'))['run_id']
                summary['run_id'] = run_id
                await until('ready')
                for i,on in ((1,False),(2,True),(3,False)):
                    await ws.send_json(dict(type='settings',vision=on))
                    await until('settings_applied')
                    begin=len(seen)
                    instance.say(i)
                    receipt=await until('playback_drained',30)
                    turns=seen[begin:]
                    first=next(x for x in turns if x['type']=='first_audio')
                    reply=next(x for x in turns if x['type']=='response_done')
                    text=next(x['text'] for x in turns if x['type']=='answer')
                    assert reply['status']=='completed' and receipt['rendered_bytes']==receipt['bytes']>0
                    frames=[x for x in turns if x['type']=='frame_sent']
                    assert len(frames)==int(on)
                    if on:
                        assert reply['usage'].get('input_tokens_details',{}).get('video_tokens',0)>0
                    summary['turns'].append(dict(turn=i, answer=text,
                        request_text=next((x['text'] for x in turns if x['type']=='user_text'),None),
                        frames_sent=len(frames), first_pcm_after_file_end_ms=round(1000*(first['observed_mono']-instance.end_input)),
                        first_pcm_after_vad_ms=first['after_vad_ms'], pcm_bytes=receipt['bytes'],
                        rendered_pcm_bytes=receipt['rendered_bytes'], pcm_sha256=receipt['sha256'],usage=reply['usage']))
                # 第四轮检测按钮取消与残留音频隔离；真人插话和实耳停声需另测。
                begin=len(seen)
                instance.say(1)
                first=await until('first_audio')
                old_id=first['id']
                cancel_at=time.monotonic()
                await ws.send_json(dict(type='cancel'))
                cut=await until('interrupt')
                assert cut['id']==old_id and cut['manual'] and server.owner.turn.player.rid is None
                ack=await until('response_done')
                assert ack['status']=='cancelled' and ack['id']==old_id
                summary['cancel']={'button_to_cloud_ack_ms':round((ack['observed_mono']-cancel_at)*1000),
                   'button_to_local_queue_cleared_ms':round((cut['observed_mono']-cancel_at)*1000),
                   'old_response_ignored':old_id in server.owner.turn.discard}
                await ws.send_json(dict(type='end'))
                end=await until('ended')
                await until('stopped')
                summary['cancel']['discarded_late_pcm_bytes']=end['discarded_bytes']
                assert instance.closed and not server.owner.active
            async with http.get(base+'/api/status',headers=headers) as response:
                assert not (await response.json())['active']
            assert not any(x['type']=='playback_drained' and x.get('id')==old_id for x in seen[begin:])
            summary['released']=True
            summary['source_sha256']={str(k):v for k,v in enumerate(AUDIO_SHA,1)}
            summary['source_sha256']['scene']=PIC_SHA
            summary['finished']=True
    finally:
        await runner.cleanup()
        if run_id:
            folder=WORK/'results'/run_id
            (folder/'check.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
            (folder/'control_events.json').write_text(json.dumps(seen,ensure_ascii=False,indent=2),encoding='utf-8')
            print('Evidence:',folder)
    for row in summary['turns']:
        print(row['turn'],row['answer'],row['first_pcm_after_file_end_ms'],row['pcm_bytes'])
    print('cancel',summary['cancel'])


if __name__=='__main__':
    asyncio.run(main())

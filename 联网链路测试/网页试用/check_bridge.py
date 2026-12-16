"""保存合成话音穿过网页本机转发服务；不用摄像头、麦克风或声卡。"""
import asyncio
import base64
import io
import json
from pathlib import Path
import time
import wave

from aiohttp import ClientSession,ClientTimeout
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent

async def main():
    image=io.BytesIO();Image.open(ROOT/'数据/自制场景.png').convert('RGB').save(image,format='JPEG',quality=80)
    with wave.open(str(ROOT/'数据/realtime_inputs/2.wav')) as w:raw=w.readframes(w.getnframes())
    events=[];audio=bytearray();response_id=None
    async with ClientSession(timeout=ClientTimeout(total=40)) as session:
        async with session.ws_connect('http://127.0.0.1:18777/ws',headers={'Origin':'http://127.0.0.1:18777'}) as ws:
            await ws.send_json(dict(type='settings',vision=True))
            while True:
                event=await ws.receive_json()
                if event['type']=='ready':run_id=event['run_id'];break
                if event['type']=='error':raise RuntimeError(event)
            async def feed():
                start=time.perf_counter()
                for i in range(0,len(raw),3200):
                    await ws.send_json(dict(type='audio',data=base64.b64encode(raw[i:i+3200]).decode()))
                    await asyncio.sleep(max(0,start+(i+3200)/32000-time.perf_counter()))
                for _ in range(12):
                    await ws.send_json(dict(type='audio',data=base64.b64encode(bytes(3200)).decode()));await asyncio.sleep(.1)
            task=asyncio.create_task(feed())
            try:
                while True:
                    event=await ws.receive_json();events.append({k:v for k,v in event.items() if k!='data'})
                    if event['type']=='speech_started' and event['need_frame']:
                        await ws.send_json(dict(type='frame',turn=event['turn'],data=base64.b64encode(image.getvalue()).decode()))
                    if event['type']=='response':response_id=event['id']
                    if event['type']=='audio':audio.extend(base64.b64decode(event['data']))
                    if event['type']=='error':raise RuntimeError(event)
                    if event['type']=='response_done':
                        assert event['status']=='completed'
                        break
                await task
                await ws.send_json(dict(type='end'))
            finally:
                task.cancel();await asyncio.gather(task,return_exceptions=True)
    out=ROOT/'数据'/run_id
    assert len(audio)>0 and any(e['type']=='frame_sent' for e in events)
    result=dict(evidence='synthetic_audio_and_self_drawn_image_real_web_relay',physical_media=False,
        run_id=run_id,events=events,pcm_bytes=len(audio),pcm_seconds=len(audio)/48000)
    (out/'bridge_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with wave.open(str(out/'synthetic_reply.wav'),'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(audio)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':asyncio.run(main())

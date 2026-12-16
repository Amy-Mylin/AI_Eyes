"""仅监听本机的网页试用服务。密钥留在服务端，媒体不落盘。"""
import asyncio
import base64
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import uuid

from aiohttp import web,ClientSession,ClientTimeout,WSMsgType

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from qwen_realtime import config,session_config,MODEL
PORT=18777
ACTIVE=set()

@web.middleware
async def local_only(request,handler):
    if request.host not in (f'127.0.0.1:{PORT}',f'localhost:{PORT}'):
        raise web.HTTPForbidden(text='仅限本机访问')
    origin=request.headers.get('Origin')
    if origin and origin not in (f'http://127.0.0.1:{PORT}',f'http://localhost:{PORT}'):
        raise web.HTTPForbidden(text='来源不匹配')
    response=await handler(request)
    if not isinstance(response,web.WebSocketResponse):
        response.headers.update({'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',
            'Content-Security-Policy':"default-src 'self'; connect-src 'self' ws://127.0.0.1:18777 ws://localhost:18777; img-src 'self' data: blob:; media-src 'self' blob:; worker-src 'self'; style-src 'self'; script-src 'self'"})
    return response

async def status(request):
    cfg=config()
    return web.json_response(dict(configured=all(cfg.values()),model=MODEL,active=bool(ACTIVE)))

async def socket(request):
    if ACTIVE:raise web.HTTPConflict(text='已有一个试用会话，请先结束它')
    cfg=config()
    if not all(cfg.values()):raise web.HTTPServiceUnavailable(text='缺少百炼配置')
    space=cfg['DASHSCOPE_WORKSPACE_ID']
    if not re.fullmatch('[A-Za-z0-9-]{1,100}',space):raise web.HTTPServiceUnavailable(text='业务空间ID格式有误')
    browser=web.WebSocketResponse(max_msg_size=400_000,heartbeat=15)
    await browser.prepare(request)
    run_id='web_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5]
    ACTIVE.add(run_id)
    folder=ROOT/'数据'/run_id;folder.mkdir(parents=True)
    log=(folder/'events.jsonl').open('w',encoding='utf-8')
    state=dict(vision=True,speech=False,turn=0,frame_sent=False,response=None,cancelled=set(),
               speech_end=None,first_audio=False,frames=0,audio_bytes=0,response_active=False)
    def record(kind,**data):
        log.write(json.dumps(dict(time=time.time(),kind=kind,**data),ensure_ascii=False).replace(cfg['DASHSCOPE_API_KEY'],'[REDACTED]')+'\n');log.flush()
    async def send(kind,**data):
        if not browser.closed:await browser.send_json(dict(type=kind,**data))
    async def cancel(cloud):
        if state['response']:
            state['cancelled'].add(state['response'])
        if state['response_active']:
            await cloud.send_json(dict(type='response.cancel'))
            state['response_active']=False
        await send('interrupt')
    try:
        async with ClientSession(timeout=ClientTimeout(total=None,sock_connect=10)) as http:
            async with http.ws_connect(f'wss://{space}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model={MODEL}',
                headers={'Authorization':'Bearer '+cfg['DASHSCOPE_API_KEY']},heartbeat=20,max_msg_size=4*1024*1024) as cloud:
                async def from_browser():
                    async for msg in browser:
                        if msg.type!=WSMsgType.TEXT:continue
                        data=json.loads(msg.data);kind=data.get('type')
                        if kind=='audio':
                            raw=base64.b64decode(data['data'],validate=True)
                            if not 0<len(raw)<=16000 or len(raw)%2:raise ValueError('invalid_audio')
                            state['audio_bytes']+=len(raw)
                            await cloud.send_json(dict(type='input_audio_buffer.append',audio=data['data']))
                        elif kind=='frame':
                            if not state['vision'] or not state['speech'] or data.get('turn')!=state['turn']:
                                record('frame_rejected',reason='inactive_or_old_turn');continue
                            raw=base64.b64decode(data['data'],validate=True)
                            if len(data['data'])>256*1024 or not raw.startswith(b'\xff\xd8'):raise ValueError('invalid_jpeg')
                            if state['frame_sent']:continue
                            await cloud.send_json(dict(type='input_image_buffer.append',image=data['data']))
                            state['frame_sent']=True;state['frames']+=1
                            record('frame_sent',turn=state['turn'],bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
                            await send('frame_sent')
                        elif kind=='settings':state['vision']=data.get('vision') is True
                        elif kind=='cancel':await cancel(cloud);record('client_cancel')
                        elif kind=='end':break
                    await cloud.close()
                async def from_cloud():
                    async for msg in cloud:
                        if msg.type!=WSMsgType.TEXT:continue
                        event=json.loads(msg.data);kind=event.get('type')
                        if kind=='session.created':
                            settings=session_config(True)
                            settings['input_audio_transcription']={'model':'qwen3-asr-flash-realtime'}
                            settings['instructions']='你是小鹿，一位自然、友善的中文语音伙伴。通常简短回答，用户想深入时再详细说。可以日常交流、看图和连续追问。图像是本轮保存的画面，只描述清楚可见的内容，不猜距离、通行安全或行动指令。指代不清时问清楚。不要主动说无关的客套话。'
                            await cloud.send_json(dict(type='session.update',session=settings))
                        elif kind=='session.updated':await send('ready',run_id=run_id,model=MODEL)
                        elif kind=='input_audio_buffer.speech_started':
                            state.update(speech=True,turn=state['turn']+1,frame_sent=False,first_audio=False,speech_end=None)
                            if state['response']:state['cancelled'].add(state['response'])
                            await send('speech_started',turn=state['turn'],need_frame=state['vision'])
                            record('speech_started',turn=state['turn'])
                        elif kind=='input_audio_buffer.speech_stopped':
                            state['speech']=False;state['speech_end']=time.perf_counter()
                            await send('speech_stopped');record('speech_stopped',turn=state['turn'],frame_sent=state['frame_sent'])
                        elif kind=='conversation.item.input_audio_transcription.completed':
                            await send('user_text',text=event.get('transcript',''));record('user_text',text=event.get('transcript',''))
                        elif kind=='response.created':
                            rid=event['response']['id'];state.update(response=rid,response_active=True,first_audio=False)
                            await send('response',id=rid)
                            if state['vision'] and not state['frame_sent']:
                                await cancel(cloud)
                                await send('notice',text='本轮没有及时取得画面，请稍微说长一点，或切到纯语音聊天。')
                        elif kind=='response.audio.delta':
                            rid=event.get('response_id')
                            if rid in state['cancelled']:continue
                            if not state['first_audio']:
                                state['first_audio']=True
                                latency=round((time.perf_counter()-state['speech_end'])*1000) if state['speech_end'] else None
                                await send('latency',ms=latency);record('first_audio',response=rid,ms=latency)
                            await send('audio',id=rid,data=event['delta'])
                        elif kind=='response.audio_transcript.delta':
                            if event.get('response_id') not in state['cancelled']:
                                await send('text_delta',id=event.get('response_id'),text=event.get('delta',''))
                        elif kind=='response.audio_transcript.done':
                            if event.get('response_id') not in state['cancelled']:
                                await send('text_done',id=event.get('response_id'),text=event.get('transcript',''))
                                record('answer',text=event.get('transcript',''))
                        elif kind=='response.done':
                            response=event['response'];state['response_active']=False
                            record('response_done',id=response.get('id'),status=response.get('status'),usage=response.get('usage'))
                            await send('response_done',id=response.get('id'),status=response.get('status'))
                        elif kind=='error':
                            error=event.get('error',{});record('cloud_error',code=error.get('code'),param=error.get('param'))
                            await send('error',text='云端返回错误：'+str(error.get('code') or error.get('type')))
                            break
                    await browser.close()
                jobs=[asyncio.create_task(from_browser()),asyncio.create_task(from_cloud())]
                try:
                    done,pending=await asyncio.wait(jobs,timeout=600,return_when=asyncio.FIRST_COMPLETED)
                    for job in done:job.result()
                    if not done:await send('notice',text='本轮已到10分钟，已结束；需要时可重新开始。')
                finally:
                    for job in jobs:job.cancel()
                    await asyncio.gather(*jobs,return_exceptions=True)
    except Exception as error:
        record('failure',error_type=type(error).__name__)
        await send('error',text='连接中断，请结束后重新开始。错误类型：'+type(error).__name__)
    finally:
        record('ended',frames_sent=state['frames'],audio_bytes_sent=state['audio_bytes'],raw_media_saved=False)
        log.close();ACTIVE.discard(run_id)
        await browser.close()
    return browser

async def asset(request):
    name=request.match_info.get('name') or 'index.html'
    if name not in ('index.html','app.js','style.css','audio-worklet.js'):raise web.HTTPNotFound()
    return web.FileResponse(HERE/name)

app=web.Application(middlewares=[local_only],client_max_size=400_000)
app.router.add_get('/api/status',status);app.router.add_get('/ws',socket)
app.router.add_get('/',asset);app.router.add_get('/{name}',asset)
if __name__=='__main__':
    web.run_app(app,host='127.0.0.1',port=PORT,access_log=None,print=lambda *_:print(f'本地试用：http://127.0.0.1:{PORT}',flush=True))

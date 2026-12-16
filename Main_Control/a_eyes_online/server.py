"""只监听盒端本机。电脑音频经同一个会话传送，画面来自盒端。"""
import asyncio
from pathlib import Path
import sys

from config import MODEL, PORT, WORK, credentials
sys.path.insert(0, str(WORK/'deps'))
from aiohttp import web, WSMsgType

from conversation import Conversation
from media import BrowserAudioMedia, Media, MediaError, legacy_available
from mic_check import check_microphone

HERE = Path(__file__).resolve().parent
HOSTS = {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}
owner = None


@web.middleware
async def local(request, handler):
    if request.host not in HOSTS or (request.headers.get('Origin') and request.headers['Origin'] != 'http://'+request.host):
        raise web.HTTPForbidden()
    if request.path == '/control' and request.headers.get('Origin') != 'http://'+request.host:
        raise web.HTTPForbidden()
    resp = await handler(request)
    resp.headers.update({'Cache-Control':'no-store', 'X-Content-Type-Options':'nosniff',
        'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self' ws://127.0.0.1:18779 ws://localhost:18779; frame-ancestors 'none'",
        'Permissions-Policy':'camera=(), microphone=(self)'})
    return resp


def configured():
    try:
        credentials()
        return True
    except (ValueError, TypeError, KeyError, OSError):
        return False


async def status(request):
    return web.json_response(dict(app='ai-eyes-box-online', model=MODEL, configured=configured(),
                                  active=owner is not None and owner.active, media='box',computer_audio=True))


class Controller:
    def __init__(self, ws):
        self.ws = ws
        self.media = Media()
        self.turn = self.task = self.preview_guard = None
        self.active = False

    async def notify(self, event):
        if not self.ws.closed:
            try:
                await self.ws.send_json(event)
            except ConnectionResetError:
                pass

    async def run(self, vision, device_check=False):
        try:
            self.turn = Conversation(self.media, self.notify)
            self.turn.device_check = device_check
            await self.turn.run(vision)
            await self.notify(dict(type='stopped'))
        except (MediaError, asyncio.TimeoutError, OSError, ValueError, KeyError) as exc:
            await self.notify(dict(type='error', text=str(exc) if isinstance(exc, MediaError)
                                   else '盒端语音资源或设备未就绪，请检查后重试。'))
        except Exception:
            await self.notify(dict(type='error', text='盒端会话未完成，请重新开始。'))
        finally:
            self.media.close()
            self.turn = None
            self.active = False

    async def stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        await self.stop_preview_guard()
        self.media.close()
        self.active = False

    async def mic_check(self, playback=False, compare_input=False):
        try:
            await check_microphone(self.media,self.notify,playback=playback,compare_input=compare_input)
            await self.notify(dict(type='stopped'))
        except Exception as exc:
            await self.notify(dict(type='error',text=str(exc) if isinstance(exc, MediaError)
                                   else f'本地试麦未完成（{type(exc).__name__}）。'))
        finally:
            self.media.close()
            self.active = False

    async def stop_preview_guard(self):
        if self.preview_guard:
            self.preview_guard.cancel()
            await asyncio.gather(self.preview_guard, return_exceptions=True)
            self.preview_guard = None

    async def watch_preview(self):
        # 预览也有上限；离开页面或原盒端入口接管设备就立即释放。
        try:
            for _ in range(120):
                await asyncio.sleep(1)
                await asyncio.to_thread(legacy_available)
                self.media.frame()
            await self.notify(dict(type='notice', text='预览已结束。'))
        except MediaError as e:
            await self.notify(dict(type='error', text=str(e)))
        finally:
            if not self.active:
                self.media.close()

    async def action(self, obj):
        action = obj.get('type')
        vision = obj.get('vision') is True
        if action == 'start' and not self.active:
            await self.stop_preview_guard()
            pc_audio = obj.get('audio_source') == 'computer'
            if pc_audio or isinstance(self.media,BrowserAudioMedia):
                self.media.close()
                self.media = BrowserAudioMedia(self.ws) if pc_audio else Media()
            self.active = True
            self.task = asyncio.create_task(self.run(vision, device_check=obj.get('device_check') is True))
        elif action == 'mic_check' and not self.active:
            await self.stop_preview_guard()
            if isinstance(self.media,BrowserAudioMedia):
                self.media.close()
                self.media = Media()
            self.active = True
            self.task = asyncio.create_task(self.mic_check(playback=obj.get('playback') is True,
                                                        compare_input=obj.get('compare_input') is True))
        elif action == 'preview' and not self.active:
            await self.stop_preview_guard()
            if await self.media.vision(True) is False:
                raise MediaError('盒端相机暂不可用，请检查 D435i 连接。')
            self.preview_guard = asyncio.create_task(self.watch_preview())
            await self.notify(dict(type='preview'))
        elif action == 'settings':
            if self.active and self.turn:
                turn = self.turn
                if vision:
                    await turn.set_vision(bool(await self.media.vision(True)))
                else:
                    await turn.set_vision(False)
                    await self.media.vision(False)
            elif not vision:
                await self.stop_preview_guard()
                self.media.close()
            await self.notify(dict(type='settings_applied', vision=vision))
        elif action == 'cancel' and self.turn:
            await self.turn.interrupt()
        elif action == 'pc_played' and self.active and isinstance(self.media,BrowserAudioMedia):
            self.media.player.acknowledge(obj.get('serial'),obj.get('bytes'))
        elif action == 'end':
            await self.stop()
            await self.notify(dict(type='stopped'))


async def control(request):
    global owner
    # 在第一次 await 前占位，避免同时开两个标签页抢设备。
    if owner is not None:
        raise web.HTTPConflict(text='已有试用页面在控制盒子。')
    ws = web.WebSocketResponse(heartbeat=8, max_msg_size=4096)
    ctl = Controller(ws)
    owner = ctl
    try:
        await ws.prepare(request)
        await ws.send_json(dict(type='panel', configured=configured()))
        async for msg in ws:
            try:
                if msg.type == WSMsgType.BINARY and ctl.active and isinstance(ctl.media,BrowserAudioMedia):
                    ctl.media.feed_audio(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    data = msg.json()
                    if isinstance(data, dict):
                        await ctl.action(data)
            except (ValueError, MediaError, OSError) as e:
                await ctl.stop()
                await ctl.notify(dict(type='error', text=str(e) if isinstance(e, MediaError) else '设备未准备好。'))
    finally:
        await ctl.stop()
        owner = None
    return ws


async def frame(request):
    if owner is not None:
        pic = owner.media.frame()
        if pic:
            return web.Response(body=pic[1], content_type='image/jpeg')
    return web.Response(status=204)


async def asset(request):
    name = request.match_info.get('name') or 'index.html'
    if name not in ('index.html', 'app.js', 'style.css','pc-audio.js','audio-worklet.js'):
        raise web.HTTPNotFound()
    return web.FileResponse(HERE/name)


app = web.Application(middlewares=[local], client_max_size=2048)
app.router.add_get('/api/status', status)
app.router.add_get('/control', control)
app.router.add_get('/frame', frame)
app.router.add_get('/', asset)
app.router.add_get('/{name}', asset)

if __name__ == '__main__':
    web.run_app(app, host='127.0.0.1', port=PORT, access_log=None, print=None)

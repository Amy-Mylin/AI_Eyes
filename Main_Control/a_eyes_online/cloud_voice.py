"""仅接收总控已分流的一句语音和所需图像。各轮共用千问会话。"""
import asyncio
import base64
import hashlib
import json
import time

from aiohttp import ClientError, WSMsgType

from config import credentials, session_config


class CloudError(RuntimeError):
    pass


class CloudVoice:
    def __init__(self, http, *, settings=None):
        self.http = http
        self.settings = settings
        self.ws = None
        self.reader = None
        self.incoming = None
        self.lock = asyncio.Lock()
        self.picture = None

    async def close(self):
        ws, self.ws = self.ws, None
        reader, self.reader = self.reader, None
        self.picture = None
        if reader:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if ws and not ws.closed:
            try:
                async with asyncio.timeout(.8):
                    await ws.close()
            except (OSError, ClientError, TimeoutError):
                pass

    async def _receive(self, ws, incoming):
        # 空闲时仍读取心跳，让连续的本地命令之后可以立即复用云端连接。
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    break
                incoming.put_nowait(json.loads(msg.data))
        except (ClientError, OSError, ValueError, asyncio.QueueFull):
            if incoming.full():
                incoming.get_nowait()
        finally:
            if incoming.full():
                incoming.get_nowait()
            incoming.put_nowait(None)

    async def _read(self, ws):
        if ws is not self.ws:
            raise CloudError('千问已断开连接')
        reply = await self.incoming.get()
        if reply is None:
            raise CloudError('千问已断开连接')
        if reply.get('type') == 'error':
            raise CloudError(str((reply.get('error') or {}).get('code') or 'api_error'))
        return reply

    async def _wait(self, ws, kind):
        while True:
            reply = await self._read(ws)
            if reply.get('type') == kind:
                return reply

    async def _connect(self):
        if self.ws and not self.ws.closed and self.reader and not self.reader.done():
            return self.ws
        await self.close()
        url, key = credentials()
        ws = await self.http.ws_connect(url, headers={'Authorization':'Bearer '+key},
                                        heartbeat=10, max_msg_size=4*1024*1024)
        self.ws = ws
        self.incoming = asyncio.Queue(maxsize=192)
        self.reader = asyncio.create_task(self._receive(ws, self.incoming))
        await self._wait(ws, 'session.created')
        await ws.send_json({'type':'session.update','session':self.settings if self.settings is not None else session_config()})
        await self._wait(ws, 'session.updated')
        return ws

    async def ask(self, pcm, take_picture, require_context, handle):
        async with self.lock:
            ws = None
            requested = False
            try:
                async with asyncio.timeout(22):
                    ws = await self._connect()
                    if require_context and self.picture is None:
                        return False
                    picture = None
                    for offset in range(0, len(pcm), 16000):
                        encoded = base64.b64encode(pcm[offset:offset+16000]).decode()
                        await ws.send_json({'type':'input_audio_buffer.append','audio':encoded})
                    if take_picture is not None:
                        # 握手或语音上传可能延迟，发送图片前才取这一轮的新帧。
                        frame = await take_picture()
                        if frame is None:
                            await self.close()  # 丢弃这轮尚未提交的音频。
                            return False
                        stamp, jpeg = frame
                        sent_at = time.monotonic()
                        if not 0 <= sent_at - stamp < .8 or not 0 < len(jpeg) <= 192 * 1024:
                            await self.close()
                            return False
                        self.picture = None
                        picture = dict(observed_mono=stamp, age_ms=round((sent_at-stamp)*1000),
                                       bytes=len(jpeg), sha256=hashlib.sha256(jpeg).hexdigest())
                        await ws.send_json({'type':'input_image_buffer.append',
                                            'image':base64.b64encode(jpeg).decode()})
                    await ws.send_json({'type':'input_audio_buffer.commit'})
                    await self._wait(ws, 'input_audio_buffer.committed')
                    await handle(dict(type='routed_to_cloud', picture=picture,
                                      previous=self.picture if require_context else None))
                    requested = True
                    await ws.send_json({'type':'response.create'})
                    while True:
                        reply = await self._read(ws)
                        if reply['type'] == 'response.done':
                            result = reply['response']
                            usage = (result.get('usage') or {}).get('input_tokens_details') or {}
                            if picture and result.get('status') == 'completed':
                                if usage.get('video_tokens', 0) > 0:
                                    self.picture = picture
                            await handle(reply)
                            return True
                        await handle(reply)
            except asyncio.CancelledError:
                if requested and ws and not ws.closed:
                    try:
                        async with asyncio.timeout(.8):
                            await ws.send_json({'type':'response.cancel'})
                            reply = await self._wait(ws, 'response.done')
                        await handle(reply, cancelled=True)
                    except (CloudError, ClientError, ValueError, OSError, TimeoutError):
                        await self.close()
                else:
                    await self.close()
                raise
            except (CloudError, ClientError, ValueError, KeyError, TypeError, OSError, TimeoutError) as exc:
                await self.close()
                raise CloudError(str(exc) if isinstance(exc, CloudError) else type(exc).__name__) from None

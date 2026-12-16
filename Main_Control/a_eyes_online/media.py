"""盒端媒体。枚举设备不采集；只有显式预览或开始才打开设备。"""
import asyncio
import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import GLib, Gst, GstApp  # 导入 GstApp，注册 appsrc/appsink 方法。

from config import HEADSET
from rgbd import RgbdCamera

Gst.init(None)


class MediaError(RuntimeError):
    """可向操作者展示的设备状态。"""


def legacy_available():
    try:
        with urllib.request.urlopen('http://127.0.0.1:18861/state', timeout=.65) as reply:
            state = json.load(reply)
    except urllib.error.URLError as exc:
        # 旧入口未启动时，联网版仍须能独立运行。
        if isinstance(exc.reason, ConnectionRefusedError):
            return
        raise MediaError('暂时无法确认原入口是否正在使用设备。') from None
    if state.get('phase') not in ('standby', 'ended', 'error', 'idle') or state.get('camera') or state.get('microphone'):
        raise MediaError('原来的小鹿入口正在使用设备，请先在原入口点结束。')


async def command(*args, timeout=4):
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.DEVNULL)
    try:
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout)
        return raw if proc.returncode == 0 else b''
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


def headset_nodes(items):
    pair = {}
    for item in items:
        if not item.get('type', '').endswith(':Node'):
            continue
        props = (item.get('info') or {}).get('props') or {}
        cls = props.get('media.class')
        name = props.get('node.name', '')
        mac = str(props.get('api.bluez5.address', '')).upper()
        if mac != HEADSET and HEADSET.replace(':', '_') not in name.upper():
            continue
        if cls in ('Audio/Source', 'Audio/Sink') and props.get('api.bluez5.profile') in (
              'headset-head-unit', 'headset-head-unit-msbc', 'headset-head-unit-cvsd', 'handsfree-head-unit'):
            serial = props.get('object.serial')
            if serial is not None and str(serial).isdigit():
                pair[cls] = str(serial)
    return pair


def microphone_muted(items, serial):
    for item in items:
        info = item.get('info') or {}
        identity = info.get('props') or {}
        if identity.get('media.class') != 'Audio/Source' or str(identity.get('object.serial')) != serial:
            continue
        for props in (info.get('params') or {}).get('Props', []):
            channels = props.get('channelVolumes') or []
            if props.get('mute') is True or props.get('softMute') is True:
                return True
            if props.get('volume') == 0 or (channels and all(level == 0 for level in channels)):
                return True
    return False


def decode_audio_graph(raw):
    """以完整图为基准，按顺序应用明确的删除，其他增量须等新快照。"""
    decoder = json.JSONDecoder()
    text = raw.decode('utf-8').strip()
    graph = None
    while text:
        batch, end = decoder.raw_decode(text)
        if not isinstance(batch, list) or not all(isinstance(row, dict) and type(row.get('id')) is int for row in batch):
            raise ValueError('声卡状态批次格式无效')
        core = any(row['id'] == 0 and row.get('type') == 'PipeWire:Interface:Core'
                   and isinstance(row.get('info'), dict) for row in batch)
        has_client = any(row.get('type') == 'PipeWire:Interface:Client' for row in batch)
        if core and has_client:
            graph = {row['id']:row for row in batch}
        elif graph is not None:
            for row in batch:
                if row['id'] != 0 and row.keys() == {'id','info'} and row['info'] is None:
                    graph.pop(row['id'], None)
                else:
                    graph = None
                    break
        text = text[end:].lstrip()
    if graph is None:
        raise ValueError('读到设备增量，须重新读取完整状态')
    return list(graph.values())


async def read_audio_graph(*, timeout=4):
    deadline = time.monotonic() + timeout
    last_error = None
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            return decode_audio_graph(await command('pw-dump', '-N', timeout=remaining))
        except (ValueError, TimeoutError) as exc:
            last_error = exc
        if attempt < 2:
            await asyncio.sleep(min(.05, max(0, deadline-time.monotonic())))
    raise MediaError('盒端声卡状态读取不完整，暂时无法核对倍思耳机。') from last_error


async def audio_nodes():
    items = await read_audio_graph()
    return headset_nodes(items), items


async def resolve_audio(*, reopen=False):
    routes, items = await audio_nodes()
    if len(routes) == 2 and not reopen:
        return routes
    # 仅在已连接且用户点了开始时，选择这副耳机的双向通话模式，不更改系统默认设备。
    for item in items:
        if not item.get('type', '').endswith(':Device'):
            continue
        info = item.get('info') or {}
        props = info.get('props') or {}
        if str(props.get('api.bluez5.address', '')).upper() != HEADSET and HEADSET.replace(':', '_') not in props.get('device.name','').upper():
            continue
        available = (info.get('params') or {}).get('EnumProfile', [])
        profiles = available
        profiles = [p for p in profiles if p.get('name','').startswith('headset-head-unit') and p.get('available') != 'no']
        profiles.sort(key=lambda p: ('msbc' not in p['name'], -int(p.get('priority', 0))))
        if profiles:
            if reopen:
                # 两个软件节点可能都在，但控制器已释放 SCO。仅重开本副耳机的通话配置。
                alternate = next((p for p in available if p.get('name') == 'a2dp-sink'
                                  and p.get('available') != 'no'), None)
                if alternate is None:
                    alternate = next((p for p in available if p.get('name') == 'off'), None)
                if alternate:
                    try:
                        await command('wpctl', 'set-profile', str(item['id']), str(alternate['index']))
                        for _ in range(10):
                            current, _ = await audio_nodes()
                            if not current:
                                break
                            await asyncio.sleep(.08)
                    finally:
                        await command('wpctl', 'set-profile', str(item['id']), str(profiles[0]['index']))
                else:
                    raise MediaError('耳机通话模式无法重新打开，请重新连接倍思耳机。')
            else:
                await command('wpctl', 'set-profile', str(item['id']), str(profiles[0]['index']))
            for _ in range(10):
                await asyncio.sleep(.25)
                routes, _ = await audio_nodes()
                if len(routes) == 2:
                    return routes
        break
    raise MediaError('请把倍思 Bowie M2s 连接到计算盒，并启用通话麦克风，再点开始对话。')


async def speech_packet_error(window):
    """只核对本句时间窗口内的蓝牙语音包错误，转写正常时无需读日志。"""
    started, ended = window
    epoch_delta = time.time() - time.monotonic()
    try:
        raw = await command('journalctl','-k','--no-pager','-o','json','--output-fields=MESSAGE',
                            '--since',f'@{started+epoch_delta:.3f}','--until',f'@{ended+epoch_delta:.3f}',
                            '-g',r'hci0 corrupted SCO packet',timeout=.35)
        for line in raw.splitlines():
            stamp = int(json.loads(line)['__MONOTONIC_TIMESTAMP'])/1e6
            if started <= stamp <= ended:
                return True
    except (OSError, TimeoutError, ValueError, KeyError, TypeError):
        pass
    return False


async def voice_transport():
    # 已核盒端蓝牙控制器为 hci0。计数器只读包数，不接触音频内容。
    connections, stats = await asyncio.gather(command('hcitool', '-i', 'hci0', 'con'),
                                               command('hciconfig', 'hci0'))
    count = re.search(rb'TX bytes:\d+\s+acl:\d+\s+sco:(\d+)', stats)
    if not count:
        raise MediaError('读取盒端蓝牙语音状态失败，请重新开始。')
    peers = re.findall(rb'\b(ACL|eSCO|SCO)\s+([0-9A-F:]{17})', connections, re.I)
    target = HEADSET.encode()
    voice_peers = {addr.upper() for kind, addr in peers if kind.upper() != b'ACL'}
    acl_peers = {addr.upper() for kind, addr in peers if kind.upper() == b'ACL'}
    # 部分厂商驱动仅枚举 ACL；只有唯一对端时才可归属控制器总包数。
    attributable = voice_peers == {target} or (not voice_peers and acl_peers == {target})
    return attributable, int(count.group(1))


def camera_device():
    # D435i 彩色接口为 UVC interface 03 / video-index0；深度通道不能当成彩色画面。
    for entry in sorted(Path('/dev/v4l/by-path').glob('*:1.3-video-index0')):
        dev = entry.resolve()
        sysdev = Path('/sys/class/video4linux') / dev.name / 'device'
        parents = sysdev.resolve().parents
        if any((p/'idVendor').is_file() and (p/'idVendor').read_text().strip() == '8086'
               and (p/'idProduct').read_text().strip() == '0b3a' for p in parents):
            return str(dev)
    raise MediaError('未找到计算盒上的 D435i 彩色通道；也可以关闭看景，只用语音。')


def bus_check(pipe, name):
    msg = pipe.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
    if msg and msg.type == Gst.MessageType.ERROR:
        raise MediaError(name + '不可用，请检查连接后重新开始。')
    return bool(msg and msg.type == Gst.MessageType.EOS)


def start_pipe(pipe, name):
    if pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        pipe.set_state(Gst.State.NULL)
        raise MediaError(name + '启动失败。')


def pin_node(element, target):
    # 耳机离线时不能把陌生声音或录音静默切到其他声卡。
    element.set_property('target-object', target)
    fields = Gst.Structure.new_empty('props')
    for key in ('node.dont-fallback', 'node.dont-reconnect', 'node.dont-move'):
        fields.set_value(key, True)
    element.set_property('stream-properties', fields)


class Media:
    def __init__(self):
        self.camera = self.microphone = None
        self.rgbd = None
        self.camera_lock = asyncio.Lock()
        self.depth_reason = '相机未开启'
        self.latest = None
        self.micbuf = bytearray()
        self.capture_busy_max_ms = 0
        self.routes = {}
        self.last_check = 0
        self.warm_output = None
        self.transport = {}

    async def vision(self, enabled):
        async with self.camera_lock:
            if not enabled:
                self.close_camera()
                return False
            if self.rgbd or self.camera:
                return True
            await asyncio.to_thread(legacy_available)
            source = RgbdCamera()
            starting = asyncio.create_task(asyncio.to_thread(source.start))
            try:
                await asyncio.shield(starting)
            except asyncio.CancelledError:
                # SDK 启动在工作线程中，等它交回句柄再关，避免结束后仍占相机。
                await asyncio.gather(starting, return_exceptions=True)
                await asyncio.to_thread(source.close)
                raise
            except (ImportError, OSError, RuntimeError, ValueError):
                await asyncio.to_thread(source.close)
                self.depth_reason = '彩深启动失败，当前没有可用深度'
                return self._start_color_only()
            self.rgbd = source
            return True

    def _start_color_only(self):
        # 彩深启动失败时已释放 SDK；单彩色只保留原问景能力。
        try:
            dev = camera_device()
            camera = Gst.parse_launch(
                f'v4l2src device={dev} ! video/x-raw,format=YUY2,width=640,height=480,framerate=15/1 '
                '! videorate drop-only=true ! video/x-raw,framerate=5/1 ! videoconvert ! jpegenc quality=72 '
                '! appsink name=pic sync=false max-buffers=1 drop=true')
            start_pipe(camera, '盒端摄像头')
        except (GLib.Error, OSError, RuntimeError, ValueError):
            return False
        self.camera = camera
        return True

    def obstruction(self):
        if self.rgbd:
            return self.rgbd.obstruction()
        return dict(status='unknown', reason=self.depth_reason)

    def depth_health(self):
        if not self.rgbd:
            return 'color_only' if self.camera else 'unavailable'
        fact = self.rgbd.obstruction()
        now = time.monotonic_ns()
        if (fact.get('observed_ns') or 0) <= now < (fact.get('valid_until_ns') or 0) and fact.get('valid_fraction'):
            return 'receiving'
        return 'unavailable'

    def close_camera(self):
        if self.rgbd:
            self.rgbd.close()
        if self.camera:
            self.camera.set_state(Gst.State.NULL)
        self.rgbd = self.camera = self.latest = None
        self.depth_reason = '相机未开启'

    def frame(self):
        if self.rgbd:
            return self.rgbd.frame()
        if self.camera:
            try:
                ended = bus_check(self.camera, '盒端摄像头')
            except MediaError:
                ended = True
            if ended:
                self.close_camera()
                self.depth_reason = '相机取流中断'
                return None
            sample = self.camera.get_by_name('pic').try_pull_sample(0)
            if sample:
                buf = sample.get_buffer()
                clock = self.camera.get_clock()
                if clock and buf.pts != Gst.CLOCK_TIME_NONE:
                    age = (clock.get_time() - self.camera.get_base_time() - buf.pts) / Gst.SECOND
                    if -.1 < age < .8:
                        self.latest = (time.monotonic() - max(age, 0), buf.extract_dup(0, buf.get_size()))
        return self.latest if self.latest and time.monotonic() - self.latest[0] < .8 else None

    async def start(self, vision):
        await asyncio.to_thread(legacy_available)
        await self.prepare_headset()
        _, graph = await audio_nodes()
        if microphone_muted(graph, self.routes['Audio/Source']):
            raise MediaError('倍思麦克风已静音或输入音量为零，请恢复输入音量后再开始。')
        await self.vision(vision)

    def stop_warm_output(self):
        if self.warm_output:
            self.warm_output.set_state(Gst.State.NULL)
            self.warm_output = None

    async def prepare_headset(self):
        for attempt in range(2):
            self.routes = await resolve_audio(reopen=bool(attempt))
            _, before = await voice_transport()
            self.warm_output = Gst.parse_launch(
                'audiotestsrc wave=silence is-live=true samplesperbuffer=120 ! '
                'audio/x-raw,format=S16LE,channels=1,rate=24000 ! pipewiresink name=out sync=true')
            pin_node(self.warm_output.get_by_name('out'), self.routes['Audio/Sink'])
            try:
                start_pipe(self.warm_output, '耳机通话声路')
                for _ in range(8):
                    await asyncio.sleep(.18)
                    matched, now = await voice_transport()
                    if matched and now - before >= 4:
                        self.transport = {'profile_reopened': bool(attempt), 'tx_packets': now - before}
                        return
            except MediaError:
                if attempt:
                    raise
            self.stop_warm_output()
        raise MediaError('倍思耳机已连接，但盒子没有发出蓝牙语音包。请确认耳机已戴好并重新连接，再点开始。')

    async def chunks(self, *, hold_output=False):
        # 及时归还声卡缓冲。留四秒容量覆盖长句的句末复核，正常处理时不等待填满。
        self.microphone = Gst.parse_launch(
            'pipewiresrc name=mic always-copy=true ! audioconvert ! audioresample '
            '! audio/x-raw,format=S16LE,channels=1,rate=16000 '
            '! appsink name=pcm sync=false max-bytes=128000 drop=true')
        pin_node(self.microphone.get_by_name('mic'), self.routes['Audio/Source'])
        start_pipe(self.microphone, '耳机麦克风')
        sink = self.microphone.get_by_name('pcm')
        self.capture_busy_max_ms = 0
        last = time.monotonic()
        while True:
            sample = sink.try_pull_sample(0)
            if sample is None:
                bus_check(self.microphone, '耳机麦克风')
                if time.monotonic() - last > 3:
                    raise MediaError('盒子没有收到耳机麦克风数据，请检查耳机连接。')
                await asyncio.sleep(.01)
                continue
            last = time.monotonic()
            # 回听时静音流跨过关麦和两段播放的间隔，维持同一条通话连接。
            if not hold_output:
                self.stop_warm_output()
            buf = sample.get_buffer()
            self.micbuf.extend(buf.extract_dup(0, buf.get_size()))
            while len(self.micbuf) >= 3200:
                raw = bytes(self.micbuf[:3200])
                del self.micbuf[:3200]
                yielded = time.monotonic()
                yield raw
                busy = round((time.monotonic() - yielded) * 1000)
                self.capture_busy_max_ms = max(self.capture_busy_max_ms, busy)

    async def guard(self):
        if time.monotonic() - self.last_check < 1:
            return
        self.last_check = time.monotonic()
        await asyncio.to_thread(legacy_available)
        routes, _ = await audio_nodes()
        if routes != self.routes:
            raise MediaError('耳机声音连接已变化，本轮已结束。请重新连接后开始。')

    def close_microphone(self):
        if self.microphone:
            self.microphone.set_state(Gst.State.NULL)
        self.microphone = None
        self.micbuf.clear()

    def close(self):
        self.close_microphone()
        self.stop_warm_output()
        self.close_camera()


class BrowserPlayer:
    """把盒端生成的 PCM 送到电脑，浏览器播放结束后才生成回执。"""

    def __init__(self, ws):
        from collections import deque
        self.ws = ws
        self.pending = deque()
        self.serial = 0
        self.rid = None
        self.size = 0
        self.deadline = None
        self.acknowledged = False

    def push(self, rid, raw):
        if not raw or len(raw) % 2:
            raise MediaError('播报音频格式有误。')
        if self.rid != rid:
            self.clear()
            self.serial += 1
            self.rid = rid
            self.size = 0
            self.pending.append(dict(type='pc_play',serial=self.serial))
        if self.size + len(raw) > 48000*45:
            raise MediaError('电脑播放队列已满，请重新开始。')
        self.pending.append(raw)
        self.size += len(raw)

    def finish(self, rid):
        if self.rid == rid and self.deadline is None:
            self.deadline = time.monotonic() + self.size/48000 + 6
            self.pending.append(dict(type='pc_play_end',serial=self.serial))

    async def flush(self):
        try:
            async with asyncio.timeout(2):
                for _ in range(16):
                    if not self.pending:
                        break
                    message = self.pending.popleft()
                    if isinstance(message, bytes):
                        await self.ws.send_bytes(message)
                    else:
                        await self.ws.send_json(message)
        except (ConnectionError, TimeoutError) as exc:
            raise MediaError('盒子送不到电脑的播放器，请重新开始。') from exc

    def acknowledge(self, serial, size):
        if self.rid and self.deadline is not None and serial==self.serial and size==self.size:
            self.acknowledged = True

    def poll(self):
        if self.acknowledged:
            result = dict(id=self.rid,bytes=self.size,sink='computer_audio')
            self.rid = None
            self.clear()
            return result
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise MediaError('电脑未确认播报结束，请检查浏览器的声音输出。')
        return None

    def clear(self):
        if self.rid is not None:
            self.pending.clear()
            self.pending.append(dict(type='pc_play_cancel',serial=self.serial))
        self.rid = self.deadline = None
        self.acknowledged = False


class BrowserAudioMedia(Media):
    """使用计算盒的画面与深度，由浏览器提供本轮音频输入输出。"""

    audio_source = 'computer'

    def __init__(self, ws):
        super().__init__()
        self.player = BrowserPlayer(ws)
        self.audio = asyncio.Queue(maxsize=40)
        self.last_check = 0

    async def start(self, vision):
        await asyncio.to_thread(legacy_available)
        await self.vision(vision)

    def feed_audio(self, raw):
        if len(raw)!=3200:
            raise MediaError('收到的电脑麦克风数据不完整，请重新开始。')
        try:
            self.audio.put_nowait(raw)
        except asyncio.QueueFull as exc:
            raise MediaError('电脑收音的数据已积压，请重新开始。') from exc

    async def chunks(self):
        while True:
            try:
                yield await asyncio.wait_for(self.audio.get(),timeout=5)
            except TimeoutError as exc:
                raise MediaError('没有收到电脑麦克风数据，请检查浏览器权限后重新开始。') from exc

    async def guard(self):
        if (self.rgbd or self.camera) and time.monotonic()-self.last_check >= 1:
            self.last_check = time.monotonic()
            await asyncio.to_thread(legacy_available)


class Player:
    """一条云端原生 PCM 播放通道。正常回答排到末尾；插话直接清除整个待播队列。"""
    def __init__(self, target, muted=False, *, input_rate=24000):
        if not target and not muted:
            raise MediaError('没有指定耳机播放端')
        self.target, self.muted = target, muted
        if input_rate not in (16000,24000):
            raise ValueError('播放采样率无效')
        self.input_rate = input_rate
        self.pipe = self.src = self.rid = None
        self.output_process = None
        self.size = 0
        self.rendered = 0
        self.digest = hashlib.sha256()
        self.last_receipt = {}

    def _start(self, rid):
        self.clear()
        self.rid = rid
        self.size = self.rendered = 0
        self.digest = hashlib.sha256()
        try:
            if self.muted:
                dest = 'fakesink name=out sync=true signal-handoffs=true'
            else:
                # 原生播放器按声卡时钟取样。送入管道的语音可提前排队，队列满时由工作线程等待。
                self.output_process = subprocess.Popen(
                    ['pw-play', '--target', self.target, '--rate', str(self.input_rate),
                     '--channels', '1', '--format', 's16', '--latency', '40ms',
                     '-P', '{ node.dont-fallback=true node.dont-reconnect=true node.dont-move=true }', '-'],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)
                dest = 'fdsink name=out sync=false async=false'
            self.pipe = Gst.parse_launch(
                'appsrc name=raw format=time is-live=false block=false '
                f'caps=audio/x-raw,format=S16LE,layout=interleaved,rate={self.input_rate},channels=1 ! ' + dest)
            self.src = self.pipe.get_by_name('raw')
            out = self.pipe.get_by_name('out')
            if self.muted:
                out.connect('handoff', self._rendered)
            else:
                out.set_property('fd', self.output_process.stdin.fileno())
            start_pipe(self.pipe, '语音播放')
        except (OSError, GLib.Error, RuntimeError) as exc:
            self.clear()
            raise MediaError('盒端耳机播放器启动失败。') from exc

    def push(self, rid, raw):
        if not raw or len(raw) % 2:
            raise MediaError('云端音频格式错误')
        if self.rid != rid:
            self._start(rid)
        bytes_per_second = self.input_rate * 2
        if self.src.get_property('current-level-bytes') > bytes_per_second * 45:
            raise MediaError('回答音频积压，请重新开始本轮。')
        b = Gst.Buffer.new_wrapped(raw)
        b.pts = self.size * Gst.SECOND // bytes_per_second
        b.duration = len(raw) * Gst.SECOND // bytes_per_second
        if self.src.emit('push-buffer', b) != Gst.FlowReturn.OK:
            raise MediaError('耳机播放未能接收回答。')
        self.size += len(raw)

    def _rendered(self, sink, buffer, pad):
        self.rendered += buffer.get_size()
        self.digest.update(buffer.extract_dup(0, buffer.get_size()))

    def finish(self, rid):
        if self.rid == rid and self.src:
            self.src.emit('end-of-stream')

    def poll(self):
        if self.pipe is None:
            return None
        ended = bus_check(self.pipe, '语音播放')
        if self.output_process is not None:
            # 管道写完只表示已送出。原生播放器收到声卡播完回执后才成功退出。
            if ended and not self.output_process.stdin.closed:
                self.pipe.set_state(Gst.State.NULL)
                self.output_process.stdin.close()
            code = self.output_process.poll()
            if code is None:
                return None
            if code != 0 or not self.output_process.stdin.closed:
                self.clear()
                raise MediaError('倍思耳机未完整接收本次播放。')
        elif not ended:
            return None
        receipt = dict(id=self.rid, bytes=self.size, sink='timed_null' if self.muted else 'box_headset')
        if self.muted:
            receipt.update(rendered_bytes=self.rendered, sha256=self.digest.hexdigest())
        self.last_receipt = receipt
        self.clear()
        return receipt

    def clear(self):
        proc, self.output_process = self.output_process, None
        if proc is not None and proc.poll() is None:
            proc.kill()
        if self.pipe:
            self.pipe.set_state(Gst.State.NULL)
        if proc is not None:
            proc.stdin.close()
            try:
                proc.wait(timeout=.08)
            except subprocess.TimeoutExpired:
                threading.Thread(target=proc.wait, daemon=True).start()
        self.pipe = self.src = self.rid = None

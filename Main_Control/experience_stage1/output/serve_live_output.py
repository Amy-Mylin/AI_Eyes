"""盒端唯一真实合同播放器。默认只预检；root明确启动后才打开输出流。"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid
import wave

import numpy as np


DEFAULT_CONFIG = Path('/home/mylin/Downloads/peizhi/control_stack/output_service_candidate.json')
EXPECTED_RECEIVER = {
    'aieyes/interaction/engine.py': '62039ac66a0e5f88478401c964fead6c402076fa480fa8f76ca9059b5045b75b',
    'aieyes/contract/server.py': '4ac2849688b32272ac453810477da793872df14a37c0d029d5047b7910113b86',
    'aieyes/audio/output.py': '562810bf6f0dece21ebb5fda3ca56fe9d63d03e9fc112ad8534b75250feb3dc1',
}


def write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema') != 'eyes-output-service.v1' or data.get('mode') != 'live-output-only':
        raise ValueError('输出配置版本或模式无效')
    mac = data.get('bluetooth_mac')
    if not isinstance(mac, str) or not re.fullmatch(r'(?:[0-9A-F]{2}:){5}[0-9A-F]{2}', mac):
        raise ValueError('蓝牙MAC配置无效')
    if data.get('sink_profile', 'a2dp-sink') not in {'a2dp-sink', 'headset-head-unit'}:
        raise ValueError('蓝牙输出profile仅支持本轮已核A2DP或HFP')
    if data.get('host') != '127.0.0.1' or type(data.get('port')) is not int or not 0 < data['port'] < 65536:
        raise ValueError('合同端点必须显式为本机loopback端口')
    volume = data.get('volume')
    if type(volume) not in (int, float) or not 0 < volume <= 1:
        raise ValueError('音量配置无效')
    for name in ('receiver_src', 'tts_model', 'assets_dir', 'results_dir'):
        if not isinstance(data.get(name), str) or not data[name].startswith('/home/mylin/'):
            raise ValueError(f'{name}必须指向盒端项目目录')
    if (not isinstance(data.get('expected_voice'), str) or
            not data['expected_voice'] or
            not isinstance(data.get('expected_manifest'), str) or
            not re.fullmatch(r'[0-9a-f]{64}', data['expected_manifest'])):
        raise ValueError('固定语音ID或完整音频manifest SHA缺失')
    if data.get('mic_enabled') is not False:
        raise ValueError('本输出服务不接管麦克风，mic_enabled必须为false')
    return data


def pipewire_dump():
    env = dict(os.environ)
    env['XDG_RUNTIME_DIR'] = f'/run/user/{os.getuid()}'
    socket = Path(env['XDG_RUNTIME_DIR']) / 'pipewire-0'
    if not socket.is_socket():
        raise RuntimeError('当前用户PipeWire会话不可用')
    for attempt in range(2):
        raw = subprocess.run(['pw-dump', '-N'], env=env, check=True, capture_output=True,
                             text=True, timeout=3).stdout
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            if attempt:
                raise RuntimeError('PipeWire快照连续两次不是单个完整JSON')
            time.sleep(.05)
    raise RuntimeError('PipeWire快照不可用')


def resolve_sink(mac, dump, profile='a2dp-sink'):
    matched = []
    for item in dump:
        if not str(item.get('type', '')).endswith(':Node'):
            continue
        props = (item.get('info') or {}).get('props') or {}
        if (props.get('media.class') == 'Audio/Sink' and
                str(props.get('api.bluez5.address', '')).upper() == mac and
                props.get('api.bluez5.profile') == profile and
                isinstance(props.get('node.name'), str)):
            matched.append({'id': item['id'], 'node_name': props['node.name'],
                            'mac': mac, 'profile': props['api.bluez5.profile']})
    if len(matched) != 1:
        raise RuntimeError(f'匹配目标蓝牙模式的输出数量为{len(matched)}，要求唯一')
    return matched[0]


def portaudio_pipewire_device():
    import sounddevice as sd
    devices = sd.query_devices()
    hosts = sd.query_hostapis()
    matched = [(index, item) for index, item in enumerate(devices)
               if item['name'].strip().lower() == 'pipewire'
               and item['max_output_channels'] > 0
               and hosts[item['hostapi']]['name'].upper() == 'ALSA']
    if len(matched) != 1:
        raise RuntimeError(f'PortAudio可定向的pipewire ALSA输出设备数量为{len(matched)}，要求唯一')
    return matched[0][0]


def cached_phrases(assets, *, expected_voice=None, expected_manifest=None):
    from aieyes.interfaces import TtsAudio
    assets = Path(assets)
    phrases = json.loads((assets / 'phrases.json').read_text(encoding='utf-8'))
    if not isinstance(phrases, dict) or not phrases:
        raise ValueError('预生成提示清单为空')
    manifest_path = assets / 'manifest.json'
    manifest_sha = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (expected_manifest is not None and manifest_sha != expected_manifest or
            manifest.get('schema') != 'eyes-fixed-guidance-audio.v1' or
            manifest.get('voice_id') != expected_voice or
            manifest.get('runtime_network_required') is not False or
            manifest.get('phrases_sha256') != sha256(assets / 'phrases.json') or
            not isinstance(manifest.get('phrases'), dict) or
            set(manifest['phrases']) != set(phrases)):
        raise ValueError('固定语音manifest、模型ID或完整WAV清单不符')
    audio = {}
    bytes_total = 0
    for key, text in phrases.items():
        if not isinstance(key, str) or not isinstance(text, str) or not text.strip():
            raise ValueError('预生成提示键或正文无效')
        wav_path = assets / f'{key}.wav'
        item = manifest['phrases'][key]
        if (not isinstance(item, dict) or item.get('text') != text or
                item.get('sha256') != sha256(wav_path)):
            raise ValueError(f'{key}音频文件或正文SHA不符')
        with wave.open(str(wav_path), 'rb') as handle:
            if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
                raise ValueError(f'{key}不是单声道PCM16')
            if (item.get('channels') != handle.getnchannels() or
                    item.get('sample_width_bytes') != handle.getsampwidth() or
                    item.get('sample_rate_hz') != handle.getframerate() or
                    type(item.get('seconds')) not in (int, float) or
                    abs(item['seconds']-handle.getnframes()/handle.getframerate()) > .01):
                raise ValueError(f'{key}音频时长或PCM参数不符')
            samples = np.frombuffer(handle.readframes(handle.getnframes()),
                                    dtype='<i2').astype(np.float32) / 32768
            rate = handle.getframerate()
        audio[text.strip()] = TtsAudio(pcm=samples, sample_rate=rate, text=text.strip())
        bytes_total += samples.nbytes
    return audio, bytes_total, sha256(assets / 'phrases.json'), manifest_sha


def check_route(process_id, sink_id, dump):
    """只认本进程输出stream经PipeWire Link实际进入已核蓝牙sink。"""
    clients = {}
    for item in dump:
        if str(item.get('type', '')).split(':')[-1] == 'Client':
            props = (item.get('info') or {}).get('props') or {}
            clients[item['id']] = str(props.get('application.process.id'))
    stream_ids = set()
    for item in dump:
        if str(item.get('type', '')).split(':')[-1] != 'Node':
            continue
        props = (item.get('info') or {}).get('props') or {}
        if (props.get('media.class') == 'Stream/Output/Audio' and
                (str(props.get('application.process.id')) == str(process_id) or
                 clients.get(props.get('client.id')) == str(process_id))):
            stream_ids.add(item['id'])
    links = [item for item in dump if str(item.get('type', '')).split(':')[-1] == 'Link']
    target_links = []
    wrong_links = []
    for item in links:
        props = (item.get('info') or {}).get('props') or {}
        if props.get('link.output.node') in stream_ids:
            if (props.get('link.input.node') == sink_id and
                    (item.get('info') or {}).get('state') == 'active'):
                target_links.append(item['id'])
            else:
                wrong_links.append(item['id'])
    return {'stream_nodes': sorted(stream_ids), 'target_links': target_links,
            'wrong_links': wrong_links,
            'verified': bool(stream_ids and target_links and not wrong_links)}


def invalidate_ready(ready_path, instance_id, reason):
    """先撤公开就绪状态，再由调用者关合同与声音。"""
    ready_path = Path(ready_path)
    if not ready_path.is_file():
        return False
    current = json.loads(ready_path.read_text(encoding='utf-8'))
    if current.get('instance_id') != instance_id:
        return False
    current.update(status='route_lost', contractListening=False,
                   routeVerified=False, reason=reason,
                   invalidated_mono_ms=time.monotonic_ns() // 1_000_000)
    write_json_atomic(ready_path, current)
    return True


def preflight(config):
    import sounddevice as sd
    import onnxruntime
    import piper
    from aieyes.clock import CLOCK_ID
    src = Path(config['receiver_src'])
    hashes = {name: sha256(src / name) for name in EXPECTED_RECEIVER}
    if hashes != EXPECTED_RECEIVER:
        raise ValueError('receiver源码哈希不是已核候选')
    model = Path(config['tts_model'])
    if not model.is_file() or not model.with_name(model.name + '.json').is_file():
        raise FileNotFoundError('自有花言模型或配套JSON缺失')
    cache, cache_bytes, phrases_sha, manifest_sha = cached_phrases(
        config['assets_dir'], expected_voice=config['expected_voice'],
        expected_manifest=config['expected_manifest'])
    sink = resolve_sink(config['bluetooth_mac'], pipewire_dump(),
                        config.get('sink_profile', 'a2dp-sink'))
    device = portaudio_pipewire_device()
    return {'schema': 'eyes-output-preflight.v1', 'status': 'ready_to_start',
            'clock_id': CLOCK_ID, 'host': config['host'], 'port': config['port'],
            'sink': sink, 'portaudio_pipewire_device_index': device,
            'modelSha256': sha256(model), 'modelConfigSha256': sha256(model.with_name(model.name + '.json')),
            'cachePhrases': len(cache), 'cacheBytes': cache_bytes, 'phrasesSha256': phrases_sha,
            'voice_id': config['expected_voice'],
            'audio_manifest_sha256': manifest_sha,
            'versions': {'sounddevice': sd.__version__, 'onnxruntime': onnxruntime.__version__,
                         'piper': '1.8.0'},
            'receiverSha256': hashes, 'audioStreamOpened': False,
            'microphoneStarted': False, 'contractListening': False,
            'limit': '只读配置/模块/设备枚举，蓝牙链路需正式启动后再核'}


class DisabledFrontend:
    """明确无收音输入；不把未接入的ASR伪装成可用。"""
    listening = False

    def set_listening(self, _enabled):
        return None

    def set_wake_enabled(self, _enabled):
        return None

    def start(self):
        raise RuntimeError('输出专用服务没有麦克风入口')

    def stop(self):
        return None


class DisabledChat:
    turns = ()

    def ask(self, *_args, **_kwargs):
        raise RuntimeError('输出专用服务没有聊天模型')


def make_output_engine_class():
    from aieyes.interaction.engine import InteractionEngine
    class OutputOnlyEngine(InteractionEngine):
        async def _enter_listening(self):
            # 无麦克风时播完回待机，避免触发“请说”等聊天提醒。
            await self._enter_idle()

        def contract_capabilities(self):
            data = super().contract_capabilities()
            data['capabilities'].update({
                'voice_wake': False, 'voice_loop': False, 'speaker_identity': False,
                'scene_compare': False, 'ocr': False, 'vlm': False,
                'frame_from_main_control': False, 'scene_from_main_control': False,
                'control_intent': False, 'guidance_events': True, 'output_cancel': True,
                'guidance_refresh': True, 'guidance_single_segment': True,
            })
            data['supported_evidence_modes'] = ['live']
            data['unimplemented'] = ['麦克风/KWS/VAD/ASR', '普通聊天/VLM/OCR',
                                     'frame.acquire', 'scene.query', 'control.intent']
            data['service']['backend'] = 'xiaoxiao-fixed-cache+piper-offline-fallback'
            return data

        def contract_status(self):
            data = super().contract_status()
            data['mode'] = 'speaking' if self.sink.is_playing else 'idle'
            data['audio_input_state'] = {'state': 'unavailable'}
            data['audio_output_state'] = {'state': 'speaking' if self.sink.is_playing else
                                           'ready' if getattr(self, 'route_verified', False) else 'unavailable'}
            for key in ('kws', 'asr', 'vlm', 'ocr'):
                data['services'][key] = {'state': 'unavailable', 'version': None}
            data['services']['tts'] = {'state': 'ready',
                'version': 'xiaoxiao-fixed-cache+piper-1.8.0-offline-fallback'}
            return data
    return OutputOnlyEngine


class CachedPiperTts:
    def __init__(self, config, cached):
        from aieyes.speech.tts import PiperTts
        from aieyes.config import TtsConfig
        self.cached = dict(cached)
        self.piper = PiperTts(TtsConfig(), model_dir=Path(config['tts_model']).parent,
                              voice_path=config['tts_model'])
        # 预热：第一次 synth 要加载 onnx 与语音库（实测约 2.8s），
        # 不预热就会把这几秒加到用户听到的第一句回答上。
        try:
            if '我在。' not in self.cached:
                self.cached['我在。'] = self.piper.synth('我在。')
        except Exception:
            pass

    def synth(self, text):
        found = self.cached.get((text or '').strip())
        if found is not None:
            return found
        return self.piper.synth(text)


async def serve(config, checked):
    from aieyes.audio.output import AudioSink
    from aieyes.config import AppConfig
    from aieyes.events import EventBus
    from aieyes.interaction.contract_link import ContractLink
    instance_id = f"eyes-output-{uuid.uuid4().hex[:10]}"
    cfg = AppConfig()
    cfg.evidence_mode = 'live'
    cfg.contract.enabled = True
    cfg.contract.host = config['host']
    cfg.contract.port = config['port']
    cfg.contract.role = 'interaction'
    cfg.contract.instance_id = instance_id
    cfg.audio.sample_rate = 16000
    cfg.audio.output_gain_db = 20 * math.log10(config['volume'])
    cfg.models.root = str(Path(config['tts_model']).parents[2])
    cfg.timers.t01_remind_at_ms = 1_000_000
    cfg.timers.t01_initial_wait_ms = 1_000_000
    cached, _, _, _ = cached_phrases(config['assets_dir'],
        expected_voice=config['expected_voice'],
        expected_manifest=config['expected_manifest'])
    tts = CachedPiperTts(config, cached)
    target_id = checked['sink']['id']
    guard = None
    ready_path = Path(config['results_dir']) / 'ready.json'
    instance_id = cfg.contract.instance_id
    def route_is_current():
        try:
            current = pipewire_dump()
            sink_now = resolve_sink(config['bluetooth_mac'], current,
                                    config.get('sink_profile', 'a2dp-sink'))
            return (sink_now['id'] == target_id and
                    check_route(os.getpid(), target_id, current)['verified'])
        except Exception:
            return False
    class TargetAudioSink(AudioSink):
        def play(self, pcm, sample_rate=16000, *, piece_id='', text=''):
            if not route_is_current():
                invalidate_ready(ready_path, instance_id, '播报前蓝牙目标链路失效')
                os._exit(75)  # 进程退出直接关闭合同/PCM，避开PortAudio失效流的卡死。
            if guard is None or guard.poll() is not None:
                invalidate_ready(ready_path, instance_id, '独立关停守护不可用')
                os._exit(76)
            return super().play(pcm, sample_rate, piece_id=piece_id, text=text)
    sink = TargetAudioSink(device=checked['portaudio_pipewire_device_index'],
                           sample_rate=cfg.audio.sample_rate,
                           output_gain_db=cfg.audio.output_gain_db)
    engine = make_output_engine_class()(cfg=cfg, bus=EventBus(), frontend=DisabledFrontend(),
                                       sink=sink, tts=tts, chat=DisabledChat())
    link = ContractLink(cfg, engine=engine)
    engine.attach_contract(link)
    os.environ['XDG_RUNTIME_DIR'] = f'/run/user/{os.getuid()}'
    os.environ['PIPEWIRE_NODE'] = checked['sink']['node_name']
    os.environ['PIPEWIRE_ALSA'] = '{ node.dont-fallback=true node.dont-reconnect=true }'
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stopped.set)
        except NotImplementedError:
            pass
    result_path = Path(config['results_dir'])
    result_path.mkdir(parents=True, exist_ok=True)
    lock = (result_path / 'output_service.lock').open('a+')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError('本机唯一输出服务已有运行实例') from exc
    ready_path = result_path / 'ready.json'
    stderr_path = result_path / f'stderr-{instance_id}.log'
    stderr_fd = os.open(stderr_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    os.dup2(stderr_fd, 2)
    os.close(stderr_fd)
    watch_task = None
    write_json_atomic(ready_path, {
        'schema': 'eyes-output-ready.v1', 'status': 'starting',
        'instance_id': instance_id, 'host': config['host'], 'port': config['port'],
        'contractListening': False, 'audioStreamOpened': False,
        'stderrLog': str(stderr_path)})
    from output_guard import process_identity
    guard_path = Path(__file__).with_name('output_guard.py')
    if not guard_path.is_file():
        raise RuntimeError('独立关停守护源码缺失，拒绝打开输出流')
    starttime, _ = process_identity(os.getpid())
    guard = subprocess.Popen([sys.executable, '-B', str(guard_path),
        '--pid', str(os.getpid()), '--starttime', starttime,
        '--ready', str(ready_path), '--instance', instance_id,
        '--grace-ms', '750', '--stderr-log', str(stderr_path),
        '--max-stderr-bytes', '2000000'], stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    try:
        await asyncio.sleep(.1)
        if guard.poll() is not None:
            raise RuntimeError('独立关停守护未存活，拒绝打开输出流')
        sink.start()  # 仅零PCM回调；合同端口尚未开放，先核路由。
        route = None
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            route = check_route(os.getpid(), checked['sink']['id'], pipewire_dump())
            if route['verified']:
                break
            await asyncio.sleep(.05)
        if route is None or not route['verified']:
            raise RuntimeError(f'AudioSink未证明连到指定蓝牙MAC，拒绝开放合同端口：{route}')
        engine.route_verified = True
        await engine.start()
        if not tts.piper.ready:
            raise RuntimeError('Piper模型未就绪，拒绝开放合同端口')
        await link.start()
        ready = {'schema': 'eyes-output-ready.v1', 'status': 'listening',
                 'host': config['host'], 'port': link.server.bound_port,
                 'clock_id': checked['clock_id'], 'instance_id': instance_id,
                 'evidence_mode': 'live', 'capabilities': engine.contract_capabilities()['capabilities'],
                 'voice_id': checked['voice_id'],
                 'audio_manifest_sha256': checked['audio_manifest_sha256'],
                 'sink': checked['sink'], 'route': route,
                 'routeVerified': True, 'contractListening': True,
                 'audioStreamOpened': True, 'microphoneStarted': False,
                 'acousticStopVerified': False, 'stderrLog': str(stderr_path)}
        write_json_atomic(ready_path, ready)
        print(json.dumps(ready, ensure_ascii=False), flush=True)
        async def watch_route():
            while not stopped.is_set():
                await asyncio.sleep(.5)
                if guard.poll() is not None:
                    invalidate_ready(ready_path, instance_id, '独立关停守护退出')
                    os._exit(76)
                if not route_is_current():
                    invalidate_ready(ready_path, instance_id,
                                     '蓝牙MAC目标的当前PipeWire活动链路失效')
                    os._exit(75)
        watch_task = asyncio.create_task(watch_route())
        await stopped.wait()
    finally:
        if ready_path.is_file():
            old = json.loads(ready_path.read_text(encoding='utf-8'))
            if old.get('instance_id') == instance_id and old.get('status') == 'listening':
                old.update(status='stopping', contractListening=False,
                           invalidated_mono_ms=time.monotonic_ns() // 1_000_000)
                write_json_atomic(ready_path, old)
        if watch_task is not None:
            watch_task.cancel()
            try:
                await watch_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        await link.stop()
        await engine.stop()
        sink.stop()
        try:
            if ready_path.is_file():
                old = json.loads(ready_path.read_text(encoding='utf-8'))
                if old.get('instance_id') == instance_id:
                    old.update(status='stopped' if old.get('status') == 'stopping' else old.get('status'),
                               audioStreamOpened=False,
                               contractListening=False, stopped_mono_ms=time.monotonic_ns() // 1_000_000)
                    write_json_atomic(ready_path, old)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--no-start', action='store_true')
    mode.add_argument('--start', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    src = Path(config['receiver_src'])
    sys.path.insert(0, str(src))
    if args.start:
        from headset_profile import prepare_profile
        profile_preparation = prepare_profile(config, pipewire_dump)
    else:
        profile_preparation = {'requested': False, 'changed': False}
    checked = preflight(config)
    checked['headsetProfilePreparation'] = profile_preparation
    if args.no_start:
        result_path = Path(config['results_dir'])
        result_path.mkdir(parents=True, exist_ok=True)
        (result_path / 'preflight.json').write_text(json.dumps(checked, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')
        print(json.dumps(checked, ensure_ascii=False))
        return
    asyncio.run(serve(config, checked))


if __name__ == '__main__':
    main()

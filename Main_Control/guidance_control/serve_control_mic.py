"""独立麦克风最终ASR→主控四项任务指令；root显式启动前绝不采音。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid
import wave

import numpy as np

DEFAULT_CONFIG = Path('/home/mylin/Downloads/peizhi/control_stack/mic_control_candidate.json')
MAX_CLIPS = 32
MAX_CLIP_SECONDS = 8
MAX_AUDIO_BYTES = 20 * 1024 * 1024


def pipewire_dump():
    env = dict(os.environ, XDG_RUNTIME_DIR=f'/run/user/{os.getuid()}')
    if not (Path(env['XDG_RUNTIME_DIR']) / 'pipewire-0').is_socket():
        raise RuntimeError('当前用户PipeWire会话不可用')
    for attempt in range(2):
        raw = subprocess.run(['pw-dump', '-N'], env=env, capture_output=True,
                             text=True, timeout=3, check=True).stdout
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            if attempt:
                raise RuntimeError('PipeWire快照连续两次无效')
            time.sleep(.05)
    raise RuntimeError('PipeWire快照不可用')
COMMANDS = {
    '暂停': 'pause_guidance', '暂停引导': 'pause_guidance',
    '继续': 'resume_guidance', '继续引导': 'resume_guidance', '恢复引导': 'resume_guidance',
    '结束': 'end_guidance', '结束引导': 'end_guidance', '停止引导': 'end_guidance',
    '重复': 'repeat_guidance', '重复提示': 'repeat_guidance',
    '再说一遍': 'repeat_guidance', '重复刚才的提示': 'repeat_guidance',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_final(text):
    return ''.join((text or '').split()).strip('，。！!？?')


def classify_final(text):
    """只收完整短句；否定、聊天提及和ASR临时片段不触发任务操作。"""
    return COMMANDS.get(normalize_final(text))


def make_complete_frontend_class():
    from aieyes.speech.frontend import SpeechFrontend
    class CompletePrerollSpeechFrontend(SpeechFrontend):
        """起段时从VAD当前原段补喂全部前置帧，避免旧前端漏候选200ms。"""
        def _begin_asr_locked(self, actions):
            if self.asr is None:
                return
            frames = tuple(getattr(self.vad, '_seg', ()))
            if not frames:
                raise RuntimeError('VAD开口时没有已确认原段帧')
            self.asr.start_utterance()
            self._asr_active = True
            for buffered in frames:
                partial = self.asr.accept(buffered)
                if partial:
                    actions.append(('partial', partial, int(buffered.t_start_ms)))
    return CompletePrerollSpeechFrontend


def make_final_asr_class():
    from aieyes.speech.asr import StreamingAsr
    from aieyes.clock import mono_ms
    from aieyes.interfaces import Utterance
    class FinalBlockAsr(StreamingAsr):
        """Paraformer正式末块：input_finished后设is_final，再解完最后一块。"""
        def finalize(self):
            stream = self._stream
            text = ''
            if stream is not None:
                stream.input_finished()
                stream.set_option('is_final', '1')
                while self._recognizer.is_ready(stream):
                    self._recognizer.decode_stream(stream)
                text = str(self._recognizer.get_result(stream)).strip()
            now = mono_ms()  # 末块完成后才是最终ASR结果时刻。
            t_start = self._t_start_ms if self._t_start_ms is not None else now
            t_end = self._t_end_ms if self._t_end_ms is not None else t_start
            result = Utterance(text=text, t_audio_start_ms=int(t_start),
                               t_audio_end_ms=int(t_end), t_final_ms=int(now))
            self.reset()
            return result
    return FinalBlockAsr


def load_config(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema') != 'eyes-mic-control.v1' or data.get('mode') != 'task-active-final-asr':
        raise ValueError('麦克风控制配置版本/模式无效')
    kind = data.get('source_kind')
    if kind == 'analog':
        if data.get('source_node_name') != 'alsa_input.platform-sound.analog-stereo':
            raise ValueError('模拟输入节点与已核配置不符')
    elif kind == 'bluetooth':
        mac = data.get('bluetooth_mac')
        if (mac != '41:AA:00:FD:41:18' or
                data.get('source_node_name') != 'bluez_input.41_AA_00_FD_41_18.0' or
                data.get('source_profile') != 'headset-head-unit'):
            raise ValueError('蓝牙麦克风MAC、HFP节点或profile与本轮实读不符')
    else:
        raise ValueError('必须显式指定analog或bluetooth输入来源')
    for key in ('receiver_src', 'asr_model_dir', 'results_dir'):
        if not isinstance(data.get(key), str) or not data[key].startswith('/home/mylin/'):
            raise ValueError(f'{key}路径无效')
    if data.get('sample_rate') != 16000 or data.get('frame_ms') != 20:
        raise ValueError('本轮ASR输入须为16kHz/20ms')
    if data.get('full_vad_retry', False) is not False:
        raise ValueError('补零/二次识别候选未进入正式麦克风入口')
    return data


def resolve_source(config, dump):
    found = []
    for item in dump:
        if not str(item.get('type', '')).endswith(':Node'):
            continue
        props = (item.get('info') or {}).get('props') or {}
        if props.get('media.class') != 'Audio/Source':
            continue
        if config['source_kind'] == 'analog':
            matched = (props.get('node.name') == config['source_node_name'] and
                       props.get('api.alsa.pcm.stream') == 'capture' and
                       str(props.get('alsa.card')) == '1')
        else:
            matched = (props.get('node.name') == config['source_node_name'] and
                       str(props.get('api.bluez5.address', '')).upper() == config['bluetooth_mac'] and
                       props.get('api.bluez5.profile') == config['source_profile'])
        if matched:
            found.append({'id': item['id'], 'node_name': props['node.name'],
                          'description': props.get('node.description'),
                          'source_kind': config['source_kind'],
                          'bluetooth_mac': props.get('api.bluez5.address'),
                          'profile': props.get('api.bluez5.profile')})
    if len(found) != 1:
        raise RuntimeError(f'目标麦克风Audio/Source匹配数为{len(found)}，要求唯一')
    return found[0]


def input_device_index():
    import sounddevice as sd
    devices = sd.query_devices()
    hosts = sd.query_hostapis()
    found = [i for i, item in enumerate(devices) if item['name'].strip().lower() == 'pipewire'
             and item['max_input_channels'] > 0 and
             hosts[item['hostapi']]['name'].upper() == 'ALSA']
    if len(found) != 1:
        raise RuntimeError(f'PortAudio pipewire 输入设备匹配数为{len(found)}，要求唯一')
    return found[0]


def check_input_route(pid, source_id, dump):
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
        if (props.get('media.class') == 'Stream/Input/Audio' and
                (str(props.get('application.process.id')) == str(pid) or
                 clients.get(props.get('client.id')) == str(pid))):
            stream_ids.add(item['id'])
    target, wrong = [], []
    for item in dump:
        if str(item.get('type', '')).split(':')[-1] != 'Link':
            continue
        props = (item.get('info') or {}).get('props') or {}
        if props.get('link.input.node') in stream_ids:
            (target if props.get('link.output.node') == source_id and
             (item.get('info') or {}).get('state') == 'active' else wrong).append(item['id'])
    return {'stream_nodes': sorted(stream_ids), 'source_links': target,
            'wrong_links': wrong, 'verified': bool(stream_ids and target and not wrong)}


def preflight(config):
    import sounddevice as sd
    import sherpa_onnx
    source = resolve_source(config, pipewire_dump())
    device = input_device_index()
    model = Path(config['asr_model_dir'])
    required = {name: sha256(model / name) for name in ('tokens.txt', 'encoder.int8.onnx', 'decoder.int8.onnx')}
    return {'schema': 'eyes-mic-preflight.v1', 'status': 'source_enumerated_not_tested',
            'source': source, 'portaudio_pipewire_device_index': device,
            'sample_rate': config['sample_rate'], 'frame_ms': config['frame_ms'],
            'asrModelSha256': required, 'sherpaOnnxVersion': sherpa_onnx.__version__,
            'sounddeviceVersion': sd.__version__, 'microphoneStarted': False,
            'asrFinalization': 'complete_vad_preroll+is_final',
            'recordedAudio': False, 'sourceRouteVerified': False,
            'limit': '物理麦克风插入/收音和四词实听均待root现场核验'}


def build_intent(text, *, session_id, clock_id, instance_id, number, now_ms):
    action = classify_final(text)
    if action is None:
        return None
    utterance_id = f'{instance_id}-utterance-{number}'
    request_id = f'{instance_id}-control-{number}'
    return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': f'{instance_id}-message-{number}', 'reply_to': None,
            'request_id': request_id, 'session_id': session_id,
            'producer': {'role': 'interaction', 'instance_id': instance_id},
            'clock_id': clock_id, 'timestamp_mono_ms': now_ms,
            'deadline_mono_ms': now_ms + 1000, 'evidence_mode': 'live',
            'data': {'action': action, 'utterance_id': utterance_id,
                     'final_transcript': text, 'target_ref': None,
                     'user_confirmed': True, 'source_kind': 'final_asr',
                     'asr_stage': 'final'}}


def load_ready(path):
    from aieyes.clock import CLOCK_ID
    ready = json.loads(Path(path).read_text(encoding='utf-8'))
    if (ready.get('schema') != 'eyes-live-control.v1' or ready.get('mode') != 'live'
            or ready.get('clock_id') != CLOCK_ID or
            not isinstance(ready.get('session_id'), str) or not ready['session_id'] or
            not isinstance(ready.get('socket'), str) or
            not ready['socket'].startswith('/home/mylin/Desktop/Eyes/control_stack/')):
        raise ValueError('主控Live intent入口未就绪或身份/时钟不符')
    if not Path(ready['socket']).is_socket():
        raise RuntimeError('主控intent Unix socket不存在')
    return ready


async def send_intent(message, socket_path):
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(socket_path), 1)
    try:
        writer.write((json.dumps(message, ensure_ascii=False, separators=(',', ':')) + '\n').encode())
        await asyncio.wait_for(writer.drain(), 1)
        reply = await asyncio.wait_for(reader.readline(), 1.5)
        if not reply or len(reply) > 4096:
            raise RuntimeError('主控未返回有界控制结果')
        result = json.loads(reply)
        if result.get('request_id') != message['request_id']:
            raise RuntimeError('主控回执request_id不匹配')
        return result
    finally:
        writer.close()
        await writer.wait_closed()


def save_vad_clip(utterance, number, folder, used_bytes, saved_count):
    """只存VAD结束的短PCM16片段；容量满后记录跳过，不删唯一原件。"""
    samples = getattr(utterance, 'samples', None)
    if samples is None:
        return {'state': 'no_vad_samples'}, 0
    raw = np.asarray(samples, dtype=np.float32).reshape(-1)
    limit = 16000 * MAX_CLIP_SECONDS
    clipped = raw[:limit]
    length = clipped.size * 2
    if saved_count >= MAX_CLIPS or used_bytes + length > MAX_AUDIO_BYTES:
        return {'state': 'capacity_limit', 'originalSamples': int(raw.size)}, 0
    pcm = np.rint(np.clip(clipped, -1, 1) * 32767).astype('<i2')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    path = folder / f'vad-{number:04d}.wav'
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(pcm.tobytes())
    os.chmod(path, 0o600)
    return {'state': 'saved', 'path': str(path), 'sha256': sha256(path),
            'samples': int(pcm.size), 'originalSamples': int(raw.size),
            'truncated': raw.size > limit}, length


def create_run_dir(results_dir, instance_id):
    """本轮证据独占目录；同名轮次拒绝覆盖，固定ready仍留模块根。"""
    if not isinstance(instance_id, str) or not instance_id.startswith('mic-') or '/' in instance_id:
        raise ValueError('麦克风运行身份无效')
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    run = root / instance_id
    run.mkdir(mode=0o700, exist_ok=False)
    os.chmod(run, 0o700)
    return run


def replay_wav(path, model_dir):
    """只读旧录音，经真实Paraformer取最终文本；不接麦克风或主控socket。"""
    from aieyes.interfaces import AudioFrame
    with wave.open(str(path), 'rb') as handle:
        if handle.getframerate() != 16000 or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError('旧录音必须为16kHz单声道PCM16')
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768
    asr = make_final_asr_class()(model_dir=model_dir)
    asr.start_utterance()
    for seq, start in enumerate(range(0, len(samples), 320)):
        block = samples[start:start + 320]
        asr.accept(AudioFrame(samples=block, t_start_ms=seq * 20, seq=seq))
    utterance = asr.finalize()
    return {'source': str(path), 'sha256': sha256(path), 'finalTranscript': utterance.text,
            'mappedAction': classify_final(utterance.text), 'recordedAudio': False,
            'microphoneStarted': False}


async def serve(config, ready, checked, ready_path, max_seconds):
    from aieyes.audio.capture import SoundDeviceSource
    from aieyes.audio.vad import EnergyVad
    from aieyes.config import AudioConfig, VadConfig
    from aieyes.clock import mono_ms
    os.environ['XDG_RUNTIME_DIR'] = f'/run/user/{os.getuid()}'
    os.environ['PIPEWIRE_NODE'] = checked['source']['node_name']
    os.environ['PIPEWIRE_ALSA'] = '{ node.dont-fallback=true node.dont-reconnect=true }'
    audio_cfg = AudioConfig(sample_rate=16000, frame_ms=20,
                            input_device=checked['portaudio_pipewire_device_index'])
    source = SoundDeviceSource(audio_cfg, sample_rate=16000, frame_ms=20,
                               device=checked['portaudio_pipewire_device_index'])
    frontend = make_complete_frontend_class()(source, kws=None, vad=EnergyVad(VadConfig()),
                                               asr=make_final_asr_class()(model_dir=config['asr_model_dir']))
    queue = asyncio.Queue(maxsize=4)
    loop = asyncio.get_running_loop()
    instance_id = f'mic-{uuid.uuid4().hex[:10]}'
    stop = asyncio.Event()
    started_at = time.monotonic()
    saved_bytes = 0
    saved_count = 0
    levels = {'count': 0, 'sum_rms': 0.0, 'peak_rms': 0.0}
    level_lock = threading.Lock()
    next_level_report = started_at + 5
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    def received(utterance):
        def enqueue():
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(utterance)
        loop.call_soon_threadsafe(enqueue)
    frontend.on_utterance = received
    def on_level(rms, _when):
        with level_lock:
            levels['count'] += 1
            levels['sum_rms'] += rms
            levels['peak_rms'] = max(levels['peak_rms'], rms)
    frontend.on_level = on_level
    try:
        frontend.start()  # 只有root显式--start后才打开当前源；最初不启用听写。
        route = None
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            route = check_input_route(os.getpid(), checked['source']['id'], pipewire_dump())
            if route['verified']:
                break
            await asyncio.sleep(.05)
        if route is None or not route['verified']:
            raise RuntimeError(f'麦克风流未证实来自指定板载source：{route}')
        frontend.set_listening(True)  # 任务已active，由root启动；免唤醒仅收最终短命令。
        result_path = Path(config['results_dir'])
        run_path = create_run_dir(result_path, instance_id)
        own_ready = {'schema': 'eyes-mic-ready.v1', 'status': 'listening_unverified_acoustic',
                     'instance_id': instance_id, 'source': checked['source'], 'route': route,
                     'runPath': str(run_path),
                     'session_id': ready['session_id'], 'clock_id': ready['clock_id'],
                     'microphoneStarted': True, 'continuousRawAudioSaved': False,
                     'vadClipRecordingEnabled': True,
                     'asrFinalization': 'complete_vad_preroll+is_final',
                     'finalCommandActions': sorted(set(COMMANDS.values()))}
        (result_path / 'ready.json').write_text(json.dumps(own_ready, ensure_ascii=False, indent=2),
                                               encoding='utf-8')
        (run_path / 'ready.json').write_text(json.dumps(own_ready, ensure_ascii=False, indent=2),
                                             encoding='utf-8')
        print(json.dumps(own_ready, ensure_ascii=False), flush=True)
        number = 0
        while not stop.is_set():
            if time.monotonic() - started_at >= max_seconds:
                stop.set()
                break
            try:
                utterance = await asyncio.wait_for(queue.get(), .5)
            except asyncio.TimeoutError:
                if time.monotonic() >= next_level_report:
                    with level_lock:
                        summary = dict(levels)
                        levels.update(count=0, sum_rms=0.0, peak_rms=0.0)
                    summary.update(elapsedSeconds=round(time.monotonic() - started_at, 1),
                                   meanRms=(summary['sum_rms'] / summary['count']) if summary['count'] else 0.0,
                                   vadSegments=number)
                    with (run_path / 'level_summary.jsonl').open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps(summary, ensure_ascii=False) + '\n')
                    next_level_report += 5
                try:
                    current = load_ready(ready_path)
                    if current['session_id'] != ready['session_id'] or current['socket'] != ready['socket']:
                        stop.set()
                        break
                except (OSError, ValueError, RuntimeError):
                    stop.set()
                    break
                route = check_input_route(os.getpid(), checked['source']['id'], pipewire_dump())
                if not route['verified']:
                    raise RuntimeError('麦克风源链路失效，停止接收任务指令')
                continue
            number += 1
            stale = mono_ms() - utterance.t_final_ms > 1000
            action = classify_final(utterance.text)
            basis = 'complete_vad_is_final_exact' if action is not None else 'rejected'
            message = (None if stale or action is None else build_intent(utterance.text,
                session_id=ready['session_id'], clock_id=ready['clock_id'],
                instance_id=instance_id, number=number, now_ms=mono_ms()))
            result = {'status': 'not_sent', 'reason': 'stale_final' if stale else basis}
            if message is not None:
                try:
                    result = await send_intent(message, ready['socket'])
                except (OSError, RuntimeError, asyncio.TimeoutError) as exc:
                    result = {'status': 'error', 'reason': type(exc).__name__}
            clip, length = await asyncio.to_thread(save_vad_clip, utterance, number,
                run_path / 'utterances', saved_bytes, saved_count)
            if clip['state'] == 'saved':
                saved_bytes += length
                saved_count += 1
            line = {'utterance_id': f'{instance_id}-utterance-{number}',
                    'action': message['data']['action'] if message else None,
                    'finalTranscript': utterance.text,
                    'asrFinalization': 'complete_vad_preroll+is_final',
                    'decisionBasis': basis,
                    'audioStartMonoMs': utterance.t_audio_start_ms,
                    'audioEndMonoMs': utterance.t_audio_end_ms,
                    'asrFinalMonoMs': utterance.t_final_ms,
                    'result': result, 'vadClip': clip}
            with (run_path / 'control_results.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(line, ensure_ascii=False) + '\n')
            if (message is not None and message['data']['action'] == 'end_guidance' and
                    (result.get('data') or {}).get('operation_state') == 'completed'):
                stop.set()
    finally:
        try:
            frontend.stop()
        finally:
            own_ready_path = Path(config['results_dir']) / 'ready.json'
            if own_ready_path.is_file():
                old = json.loads(own_ready_path.read_text(encoding='utf-8'))
                if old.get('instance_id') == instance_id:
                    old.update(status='stopped', microphoneStarted=False,
                               stoppedMonoMs=int(time.monotonic() * 1000),
                               vadClipsSaved=saved_count, vadClipBytes=saved_bytes)
                    own_ready_path.write_text(json.dumps(old, ensure_ascii=False, indent=2),
                                              encoding='utf-8')
                    (Path(config['results_dir']) / instance_id / 'ready.json').write_text(
                        json.dumps(old, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--no-start', action='store_true')
    mode.add_argument('--replay-wav', type=Path)
    mode.add_argument('--start', action='store_true')
    parser.add_argument('--live-ready', type=Path)
    parser.add_argument('--max-seconds', type=int, default=600)
    args = parser.parse_args()
    config = load_config(args.config)
    sys.path.insert(0, config['receiver_src'])
    checked = preflight(config)
    if args.no_start:
        result_path = Path(config['results_dir'])
        result_path.mkdir(parents=True, exist_ok=True)
        (result_path / 'preflight.json').write_text(json.dumps(checked, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')
        print(json.dumps(checked, ensure_ascii=False))
        return
    if args.replay_wav is not None:
        print(json.dumps(replay_wav(args.replay_wav, config['asr_model_dir']), ensure_ascii=False))
        return
    if args.live_ready is None:
        parser.error('--start需要主控live ready JSON')
    if not 1 <= args.max_seconds <= 600:
        parser.error('--max-seconds必须为1..600')
    asyncio.run(serve(config, load_ready(args.live_ready), checked,
                      args.live_ready, args.max_seconds))


if __name__ == '__main__':
    main()

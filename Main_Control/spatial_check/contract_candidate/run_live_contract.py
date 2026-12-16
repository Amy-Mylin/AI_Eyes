"""教室已认证按钮 → D435i 实时彩深 → 主控 → 唯一 Nuo 输出；无 --start 不开设备。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'guidance_control'))
sys.path.insert(0, str(HERE.parent))

import classroom_runner
from classroom_transport import ClassroomTransport
from control import GuidanceControl
from live_rgbd_adapter import ContractCaptureSession, LiveCandidateAdapter, preflight
from nuo_client import NuoClient
from producer import CandidateCoordinator, ObstacleContractPlayer


ACTION_INTENT = {'pause': 'pause_guidance', 'resume': 'resume_guidance',
                 'stop': 'end_guidance'}
MIC_PYTHON = Path('/home/mylin/Desktop/Eyes/control_stack/.venv/bin/python')
MIC_SCRIPT = Path('/home/mylin/Desktop/Eyes/control_stack/app/Main_Control/guidance_control/serve_control_mic.py')
MIC_CONFIG = Path('/home/mylin/Downloads/peizhi/control_stack/mic_control_bluetooth_candidate.json')
OUTPUT_PYTHON = Path('/home/mylin/Desktop/Eyes/control_stack/.venv/bin/python')
OUTPUT_SCRIPT = Path('/home/mylin/Desktop/Eyes/control_stack/results/live_output_candidate_20261115/staged_hfp/serve_live_output.py')
OUTPUT_CONFIG = Path('/home/mylin/Downloads/peizhi/control_stack/output_service_hfp_candidate.json')
OUTPUT_READY = Path('/home/mylin/Desktop/Eyes/control_stack/results/live_output_hfp_candidate_20261115/ready.json')
OUTPUT_PORT = 18701
# 隔离发布自带输出端，工作树及历史发布继续使用各自既有入口。
_packaged_output = HERE.parents[3] / 'output' / 'serve_output.py'
if _packaged_output.is_file():
    OUTPUT_SCRIPT = _packaged_output
    OUTPUT_CONFIG = Path('/home/mylin/Downloads/peizhi/control_stack/output_service_classroom_candidate.json')
    OUTPUT_READY = Path('/home/mylin/Desktop/Eyes/control_stack/results/classroom_output_20261115/ready.json')
TEXT_PHRASE = {'已暂停。': 'paused', '已结束。': 'ended',
               '已继续，正在重新确认。': 'resumed',
               '前下方有凸起，请停下。': 'ground_blocked',
               '停下。': 'blocked'}


def read_ready(path, *, expected_voice=None, expected_manifest=None):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('唯一输出ready必须是对象')
    host = data.get('host')
    port = data.get('port')
    clock_id = data.get('clock_id', data.get('clockId'))
    peer = data.get('instance_id')
    if (data.get('schema') != 'eyes-output-ready.v1' or
            data.get('status') != 'listening' or
            data.get('evidence_mode') != 'live' or
            data.get('audioStreamOpened') is not True or
            (data.get('route') or {}).get('verified') is not True or
            not isinstance(peer, str) or not peer or
            host != '127.0.0.1' or type(port) is not int or not 0 < port < 65536
            or not isinstance(clock_id, str) or not clock_id):
        raise ValueError('唯一输出 ready 文件缺少本机 host、端口或时钟域')
    if (expected_voice is not None and
            (data.get('voice_id') != expected_voice or
             data.get('audio_manifest_sha256') != expected_manifest)):
        raise ValueError('唯一输出仍加载旧音色或旧WAV manifest，拒绝复用ready')
    return host, port, clock_id, peer


def expected_output_audio():
    config = json.loads(OUTPUT_CONFIG.read_text(encoding='utf-8'))
    voice = config.get('expected_voice')
    digest = config.get('expected_manifest')
    if (not isinstance(voice, str) or not voice or
            not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest)):
        raise ValueError('活动输出配置缺固定音色及音频包SHA')
    return voice, digest


def button_intent(*, action, session, instance_id, request_id, now_ms=None):
    if action not in {'start_guidance', 'pause_guidance', 'resume_guidance',
                      'end_guidance'} or not request_id:
        raise ValueError('按钮动作或请求身份无效')
    stamp = time.monotonic_ns() // 1_000_000 if now_ms is None else now_ms
    data = {'action': action, 'utterance_id': f'button-{request_id}',
            'source_kind': 'button', 'user_confirmed': True}
    if action == 'start_guidance':
        data['target_ref'] = {'kind': 'local'}
    return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': f'ui-{request_id}', 'request_id': request_id,
            'session_id': session, 'timestamp_mono_ms': stamp,
            'deadline_mono_ms': stamp + 1000,
            'clock_id': 'aieyes-monotonic-boot', 'evidence_mode': 'live',
            'producer': {'role': 'interaction', 'instance_id': instance_id},
            'data': data}


class ClassroomCoordinator(CandidateCoordinator):
    """把唯一播放器回执映射回既有教室桥 audio 行。"""

    def __init__(self, source, control, output, capture, expected_peer):
        super().__init__(source, control, output)
        self.capture = capture
        self.expected_peer = expected_peer
        self.audio_serial = 0
        self.event_info = {}

    async def connect_output(self):
        await super().connect_output()
        if self.output.peer_instance != self.expected_peer:
            raise ConnectionError('唯一输出实例与ready文件不一致')

    async def handle(self, message):
        outputs = await super().handle(message)
        for item in outputs:
            if item.get('type') != 'guidance.event' or item.get('data', {}).get('refresh'):
                continue
            event = item['data']
            epoch = (self.capture.epoch + 1 if event.get('text') == '已继续，正在重新确认。'
                     else self.capture.epoch)
            source_info = self.event_sources.get(event['event_id'])
            self.event_info[event['event_id']] = (event['text'], epoch,
                source_info[2] if source_info else None,
                source_info[0] if source_info else None)
        if message.get('type') != 'playback.status':
            return outputs
        data = message.get('data') or {}
        event_id = data.get('source_event_id')
        info = self.event_info.get(event_id)
        state = data.get('state')
        if info is None or state not in {'started', 'completed', 'cancelled', 'failed', 'dropped_stale'}:
            return outputs
        key = f"{event_id}:{data.get('utterance_id')}:{data.get('segment_index')}"
        accepted = self.control.playback.get(key, {}).get('state') == state
        if not accepted:
            return outputs
        text, epoch, source_seq, risk_id = info
        self.audio_serial += 1
        row = {'kind': 'audio', 'session': self.capture.session, 'mode': 'live',
               'sourceEpoch': epoch, 'seq': self.audio_serial,
               'state': 'error' if state in {'failed', 'dropped_stale'} else state,
               'phrase': ('ground_blocked' if risk_id and ':ground:' in risk_id
                          else TEXT_PHRASE.get(text, 'guidance')), 'text': text,
               'boxNs': time.monotonic_ns()}
        if source_seq is not None:
            row['sourceSeq'] = source_seq
        if data.get('reason_code'):
            row['reason'] = str(data['reason_code'])
        self.capture.record(row)
        classroom_runner.emit(row)
        return outputs


def stdin_reader(loop, commands):
    for line in sys.stdin:
        try:
            value = json.loads(line)
            if (not isinstance(value, dict) or value.get('action') not in
                    {'ping', 'pause', 'resume', 'stop', 'confirm_scene'}):
                raise ValueError('控制动作无效')
        except (json.JSONDecodeError, ValueError, TypeError):
            value = {'action': 'invalid'}
        loop.call_soon_threadsafe(commands.put_nowait, value)
    loop.call_soon_threadsafe(commands.put_nowait, {'action': 'eof'})


def valid_mic_intent(message, *, session, clock_id):
    data = message.get('data') or {}
    producer = message.get('producer') or {}
    return (message.get('schema_version') == 'interaction.v0.1'
            and message.get('type') == 'control.intent'
            and message.get('session_id') == session
            and message.get('clock_id') == clock_id
            and message.get('evidence_mode') == 'live'
            and producer.get('role') == 'interaction'
            and isinstance(producer.get('instance_id'), str)
            and data.get('source_kind') == 'final_asr'
            and data.get('asr_stage') == 'final'
            and data.get('user_confirmed') is True
            and data.get('action') in {'start_guidance', 'pause_guidance',
                                       'resume_guidance', 'end_guidance', 'repeat_guidance'}
            and all(isinstance(message.get(key), str) and message[key]
                    for key in ('message_id', 'request_id'))
            and isinstance(data.get('utterance_id'), str) and data['utterance_id']
            and type(message.get('deadline_mono_ms')) is int
            and message['deadline_mono_ms'] > time.monotonic_ns() // 1_000_000)


async def drain_mic_log(stream, path, *, limit=65_536):
    """持续排空子进程管道，只保存前64 KiB，避免日志撑满阻塞收音进程。"""
    saved = 0
    with path.open('wb') as handle:
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                return
            if saved < limit:
                part = chunk[:limit - saved]
                handle.write(part)
                saved += len(part)


async def launch_control_mic(ready_path, out_dir, *, spawn=asyncio.create_subprocess_exec):
    """只在页面显式开关打开且 owner socket 已就绪后拉起一次独立收音。"""
    if not MIC_PYTHON.is_file() or not MIC_SCRIPT.is_file() or not ready_path.is_file():
        raise FileNotFoundError('麦克风venv、服务脚本或本轮控制ready缺失')
    process = await spawn(str(MIC_PYTHON), str(MIC_SCRIPT), '--start',
        '--live-ready', str(ready_path), '--config', str(MIC_CONFIG),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    stdout_task = asyncio.create_task(drain_mic_log(process.stdout,
        out_dir / 'mic_control.stdout.log'))
    stderr_task = asyncio.create_task(drain_mic_log(process.stderr,
        out_dir / 'mic_control.stderr.log'))
    return process, (stdout_task, stderr_task)


async def output_port_open(host, port, *, connect=asyncio.open_connection):
    try:
        reader, writer = await asyncio.wait_for(connect(host, port), timeout=.4)
        writer.close()
        await asyncio.wait_for(writer.wait_closed(), timeout=.4)
        return True
    except (OSError, asyncio.TimeoutError):
        return False


async def stop_owned_output(process, log_tasks):
    """只停止本轮创建的输出子进程；所有等待有界。"""
    if process.returncode is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(process.wait(), timeout=1.0)
    except asyncio.TimeoutError:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            pass
    if log_tasks:
        try:
            await asyncio.wait_for(asyncio.gather(*log_tasks), timeout=.5)
        except asyncio.TimeoutError:
            for task in log_tasks:
                task.cancel()


async def ensure_output_ready(ready_path, out_dir, *, allow_launch,
                              probe=output_port_open,
                              spawn=asyncio.create_subprocess_exec):
    """复用有真实端口的现存唯一输出；仅显式授权时尝试固定候选启动。"""
    expected = (expected_output_audio() if ready_path.resolve() == OUTPUT_READY
                else (None, None))
    old_instance = None
    try:
        old_ready = json.loads(ready_path.read_text(encoding='utf-8'))
        old_instance = old_ready.get('instance_id') if isinstance(old_ready, dict) else None
        ready = read_ready(ready_path, expected_voice=expected[0],
                           expected_manifest=expected[1])
        if await probe(ready[0], ready[1]):
            return ready, None, ()
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    if not allow_launch:
        raise RuntimeError('唯一输出ready无效或端口不可达，未授权自行启动')
    if await probe('127.0.0.1', OUTPUT_PORT):
        raise RuntimeError('固定输出端口仍在监听而ready无效，拒绝第二播放器')
    if (ready_path.resolve() != OUTPUT_READY or not OUTPUT_PYTHON.is_file()
            or not OUTPUT_SCRIPT.is_file() or not OUTPUT_CONFIG.is_file()):
        raise RuntimeError('输出候选路径或配置不匹配，拒绝启动')
    process = await spawn(str(OUTPUT_PYTHON), str(OUTPUT_SCRIPT), '--start',
        '--config', str(OUTPUT_CONFIG), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE)
    logs = (asyncio.create_task(drain_mic_log(process.stdout,
            out_dir / 'output_service.stdout.log')),
            asyncio.create_task(drain_mic_log(process.stderr,
            out_dir / 'output_service.stderr.log')))
    try:
        until = time.monotonic() + 12.0
        while time.monotonic() < until:
            if process.returncode is not None:
                raise RuntimeError('输出候选启动失败或唯一锁冲突')
            try:
                ready = read_ready(ready_path, expected_voice=expected[0],
                                   expected_manifest=expected[1])
                if ready[3] != old_instance and await probe(ready[0], ready[1]):
                    return ready, process, logs
            except (OSError, ValueError, json.JSONDecodeError):
                pass
            await asyncio.sleep(.1)
        raise TimeoutError('输出候选未在12秒内给出真实ready和可达端口')
    except BaseException:
        await stop_owned_output(process, logs)
        raise


class StartAborted(RuntimeError):
    pass


async def wait_output_ready_or_control(task, commands, *, on_ping):
    """等输出ready期间响应UI取消；正常ping即时回复且计入心跳。"""
    while True:
        incoming = asyncio.create_task(commands.get())
        done, _ = await asyncio.wait((task, incoming), return_when=asyncio.FIRST_COMPLETED)
        if incoming in done:
            item = incoming.result()
            action = item.get('action')
            if action == 'ping':
                on_ping(item)
            elif action in {'pause', 'stop', 'eof', 'invalid'}:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                elif not task.cancelled() and task.exception() is None:
                    _ready, process, logs = task.result()
                    if process is not None:
                        await stop_owned_output(process, logs)
                raise StartAborted(f'开始阶段收到{action}，未打开相机')
        else:
            incoming.cancel()
            try:
                await incoming
            except asyncio.CancelledError:
                pass
        if task in done:
            return task.result()


async def run(args):
    profile = (json.loads(args.ground_profile.read_text(encoding='utf-8-sig'))
               if args.ground_profile else {'status': '佩戴模式，不使用固定支架近地配置'})
    guidance_config = None
    if args.guidance_policy:
        from classroom_guidance_provider import load_candidate_config
        guidance_config = load_candidate_config(args.guidance_config)
    transport = ClassroomTransport()
    classroom_runner._transport = transport
    capture = None
    adapter = None
    capture_task = None
    intent_server = None
    socket_identity = None
    mic_process = None
    mic_log_tasks = ()
    mic_watch_task = None
    output_process = None
    output_log_tasks = ()
    ended = asyncio.Event()
    commands = asyncio.Queue()
    last_ping_ns = [time.monotonic_ns()]
    try:
        capture = ContractCaptureSession(out_root=args.out_root, ground_profile=profile,
                                         wearable_mode=args.mode == 'wearable',
                                         policy_mode=args.guidance_policy)
        capture.guidance_config = guidance_config
        capture.guidance_config_path = args.guidance_config if args.guidance_policy else None
        capture.status('starting', '正在核对唯一输出')
        loop = asyncio.get_running_loop()
        threading.Thread(target=stdin_reader, args=(loop, commands), daemon=True).start()
        def startup_ping(item):
            stamp = time.monotonic_ns()
            last_ping_ns[0] = stamp
            classroom_runner.emit({'kind': 'pong', 'id': item.get('id'), 'boxNs': stamp})
        ready_task = asyncio.create_task(ensure_output_ready(
            args.output_ready, capture.out,
            allow_launch=args.launch_output_if_needed))
        ready, output_process, output_log_tasks = await wait_output_ready_or_control(
            ready_task, commands, on_ping=startup_ping)
        while not commands.empty():
            pending = commands.get_nowait()
            if pending.get('action') == 'ping':
                startup_ping(pending)
            else:
                raise StartAborted(f"开始阶段收到{pending.get('action')}，未打开相机")
        host, port, clock_id, peer = ready
        instance = f'live-main-{uuid.uuid4().hex[:10]}'
        source = ObstacleContractPlayer(session=capture.session, producer_id=instance,
                                        clock_id=clock_id, evidence_mode='live')
        control = GuidanceControl(instance_id=instance)
        output = NuoClient(host, port, instance_id=instance, clock_id=clock_id,
            evidence_mode='live', guidance_refresh=True,
            on_receipt=lambda _: asyncio.sleep(0))
        coordinator = ClassroomCoordinator(source, control, output, capture, peer)
        adapter = LiveCandidateAdapter(capture, coordinator)
        capture.status('starting', '已收到页面开始按钮，连接唯一输出')
        ui_id = f'classroom-ui-{args.ui_run_id}'
        start = button_intent(action='start_guidance', session=capture.session,
            instance_id=ui_id, request_id=f'{args.ui_run_id}-start')
        start['clock_id'] = clock_id
        result = await adapter.start(start)
        if not adapter._accepted(result, 'active_local'):
            raise RuntimeError('用户开始未被主控接受')

        async def mic_client(reader, writer):
            try:
                line = await asyncio.wait_for(reader.readline(), timeout=2.0)
                if not line or len(line) > 65_536:
                    raise ValueError('控制消息长度无效')
                message = json.loads(line.decode('utf-8'))
                if not isinstance(message, dict) or not valid_mic_intent(
                        message, session=capture.session, clock_id=clock_id):
                    raise ValueError('非当前会话最终语音意图')
                reply = asyncio.get_running_loop().create_future()
                await commands.put({'action': 'intent', 'message': message, 'reply': reply})
                response = await asyncio.wait_for(reply, timeout=4.0)
            except (ValueError, json.JSONDecodeError, asyncio.TimeoutError) as error:
                response = {'type': 'control.result', 'status': 'rejected',
                    'data': {'accepted': False, 'reason_code': 'INVALID_PAYLOAD',
                             'message': str(error)}}
            writer.write((json.dumps(response, ensure_ascii=False) + '\n').encode('utf-8'))
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        if args.intent_socket is not None:
            args.intent_socket.parent.mkdir(parents=True, exist_ok=True)
            if args.intent_socket.exists():
                raise RuntimeError('已有控制socket，拒绝覆盖')
            intent_server = await asyncio.start_unix_server(mic_client,
                path=str(args.intent_socket))
            os.chmod(args.intent_socket, 0o600)
            stat = args.intent_socket.stat()
            socket_identity = (stat.st_dev, stat.st_ino)
            ready = {'schema': 'eyes-live-control.v1', 'session_id': capture.session,
                     'clock_id': clock_id, 'socket': str(args.intent_socket), 'mode': 'live'}
            args.intent_ready.parent.mkdir(parents=True, exist_ok=True)
            args.intent_ready.write_text(json.dumps(ready, ensure_ascii=False) + '\n', encoding='utf-8')

        if args.enable_control_mic:
            try:
                mic_process, mic_log_tasks = await launch_control_mic(args.intent_ready, capture.out)
                capture.status(capture.state, '语音控制正在接入；实际收音与识别待核，页面按钮仍可用')
                async def watch_mic():
                    code = await mic_process.wait()
                    capture.record({'kind': 'mic_control', 'session': capture.session,
                                    'state': 'exited', 'exitCode': code,
                                    'boxNs': time.monotonic_ns()})
                    if not ended.is_set() and capture.state not in {'error', 'ended'}:
                        capture.status(capture.state,
                            '语音控制已退出，页面按钮仍可用；停步检测继续')
                mic_watch_task = asyncio.create_task(watch_mic())
            except (OSError, ValueError) as error:
                capture.record({'kind': 'mic_control', 'session': capture.session,
                                'state': 'failed', 'reason': str(error),
                                'boxNs': time.monotonic_ns()})
                capture.status(capture.state,
                    '语音控制未接通，页面按钮仍可用；停步检测继续')

        async def capture_loop():
            while not ended.is_set() and not adapter.failed:
                if capture.pipe is not None and coordinator.control.mode == 'active_local':
                    await adapter.step()
                else:
                    await asyncio.sleep(.02)

        capture_task = asyncio.create_task(capture_loop())
        command_serial = 0
        while not ended.is_set():
            if adapter.failed:
                break
            try:
                item = await asyncio.wait_for(commands.get(), timeout=.1)
            except asyncio.TimeoutError:
                item = None
            if item is None:
                if time.monotonic_ns() - last_ping_ns[0] >= 5_000_000_000:
                    capture.status('error', '页面控制心跳超时，已停止本轮')
                    break
                continue
            action = item['action']
            if action == 'intent':
                message, reply = item['message'], item['reply']
                requested = (message.get('data') or {}).get('action')
                try:
                    if requested == 'pause_guidance':
                        rows = await adapter.pause(message)
                    elif requested == 'resume_guidance':
                        rows = await adapter.resume(message)
                    elif requested == 'end_guidance':
                        rows, _ = await adapter.end(message)
                        ended.set()
                    else:
                        rows = await coordinator.handle(message)
                    answer = next((row for row in rows if row.get('type') == 'control.result'),
                                  {'type': 'control.result', 'data': {'accepted': False,
                                   'reason_code': 'NO_RESULT'}})
                except Exception as error:
                    answer = {'type': 'control.result', 'status': 'rejected',
                        'data': {'accepted': False, 'reason_code': 'RUNTIME_ERROR',
                                 'message': str(error)}}
                if not reply.done():
                    reply.set_result(answer)
                continue
            if action == 'ping':
                last_ping_ns[0] = time.monotonic_ns()
                classroom_runner.emit({'kind': 'pong', 'id': item.get('id'),
                                       'boxNs': last_ping_ns[0]})
                continue
            if action in ('invalid', 'eof'):
                capture.status('error', '页面控制连接断开或动作无效')
                break
            if action == 'confirm_scene':
                runtime = coordinator.runtime
                try:
                    if not args.guidance_policy or not hasattr(runtime, 'confirm_scene'):
                        raise ValueError('本轮尚无佩戴单椅空间检查')
                    confirmation = await asyncio.to_thread(runtime.confirm_scene)
                    capture.record({'kind': 'scene_confirmation',
                                    'session': capture.session, **confirmation})
                    capture.status('calibrating', '已绑定本轮单椅静态声明，等待新原帧及人体占用确认')
                except ValueError as error:
                    capture.status('calibrating', f'单椅场地仍待确认：{error}')
                continue
            command_serial += 1
            request = item.get('id')
            if not isinstance(request, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}', request):
                request = f'{args.ui_run_id}-{action}-{command_serial}'
            intent = button_intent(action=ACTION_INTENT[action], session=capture.session,
                instance_id=ui_id, request_id=request)
            intent['clock_id'] = clock_id
            if action == 'pause':
                await adapter.pause(intent)
            elif action == 'resume':
                await adapter.resume(intent)
            else:
                await adapter.end(intent)
                ended.set()
                break
    except StartAborted as error:
        if capture is not None:
            capture.status('ended', str(error))
        return
    except BaseException as error:
        if capture is not None and capture.state not in {'ended', 'error'}:
            capture.status('error', f'本轮失败：{error}')
        raise
    finally:
        ended.set()
        if intent_server is not None:
            intent_server.close()
            await intent_server.wait_closed()
        if args.intent_ready is not None and args.intent_ready.is_file():
            try:
                current = json.loads(args.intent_ready.read_text(encoding='utf-8'))
                if capture is not None and current.get('session_id') == capture.session:
                    args.intent_ready.unlink()
            except (OSError, json.JSONDecodeError):
                pass
        if args.intent_socket is not None and socket_identity is not None:
            try:
                stat = args.intent_socket.stat()
                if (stat.st_dev, stat.st_ino) == socket_identity:
                    args.intent_socket.unlink()
            except FileNotFoundError:
                pass
        if mic_process is not None:
            try:
                await asyncio.wait_for(mic_process.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                if mic_process.returncode is None:
                    try:
                        mic_process.terminate()  # 只收束本进程创建的子进程。
                    except ProcessLookupError:
                        pass
                try:
                    await asyncio.wait_for(mic_process.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    if mic_process.returncode is None:
                        try:
                            mic_process.kill()
                        except ProcessLookupError:
                            pass
                    try:
                        await asyncio.wait_for(mic_process.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        capture.record({'kind': 'mic_control', 'session': capture.session,
                            'state': 'exit_unconfirmed', 'boxNs': time.monotonic_ns()})
            if mic_watch_task is not None:
                try:
                    await asyncio.wait_for(mic_watch_task, timeout=.5)
                except asyncio.TimeoutError:
                    mic_watch_task.cancel()
            if mic_log_tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*mic_log_tasks), timeout=.5)
                except asyncio.TimeoutError:
                    for task in mic_log_tasks:
                        task.cancel()
        if capture_task is not None:
            await capture_task
        try:
            if adapter is not None:
                await adapter.close()
            elif capture is not None and not capture.log.closed:
                capture.close_log()
        finally:
            if output_process is not None:
                await stop_owned_output(output_process, output_log_tasks)
        transport.close(timeout=1.0)
        classroom_runner._transport = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--ui-run-id')
    parser.add_argument('--output-ready', type=Path)
    parser.add_argument('--ground-profile', type=Path)
    parser.add_argument('--intent-socket', type=Path)
    parser.add_argument('--intent-ready', type=Path)
    parser.add_argument('--enable-control-mic', action='store_true')
    parser.add_argument('--launch-output-if-needed', action='store_true')
    parser.add_argument('--mode', choices=('wearable', 'fixed-stand'), default='wearable')
    parser.add_argument('--guidance-policy', action='store_true')
    parser.add_argument('--guidance-config', type=Path,
        default=Path('/home/mylin/Downloads/peizhi/spatial_check/classroom-guidance-candidate.json'))
    parser.add_argument('--out-root', type=Path,
                        default=Path('/home/mylin/Desktop/Eyes/spatial_check/results'))
    args = parser.parse_args()
    if not args.start:
        print(preflight(), file=sys.stderr)
        return
    if (not args.ui_run_id or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,60}', args.ui_run_id)
            or args.output_ready is None or
            args.mode == 'fixed-stand' and args.ground_profile is None):
        parser.error('已认证页面启动须给 ui-run-id、唯一输出 ready；固定支架需显式配置')
    if args.intent_socket is not None and args.intent_ready is None:
        parser.error('语音控制socket需同时指定ready文件')
    if args.enable_control_mic and (args.intent_socket is None or args.intent_ready is None):
        parser.error('启用语音控制必须同时给本轮socket和ready路径')
    if args.guidance_policy and args.mode != 'wearable':
        parser.error('政策候选只接佩戴彩深；固定支架仍走原观察入口')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()

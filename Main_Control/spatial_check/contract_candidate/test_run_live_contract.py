"""已认证按钮和本机最终语音入口的静态合同门；不触设备。"""

import json
from pathlib import Path
import tempfile
import unittest

import asyncio
import io
from types import SimpleNamespace
from unittest.mock import patch

from run_live_contract import (ClassroomCoordinator, button_intent,
                               drain_mic_log, ensure_output_ready, launch_control_mic, main,
                               StartAborted, stop_owned_output,
                               wait_output_ready_or_control,
                               read_ready, valid_mic_intent)
from producer import ObstacleContractPlayer


class LiveEntryContractTest(unittest.TestCase):
    def test_ready_requires_real_live_output_route(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ready.json'
            ready = {'schema': 'eyes-output-ready.v1', 'status': 'listening',
                     'host': '127.0.0.1', 'port': 18701,
                     'clock_id': 'aieyes-monotonic-boot', 'instance_id': 'nuo-live-1',
                     'evidence_mode': 'live', 'audioStreamOpened': True,
                     'route': {'verified': True}}
            path.write_text(json.dumps(ready), encoding='utf-8')
            self.assertEqual(read_ready(path),
                             ('127.0.0.1', 18701, 'aieyes-monotonic-boot', 'nuo-live-1'))
            with self.assertRaisesRegex(ValueError, '旧音色或旧WAV'):
                read_ready(path, expected_voice='zh-CN-XiaoxiaoNeural',
                           expected_manifest='a'*64)
            path.write_text(json.dumps({**ready,
                'voice_id': 'zh-CN-XiaoxiaoNeural',
                'audio_manifest_sha256': 'a'*64}), encoding='utf-8')
            self.assertEqual(read_ready(path,
                expected_voice='zh-CN-XiaoxiaoNeural', expected_manifest='a'*64)[3],
                'nuo-live-1')
            for change in ({'status': 'preflight'}, {'audioStreamOpened': False},
                           {'route': {'verified': False}}, {'host': '0.0.0.0'},
                           {'evidence_mode': 'synthetic'}):
                with self.subTest(change=change):
                    path.write_text(json.dumps({**ready, **change}), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        read_ready(path)
            path.write_text('[]', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_ready(path)

    def test_button_intent_has_real_live_identity_and_idempotent_ids(self):
        row = button_intent(action='pause_guidance', session='live-one',
            instance_id='classroom-ui-run-1', request_id='run-1-pause-1', now_ms=1000)
        self.assertEqual(row['producer']['role'], 'interaction')
        self.assertEqual(row['data']['source_kind'], 'button')
        self.assertTrue(row['data']['user_confirmed'])
        self.assertEqual(row['request_id'], 'run-1-pause-1')
        self.assertEqual(row['message_id'], 'ui-run-1-pause-1')
        self.assertEqual(row['session_id'], 'live-one')
        self.assertEqual(row['evidence_mode'], 'live')
        self.assertEqual(row['deadline_mono_ms'], 2000)

    def test_mic_ingress_checks_current_final_asr_and_never_labels_button(self):
        import time
        now = time.monotonic_ns() // 1_000_000
        row = {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
               'message_id': 'm1', 'request_id': 'r1', 'session_id': 'live-one',
               'clock_id': 'aieyes-monotonic-boot', 'evidence_mode': 'live',
               'deadline_mono_ms': now + 1000,
               'producer': {'role': 'interaction', 'instance_id': 'mic-one'},
               'data': {'action': 'pause_guidance', 'source_kind': 'final_asr',
                        'asr_stage': 'final', 'user_confirmed': True,
                        'utterance_id': 'u1', 'final_transcript': '暂停'}}
        self.assertTrue(valid_mic_intent(row, session='live-one',
                                         clock_id='aieyes-monotonic-boot'))
        for change in ({'session_id': 'other'}, {'clock_id': 'other'},
                       {'evidence_mode': 'synthetic'},
                       {'data': {**row['data'], 'source_kind': 'button'}},
                       {'data': {**row['data'], 'asr_stage': 'partial'}},
                       {'deadline_mono_ms': now - 1}):
            with self.subTest(change=change):
                self.assertFalse(valid_mic_intent({**row, **change}, session='live-one',
                                                  clock_id='aieyes-monotonic-boot'))

    def test_audio_bridge_uses_new_epoch_for_resume_confirmation(self):
        class FakeControl:
            def __init__(self):
                self.playback = {}
                self.mode = 'active_local'

            def handle(self, message):
                if message['type'] == 'control.intent':
                    return [{'type': 'guidance.event', 'data': {
                        'event_id': 'resume-event', 'text': '已继续，正在重新确认。',
                        'priority': 'information'}}]
                if message['type'] == 'playback.status':
                    data = message['data']
                    self.playback[f"{data['source_event_id']}:{data['utterance_id']}:{data['segment_index']}"] = {
                        'state': data['state']}
                return []

        class FakeOutput:
            async def publish(self, rows):
                pass

        recorded = []
        capture = SimpleNamespace(session='live-one', epoch=1, record=recorded.append)
        source = ObstacleContractPlayer(session='live-one', producer_id='main-one',
            clock_id='aieyes-monotonic-boot', evidence_mode='live')
        bridge = ClassroomCoordinator(source, FakeControl(), FakeOutput(), capture,
                                       expected_peer='nuo-one')

        async def check():
            with patch('classroom_runner.emit', recorded.append):
                await bridge.handle({'type': 'control.intent',
                    'data': {'action': 'resume_guidance'}})
                await bridge.handle({'type': 'playback.status', 'data': {
                    'source_event_id': 'resume-event', 'utterance_id': 'u1',
                    'segment_index': 0, 'state': 'started'}})

        asyncio.run(check())
        audio = [x for x in recorded if x.get('kind') == 'audio']
        self.assertEqual(len(audio), 2)  # 记录与旧桥输出同一条。
        self.assertEqual(audio[0]['sourceEpoch'], 2)
        self.assertEqual(audio[0]['phrase'], 'resumed')

    def test_no_start_even_with_mic_flag_does_not_launch(self):
        with (patch('sys.argv', ['run_live_contract.py', '--enable-control-mic',
                                '--launch-output-if-needed']),
              patch('sys.stderr', new_callable=io.StringIO) as err,
              patch('run_live_contract.launch_control_mic',
                    side_effect=AssertionError('启动了麦克风'))):
            main()
            self.assertIn('未连接相机或输出', err.getvalue())

    def test_explicit_mic_child_uses_own_venv_and_bounded_separate_logs(self):
        async def check(folder):
            root = Path(folder)
            python = root / 'python'
            script = root / 'serve_control_mic.py'
            ready = root / 'live_ready.json'
            for path in (python, script, ready):
                path.write_text('fixture', encoding='utf-8')
            calls = []
            async def fake_spawn(*args, **kwargs):
                calls.append((args, kwargs))
                stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
                stdout.feed_data(b'o' * 70_000)
                stdout.feed_eof()
                stderr.feed_data(b'e' * 70_000)
                stderr.feed_eof()
                return SimpleNamespace(stdout=stdout, stderr=stderr)
            with (patch('run_live_contract.MIC_PYTHON', python),
                  patch('run_live_contract.MIC_SCRIPT', script)):
                _process, tasks = await launch_control_mic(ready, root, spawn=fake_spawn)
                await asyncio.gather(*tasks)
            args, kwargs = calls[0]
            self.assertEqual(args[:2], (str(python), str(script)))
            self.assertEqual(args[2:5], ('--start', '--live-ready', str(ready)))
            self.assertEqual(args[5], '--config')
            self.assertTrue(args[6].replace('\\', '/').endswith(
                '/peizhi/control_stack/mic_control_bluetooth_candidate.json'))
            self.assertEqual(len((root / 'mic_control.stdout.log').read_bytes()), 65_536)
            self.assertEqual(len((root / 'mic_control.stderr.log').read_bytes()), 65_536)
            self.assertNotEqual(kwargs['stdout'], None)

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(check(folder))

    def test_existing_live_output_is_reused_without_spawning(self):
        async def check(folder):
            root = Path(folder)
            ready = root / 'ready.json'
            ready.write_text(json.dumps({'schema': 'eyes-output-ready.v1',
                'status': 'listening', 'evidence_mode': 'live',
                'audioStreamOpened': True, 'route': {'verified': True},
                'host': '127.0.0.1', 'port': 18701,
                'clock_id': 'aieyes-monotonic-boot',
                'instance_id': 'already-running'}), encoding='utf-8')
            async def probe(host, port):
                return True
            async def forbid_spawn(*args, **kwargs):
                raise AssertionError('复用时启动了第二播放器')
            result, child, logs = await ensure_output_ready(ready, root,
                allow_launch=True, probe=probe, spawn=forbid_spawn)
            self.assertEqual(result[3], 'already-running')
            self.assertIsNone(child)
            self.assertEqual(logs, ())

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(check(folder))

    def test_stale_ready_needs_explicit_flag_and_only_fixed_candidate(self):
        async def check(folder):
            root = Path(folder)
            ready = root / 'ready.json'
            old = {'schema': 'eyes-output-ready.v1', 'status': 'listening',
                   'evidence_mode': 'live', 'audioStreamOpened': True,
                   'route': {'verified': True}, 'host': '127.0.0.1',
                   'port': 18701, 'clock_id': 'aieyes-monotonic-boot',
                   'instance_id': 'stale-worker',
                   'voice_id': 'zh-CN-XiaoxiaoNeural',
                   'audio_manifest_sha256': 'a'*64}
            ready.write_text(json.dumps(old), encoding='utf-8')
            async def probe(host, port):
                return False if json.loads(ready.read_text())['instance_id']=='stale-worker' else True
            with self.assertRaises(RuntimeError):
                await ensure_output_ready(ready, root, allow_launch=False, probe=probe)
            python, script, config = (root / name for name in ('python','server.py','config.json'))
            for path in (python, script, config):
                path.write_text('fixture', encoding='utf-8')
            config.write_text(json.dumps({'expected_voice': 'zh-CN-XiaoxiaoNeural',
                'expected_manifest': 'a'*64}), encoding='utf-8')
            calls = []
            async def spawn(*args, **kwargs):
                calls.append(args)
                ready.write_text(json.dumps({**old, 'instance_id': 'new-own-worker'}),
                                 encoding='utf-8')
                stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
                stdout.feed_eof(); stderr.feed_eof()
                return SimpleNamespace(returncode=None, stdout=stdout, stderr=stderr)
            with (patch('run_live_contract.OUTPUT_READY', ready),
                  patch('run_live_contract.OUTPUT_PYTHON', python),
                  patch('run_live_contract.OUTPUT_SCRIPT', script),
                  patch('run_live_contract.OUTPUT_CONFIG', config)):
                result, child, logs = await ensure_output_ready(ready, root,
                    allow_launch=True, probe=probe, spawn=spawn)
            self.assertEqual(result[3], 'new-own-worker')
            self.assertIsNotNone(child)
            self.assertEqual(calls[0][2:5], ('--start','--config',str(config)))
            await asyncio.gather(*logs)

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(check(folder))

    def test_lock_conflict_fails_without_killing_external_worker(self):
        async def check(folder):
            root = Path(folder)
            ready = root / 'ready.json'
            python, script, config = (root / name for name in ('python','server.py','config.json'))
            for path in (python, script, config):
                path.write_text('fixture', encoding='utf-8')
            config.write_text(json.dumps({'expected_voice': 'zh-CN-XiaoxiaoNeural',
                'expected_manifest': 'a'*64}), encoding='utf-8')
            stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
            stdout.feed_eof(); stderr.feed_eof()
            killed = []
            process = SimpleNamespace(returncode=17, stdout=stdout, stderr=stderr,
                wait=lambda: asyncio.sleep(0, result=17),
                terminate=lambda: killed.append('terminate'),
                kill=lambda: killed.append('kill'))
            async def spawn(*args, **kwargs):
                return process
            async def probe(host, port):
                return False
            with (patch('run_live_contract.OUTPUT_READY', ready),
                  patch('run_live_contract.OUTPUT_PYTHON', python),
                  patch('run_live_contract.OUTPUT_SCRIPT', script),
                  patch('run_live_contract.OUTPUT_CONFIG', config)):
                with self.assertRaisesRegex(RuntimeError, '锁冲突'):
                    await ensure_output_ready(ready, root, allow_launch=True,
                                              probe=probe, spawn=spawn)
            self.assertEqual(killed, [])

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(check(folder))

    def test_invalid_ready_with_fixed_port_open_refuses_second_player(self):
        async def check(folder):
            ready = Path(folder) / 'ready.json'
            ready.write_text('[]', encoding='utf-8')
            async def port_open(host, port):
                self.assertEqual((host, port), ('127.0.0.1', 18701))
                return True
            async def forbid_spawn(*args, **kwargs):
                raise AssertionError('固定端口仍开却启动第二播放器')
            with self.assertRaisesRegex(RuntimeError, '端口仍在监听'):
                await ensure_output_ready(ready, Path(folder), allow_launch=True,
                                          probe=port_open, spawn=forbid_spawn)

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(check(folder))

    def test_startup_wait_ping_then_stop_cancels_before_camera(self):
        async def check():
            cancelled = asyncio.Event()
            async def slow_ready():
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
            task = asyncio.create_task(slow_ready())
            commands = asyncio.Queue()
            commands.put_nowait({'action': 'ping', 'id': 'p1'})
            commands.put_nowait({'action': 'stop'})
            pings = []
            with self.assertRaises(StartAborted):
                await wait_output_ready_or_control(task, commands,
                    on_ping=lambda item: pings.append(item['id']))
            self.assertTrue(cancelled.is_set())
            self.assertEqual(pings, ['p1'])
            self.assertTrue(task.cancelled())

        asyncio.run(check())

    def test_only_owned_output_child_is_stopped(self):
        async def check():
            event = asyncio.Event()
            calls = []
            class Child:
                returncode = None
                async def wait(self):
                    await event.wait()
                    return self.returncode
                def terminate(self):
                    calls.append('terminate')
                    self.returncode = 0
                    event.set()
                def kill(self):
                    calls.append('kill')
            await stop_owned_output(Child(), ())
            self.assertEqual(calls, ['terminate'])

        asyncio.run(check())


if __name__ == '__main__':
    unittest.main()

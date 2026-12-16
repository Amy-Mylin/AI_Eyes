"""已保存真实回放结果的合同接缝对照；不连接设备或真实播放器。"""

import asyncio
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / 'guidance_control'))

from control import GuidanceControl
from near_ground import TRIAL_PROFILE
from producer import (CandidateCoordinator, CandidateObstacleRuntime,
                      ObstacleContractPlayer, make_recovery_runtime)


TRACE = HERE.parent / 'results/classroom_live_20261114T065926Z_921f/replay_3000_4900_verified.json'


class FakeOutput:
    def __init__(self):
        self.messages = []

    async def publish(self, rows):
        self.messages.extend(x for x in rows if x.get('type') in ('guidance.event', 'output.cancel'))


class RejectingOutput(FakeOutput):
    async def publish(self, rows):
        if any(x.get('type') == 'guidance.event' for x in rows):
            raise ConnectionError('测试连接中断')
        await super().publish(rows)


class LockedCallbackOutput(FakeOutput):
    def __init__(self, now):
        super().__init__()
        self.now = now
        self.lock = asyncio.Lock()
        self.on_receipt = None
        self.reported = False

    async def publish(self, rows):
        async with self.lock:
            await super().publish(rows)
            event = next((x for x in rows if x.get('type') == 'guidance.event'), None)
            if event is not None and not self.reported:
                self.reported = True
                await self.on_receipt({
                    'schema_version': 'interaction.v0.1', 'type': 'playback.status',
                    'evidence_mode': 'live', 'clock_id': 'box-clock',
                    'producer': {'role': 'interaction', 'instance_id': 'fake-output'},
                    'data': {'source_event_id': event['data']['event_id'],
                             'utterance_id': 'u1', 'segment_index': 0,
                             'priority': 'emergency', 'state': 'started',
                             'occurred_mono_ms': self.now[0] // 1_000_000,
                             'start_basis': 'device_write'}})

    async def close(self):
        async with self.lock:
            await self.on_receipt({
                'type': 'guidance.output_connection', 'clock_id': 'box-clock',
                'producer': {'role': 'main_control', 'instance_id': 'candidate-main'},
                'data': {'connected': False}})


class ProducerTest(unittest.TestCase):
    def setUp(self):
        saved = json.loads(TRACE.read_text(encoding='utf-8'))
        self.rows = [x for x in saved['rows'] if 3187 <= x['seq'] <= 3191]
        self.now = [self.rows[0]['emittedNs']]
        self.source = ObstacleContractPlayer(
            session=saved['session'], producer_id='candidate-main', clock_id='box-clock',
            evidence_mode='replay', clock=lambda: self.now[0])

    def feed_saved_confirmation(self):
        for row in self.rows:
            self.now[0] = row['emittedNs']
            if row['nearGround'] == 'blocked':
                if self.source.active_key is None:
                    self.source.rearm('ground_blocked', 1)
                self.assertTrue(self.source.request('ground_blocked', 1, row['seq'],
                                                    row['observedNs'] + 500_000_000))

    def test_first_real_replay_confirmation_keeps_identity_and_deadline(self):
        self.feed_saved_confirmation()
        messages = list(self.source.queue.queue)
        self.assertEqual([x['data']['sequence'] for x in messages], [3189, 3190, 3191])
        ids = {x['data']['state_id'] for x in messages}
        self.assertEqual(len(ids), 1)
        first = messages[0]
        self.assertEqual(first['data']['observed_mono_ms'], self.rows[2]['observedNs'] // 1_000_000)
        self.assertEqual(first['data']['valid_until_mono_ms'],
                         (self.rows[2]['observedNs'] + 500_000_000) // 1_000_000)
        self.assertEqual(first['data']['navigation']['movement_permission'], False)
        self.assertEqual(first['data']['navigation']['decision'], 'stop')

    def test_real_runtime_uses_only_contract_source(self):
        runtime = make_recovery_runtime(
            sensor=object(), rs=object(), intrinsics={}, scale=.001,
            session=self.source.session, epoch=1, record=lambda _: None,
            ground_profile=dict(TRIAL_PROFILE), source=self.source)
        self.assertIs(runtime.player, self.source)
        self.assertIsNotNone(runtime.ground)
        runtime.close()

    def test_normal_observe_wrapper_withdraws_on_unknown_without_permission(self):
        class SavedDecisionRuntime:
            def __init__(self, source):
                self.source, self.audio_rows = source, []

            def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
                if row['nearGround'] == 'blocked':
                    self.source.request('ground_blocked', 1, seq, observed_ns + 500_000_000)
                return {'nearGround': {'status': row['nearGround']},
                        'movementPermission': False}

            def audio_event(self, row):
                self.audio_rows.append(row)

            def close(self):
                pass

        self.now[0] = self.rows[2]['emittedNs']
        saved = SavedDecisionRuntime(self.source)
        runtime = CandidateObstacleRuntime(saved, self.source, 1)
        runtime.observe(None, None, {'nearGround': 'blocked'}, seq=3189,
                        observed_ns=self.rows[2]['observedNs'], sdk_frame=3189)
        self.assertIsNotNone(self.source.active_key)
        self.now[0] += 66_000_000
        result = runtime.observe(None, None, {'nearGround': 'unknown'}, seq=3190,
                                 observed_ns=self.now[0] - 33_000_000, sdk_frame=3190)
        self.assertFalse(result['movementPermission'])
        self.assertIsNone(self.source.active_key)
        self.assertEqual(len(self.source.withdrawals), 1)
        self.assertEqual(saved.audio_rows[0]['state'], 'cancelled')

    def test_trusted_complete_keeps_same_risk_memory_across_unknown(self):
        class RuntimeStub:
            def __init__(self):
                self.audio_rows = []

            def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
                return {'nearGround': {'status': row['nearGround']},
                        'movementPermission': False}

            def audio_event(self, row):
                self.audio_rows.append(row)

            def close(self):
                pass

        now = [70_000_033_000_000]
        source = ObstacleContractPlayer(session='contract-fixture',
            producer_id='candidate-main', clock_id='box-clock', evidence_mode='live',
            clock=lambda: now[0])
        source.rearm('ground_blocked', 1)
        source.request('ground_blocked', 1, 3605, now[0] - 33_000_000 + 500_000_000)
        stub = RuntimeStub()
        runtime = CandidateObstacleRuntime(stub, source, 1)
        control = GuidanceControl(instance_id='candidate-main')
        output = FakeOutput()
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0],
                                           runtime=runtime)

        async def check():
            with patch('control.time.monotonic_ns', side_effect=lambda: now[0]):
                for role, instance, data in (
                    ('main_control', 'candidate-main',
                     {'scene_state': True, 'guidance_refresh': True}),
                    ('interaction', 'fake-output',
                     {'playback': True, 'guidance_refresh': True,
                      'guidance_single_segment': True})):
                    await coordinator.handle({
                        'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                        'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                        'producer': {'role': role, 'instance_id': instance}, 'data': data})
                control.mode = 'active_local'  # 只核回执绑定，不冒充真人开始。
                control.task_kind = 'local'
                control.task_id = 'fixture-task'
                await coordinator.pump()
                event = next(x for x in output.messages if x['type'] == 'guidance.event')
                receipt = {
                    'schema_version': 'interaction.v0.1', 'type': 'playback.status',
                    'evidence_mode': 'live', 'clock_id': 'box-clock',
                    'producer': {'role': 'interaction', 'instance_id': 'fake-output'},
                    'data': {'source_event_id': event['data']['event_id'],
                             'utterance_id': 'u1', 'segment_index': 0,
                             'priority': 'emergency', 'state': 'completed',
                             'occurred_mono_ms': now[0] // 1_000_000}}
                await coordinator.on_receipt(receipt)
                await coordinator.pump()
                risk_id = event['data']['state_id']
                self.assertIn(risk_id, runtime.completed_risk_ids)
                now[0] += 66_000_000
                runtime.observe(None, None, {'nearGround': 'unknown'}, seq=3665,
                                observed_ns=now[0] - 33_000_000, sdk_frame=3665)
                await coordinator.pump()
                self.assertEqual([x['state'] for x in stub.audio_rows], ['completed'])
                self.assertIsNone(source.active_key)
                # 旧回执在下一段已建立后仍不能污染新段。
                source.rearm('ground_blocked', 1)
                now[0] += 66_000_000
                source.request('ground_blocked', 1, 3757,
                               now[0] - 33_000_000 + 500_000_000)
                await coordinator.on_receipt(receipt)
                await coordinator.pump()
                self.assertEqual([x['state'] for x in stub.audio_rows], ['completed'])

        asyncio.run(check())

    def test_new_confirmed_segment_gets_new_risk_identity(self):
        self.feed_saved_confirmation()
        first = self.source.queue.queue[0]['data']['state_id']
        self.assertTrue(self.source.cancel('连续新帧确认凸起已离开'))
        self.assertTrue(self.source.rearm('ground_blocked', 1))
        self.now[0] += 100_000_000
        self.assertTrue(self.source.request('ground_blocked', 1, 5000,
                                            self.now[0] + 500_000_000))
        self.assertNotEqual(self.source.queue.queue[-1]['data']['state_id'], first)

    def test_control_generates_one_event_then_pause_cancels_it(self):
        # 此段使用构造时钟核协议接线，不将旧回放伪装成当前 live 观测。
        self.now[0] = 10_000_033_000_000
        self.source = ObstacleContractPlayer(
            session='contract-fixture', producer_id='candidate-main', clock_id='box-clock',
            evidence_mode='live', clock=lambda: self.now[0])
        self.source.rearm('ground_blocked', 1)
        observed_ns = self.now[0] - 33_000_000
        self.source.request('ground_blocked', 1, 3189, observed_ns + 500_000_000)
        self.now[0] += 66_000_000
        self.source.request('ground_blocked', 1, 3190, observed_ns + 66_000_000 + 500_000_000)
        control = GuidanceControl(instance_id='candidate-main')
        output = FakeOutput()
        coordinator = CandidateCoordinator(self.source, control, output, clock=lambda: self.now[0])

        async def check():
            with patch('control.time.monotonic_ns', side_effect=lambda: self.now[0]):
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                    'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                    'producer': {'role': 'main_control', 'instance_id': 'candidate-main'},
                    'data': {'scene_state': True}})
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                    'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                    'producer': {'role': 'interaction', 'instance_id': 'fake-output'},
                    'data': {'playback': True, 'guidance_single_segment': False}})
                # 测试只预置控制器任务状态；不冒充真人发出开始指令。
                control.mode = 'active_local'
                control.task_kind = 'local'
                control.task_id = 'fixture-task'
                await coordinator.pump()
                events = [x for x in output.messages if x['type'] == 'guidance.event']
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]['data']['priority'], 'emergency')
                self.assertEqual(events[0]['data']['interrupt_policy'], 'preempt_ordinary')
                self.assertEqual(events[0]['data']['valid_until_mono_ms'],
                                 (observed_ns + 500_000_000) // 1_000_000)
                event_id = events[0]['data']['event_id']
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                    'message_id': 'pause-message', 'request_id': 'pause-request',
                    'session_id': 'fixture-task', 'deadline_mono_ms': self.now[0] // 1_000_000 + 100,
                    'clock_id': 'box-clock', 'evidence_mode': 'live',
                    'producer': {'role': 'interaction', 'instance_id': 'fake-output'},
                    'data': {'action': 'pause_guidance', 'utterance_id': 'button-1',
                             'source_kind': 'button', 'user_confirmed': True}})
                cancels = [x for x in output.messages if x['type'] == 'output.cancel']
                self.assertEqual(len(cancels), 1)
                self.assertEqual(cancels[0]['data']['target_event_id'], event_id)
                self.assertEqual(control.mode, 'paused')
                self.assertTrue(self.source.closed)

        asyncio.run(check())

    def test_negotiated_continuous_saved_risk_frames_refresh_same_event(self):
        now = [60_000_033_000_000]
        source = ObstacleContractPlayer(session='contract-fixture',
            producer_id='candidate-main', clock_id='box-clock', evidence_mode='live',
            clock=lambda: now[0])
        source.rearm('ground_blocked', 1)
        for seq in (3189, 3190, 3191):
            observed = now[0] - 33_000_000
            self.assertTrue(source.request('ground_blocked', 1, seq, observed + 500_000_000))
            now[0] += 66_000_000
        control = GuidanceControl(instance_id='candidate-main')
        output = FakeOutput()
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])

        async def check():
            with patch('control.time.monotonic_ns', side_effect=lambda: now[0]):
                for role, instance, data in (
                    ('main_control', 'candidate-main',
                     {'scene_state': True, 'guidance_refresh': True}),
                    ('interaction', 'fake-output',
                     {'playback': True, 'guidance_refresh': True})):
                    await coordinator.handle({
                        'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                        'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                        'producer': {'role': role, 'instance_id': instance}, 'data': data})
                control.mode = 'active_local'  # 仅验证双方协商后的合同消息。
                control.task_kind = 'local'
                control.task_id = 'fixture-task'
                await coordinator.pump()
                events = [x for x in output.messages if x['type'] == 'guidance.event']
                self.assertEqual(len(events), 3)
                self.assertEqual(len({x['data']['event_id'] for x in events}), 1)
                self.assertEqual([x['data'].get('refresh') for x in events], [None, True, True])
                self.assertEqual(control.danger_delivery['attempts'], 1)
                self.assertEqual([x['data']['state_id'] for x in events],
                                 [events[0]['data']['state_id']] * 3)

        asyncio.run(check())

    def test_queued_risk_is_discarded_after_pause_or_end(self):
        async def check(mode):
            now = [30_000_033_000_000]
            source = ObstacleContractPlayer(session='contract-fixture',
                producer_id='candidate-main', clock_id='box-clock', evidence_mode='live',
                clock=lambda: now[0])
            source.rearm('ground_blocked', 1)
            source.request('ground_blocked', 1, 3189, now[0] - 33_000_000 + 500_000_000)
            control = GuidanceControl(instance_id='candidate-main')
            control.mode = mode
            coordinator = CandidateCoordinator(source, control, FakeOutput(), clock=lambda: now[0])
            with patch('control.time.monotonic_ns', side_effect=lambda: now[0]):
                await coordinator.pump()
            self.assertFalse([x for x in coordinator.outputs if x['type'] == 'guidance.event'])

        for mode in ('paused', 'idle'):
            with self.subTest(mode=mode):
                asyncio.run(check(mode))

    def test_full_observation_queue_cannot_drop_exact_risk_withdrawal(self):
        now = [40_000_033_000_000]
        source = ObstacleContractPlayer(session='contract-fixture',
            producer_id='candidate-main', clock_id='box-clock', evidence_mode='live',
            max_pending=1, clock=lambda: now[0])
        source.rearm('ground_blocked', 1)
        source.request('ground_blocked', 1, 3189, now[0] - 33_000_000 + 500_000_000)
        control = GuidanceControl(instance_id='candidate-main')
        output = FakeOutput()
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])

        async def check():
            with patch('control.time.monotonic_ns', side_effect=lambda: now[0]):
                for role, instance, data in (
                    ('main_control', 'candidate-main', {'scene_state': True}),
                    ('interaction', 'fake-output', {'playback': True})):
                    await coordinator.handle({
                        'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                        'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                        'producer': {'role': role, 'instance_id': instance}, 'data': data})
                control.mode = 'active_local'  # 仅测试撤销接线。
                control.task_kind = 'local'
                control.task_id = 'fixture-task'
                await coordinator.pump()
                event = next(x for x in output.messages if x['type'] == 'guidance.event')
                now[0] += 66_000_000
                self.assertTrue(source.request('ground_blocked', 1, 3190,
                    now[0] - 33_000_000 + 500_000_000))
                self.assertTrue(source.queue.full())
                self.assertTrue(source.cancel('连续新帧确认凸起已离开'))
                self.assertEqual(source.dropped, 0)
                await coordinator.pump()
                cancels = [x for x in output.messages if x['type'] == 'output.cancel']
                self.assertEqual(len(cancels), 1)
                self.assertEqual(cancels[0]['data']['target_event_id'], event['data']['event_id'])
                self.assertEqual(len([x for x in output.messages if x['type'] == 'guidance.event']), 1)
                self.assertEqual(control.output_stop, 'unknown')
                self.assertTrue(control.fail_safe_sent)

        asyncio.run(check())

    def test_receive_and_close_callbacks_do_not_reenter_publish_lock(self):
        now = [50_000_033_000_000]
        source = ObstacleContractPlayer(session='contract-fixture',
            producer_id='candidate-main', clock_id='box-clock', evidence_mode='live',
            clock=lambda: now[0])
        source.rearm('ground_blocked', 1)
        source.request('ground_blocked', 1, 3189, now[0] - 33_000_000 + 500_000_000)
        control = GuidanceControl(instance_id='candidate-main')
        output = LockedCallbackOutput(now)
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])
        output.on_receipt = coordinator.on_receipt

        async def check():
            with patch('control.time.monotonic_ns', side_effect=lambda: now[0]):
                for role, instance, data in (
                    ('main_control', 'candidate-main', {'scene_state': True}),
                    ('interaction', 'fake-output', {'playback': True})):
                    await coordinator.handle({
                        'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                        'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                        'producer': {'role': role, 'instance_id': instance}, 'data': data})
                control.mode = 'active_local'  # 协议夹具。
                control.task_kind = 'local'
                control.task_id = 'fixture-task'
                await asyncio.wait_for(coordinator.pump(), .5)
                self.assertTrue(any(v['state'] == 'started' for v in control.playback.values()))
                await asyncio.wait_for(output.close(), .5)
                await asyncio.wait_for(coordinator.pump(), .5)
                self.assertTrue(source.closed)
                self.assertFalse(control.output_connected)

        asyncio.run(check())

    def test_end_and_output_disconnect_revoke_without_claiming_stop(self):
        async def check(kind):
            now = [12_000_033_000_000]
            source = ObstacleContractPlayer(
                session='contract-fixture', producer_id='candidate-main', clock_id='box-clock',
                evidence_mode='live', clock=lambda: now[0])
            source.rearm('ground_blocked', 1)
            source.request('ground_blocked', 1, 3189, now[0] - 33_000_000 + 500_000_000)
            control = GuidanceControl(instance_id='candidate-main')
            output = FakeOutput()
            coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])
            with patch('control.time.monotonic_ns', side_effect=lambda: now[0]):
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                    'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                    'producer': {'role': 'main_control', 'instance_id': 'candidate-main'},
                    'data': {'scene_state': True}})
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                    'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                    'producer': {'role': 'interaction', 'instance_id': 'fake-output'},
                    'data': {'playback': True}})
                control.mode = 'active_local'  # 仅测试控制器接线，不模拟真人启动。
                control.task_kind = 'local'
                control.task_id = 'fixture-task'
                await coordinator.pump()
                event = next(x for x in output.messages if x['type'] == 'guidance.event')
                if kind == 'end':
                    await coordinator.handle({
                        'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                        'message_id': 'end-message', 'request_id': 'end-request',
                        'session_id': 'fixture-task',
                        'deadline_mono_ms': now[0] // 1_000_000 + 100,
                        'clock_id': 'box-clock', 'evidence_mode': 'live',
                        'producer': {'role': 'interaction', 'instance_id': 'fake-output'},
                        'data': {'action': 'end_guidance', 'utterance_id': 'button-end',
                                 'source_kind': 'button', 'user_confirmed': True}})
                    self.assertEqual(control.mode, 'idle')
                    cancel = next(x for x in output.messages if x['type'] == 'output.cancel')
                    self.assertEqual(cancel['data']['target_event_id'], event['data']['event_id'])
                else:
                    await coordinator.on_receipt({
                        'type': 'guidance.output_connection', 'clock_id': 'box-clock',
                        'producer': {'role': 'main_control', 'instance_id': 'candidate-main'},
                        'data': {'connected': False}})
                    await coordinator.pump()
                    self.assertFalse(control.output_connected)
                    self.assertEqual(control.output_stop, 'unknown')
                    self.assertTrue(any(x['type'] == 'output.cancel' for x in coordinator.outputs))
                    self.assertFalse(any(x['type'] == 'output.cancel' for x in output.messages))
                self.assertTrue(source.closed)
                self.assertFalse(source.request('ground_blocked', 1, 3190,
                                                now[0] + 500_000_000))

        for kind in ('end', 'disconnect'):
            with self.subTest(kind=kind):
                asyncio.run(check(kind))

    def test_publish_failure_closes_source_and_preserves_unknown_stop(self):
        self.now[0] = 20_000_033_000_000
        source = ObstacleContractPlayer(
            session='contract-fixture', producer_id='candidate-main', clock_id='box-clock',
            evidence_mode='live', clock=lambda: self.now[0])
        source.rearm('ground_blocked', 1)
        source.request('ground_blocked', 1, 3189,
                       self.now[0] - 33_000_000 + 500_000_000)
        control = GuidanceControl(instance_id='candidate-main')
        coordinator = CandidateCoordinator(source, control, RejectingOutput(),
                                           clock=lambda: self.now[0])

        async def check():
            with patch('control.time.monotonic_ns', side_effect=lambda: self.now[0]):
                for role, instance, data in (
                    ('main_control', 'candidate-main', {'scene_state': True}),
                    ('interaction', 'fake-output', {'playback': True})):
                    await coordinator.handle({
                        'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                        'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'box-clock',
                        'producer': {'role': role, 'instance_id': instance}, 'data': data})
                control.mode = 'active_local'  # 协议夹具，不代表真人启动。
                control.task_kind = 'local'
                control.task_id = 'fixture-task'
                await coordinator.pump()
            self.assertTrue(source.closed)
            self.assertFalse(control.output_connected)
            self.assertEqual(control.output_stop, 'unknown')
            self.assertEqual(list(coordinator.delivery_errors), ['测试连接中断'])

        asyncio.run(check())

    def test_synthetic_fixture_disconnect_and_publish_failure_have_clock(self):
        async def check(reject):
            now = [80_000_033_000_000]
            source = ObstacleContractPlayer(session='fixture-session',
                producer_id='fixture-source', clock_id='fixture-clock',
                evidence_mode='synthetic', clock=lambda: now[0])
            control = GuidanceControl(instance_id='fixture-source', fixture_mode=True)
            output = RejectingOutput() if reject else FakeOutput()
            coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])
            for role, instance, data in (
                ('test_fixture', 'fixture-source', {'scene_state': True}),
                ('interaction', 'fixture-output', {'playback': True})):
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                    'status': 'ok', 'evidence_mode': 'synthetic',
                    'timestamp_mono_ms': now[0] // 1_000_000,
                    'clock_id': 'fixture-clock',
                    'producer': {'role': role, 'instance_id': instance}, 'data': data})
            started = await coordinator.handle({
                'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                'message_id': 'fixture-start', 'request_id': 'fixture-start',
                'session_id': 'fixture-session',
                'timestamp_mono_ms': now[0] // 1_000_000,
                'deadline_mono_ms': now[0] // 1_000_000 + 100,
                'clock_id': 'fixture-clock', 'evidence_mode': 'synthetic',
                'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
                'data': {'action': 'start_guidance', 'utterance_id': 'fixture-u',
                         'source_kind': 'synthetic_fixture', 'final_transcript': '开始引导',
                         'asr_stage': 'final', 'user_confirmed': True,
                         'target_ref': {'kind': 'local'}}})
            self.assertTrue(next(x for x in started if x['type'] == 'control.result')['data']['accepted'])
            source.rearm('ground_blocked', 1)
            source.request('ground_blocked', 1, 3189,
                           now[0] - 33_000_000 + 500_000_000)
            await coordinator.pump()
            if reject:
                self.assertEqual(list(coordinator.delivery_errors), ['测试连接中断'])
            else:
                await coordinator.on_receipt({
                    'type': 'guidance.output_connection', 'clock_id': 'fixture-clock',
                    'producer': {'role': 'test_fixture', 'instance_id': 'fixture-source'},
                    'data': {'connected': False}})
                await coordinator.pump()
            self.assertTrue(source.closed)
            self.assertFalse(control.output_connected)

        for reject in (False, True):
            with self.subTest(reject=reject):
                asyncio.run(check(reject))

    def test_receipt_burst_cannot_starve_withdrawal(self):
        class StubControl:
            mode = 'active_local'

            def handle(self, message):
                return []

            def withdraw_observed_risk(self, risk_id, now):
                return []

        now = [90_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])
        source.rearm('ground_blocked', 1)
        source.request('ground_blocked', 1, 3189, now[0] - 33_000_000 + 500_000_000)
        source.cancel('本帧未知')
        coordinator = CandidateCoordinator(source, StubControl(), FakeOutput(),
                                           clock=lambda: now[0])
        for _ in range(20):
            coordinator.receipts.append({'type': 'guidance.status.get'})
        asyncio.run(coordinator.pump(limit=9))
        self.assertEqual(len(coordinator.withdrawals), 1)
        self.assertEqual(len(coordinator.receipts), 12)
        for limit in (1, 2, 4, 8):
            with self.subTest(limit=limit):
                other = ObstacleContractPlayer(session='fixture-session',
                    producer_id='fixture-source', clock_id='fixture-clock',
                    evidence_mode='synthetic', clock=lambda: now[0])
                other.rearm('ground_blocked', 1)
                other.request('ground_blocked', 1, 3189,
                              now[0] - 33_000_000 + 500_000_000)
                other.cancel('本帧未知')
                bounded = CandidateCoordinator(other, StubControl(), FakeOutput(),
                                               clock=lambda: now[0])
                for _ in range(20):
                    bounded.receipts.append({'type': 'guidance.status.get'})
                asyncio.run(bounded.pump(limit=limit))
                self.assertEqual(len(bounded.withdrawals), 1)

    def test_pause_resume_rebuilds_epoch_source_and_rejects_old_frame(self):
        now = [100_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])
        control = GuidanceControl(instance_id='fixture-source', fixture_mode=True)
        output = FakeOutput()
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])

        def intent(action, stamp):
            return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                'message_id': f'fixture-{action}', 'request_id': f'fixture-{action}',
                'session_id': 'fixture-session', 'timestamp_mono_ms': stamp,
                'deadline_mono_ms': stamp + 100, 'clock_id': 'fixture-clock',
                'evidence_mode': 'synthetic',
                'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
                'data': {'action': action, 'utterance_id': f'fixture-{action}',
                         'source_kind': 'synthetic_fixture', 'asr_stage': 'final',
                         'final_transcript': {'start_guidance': '开始引导',
                                              'pause_guidance': '暂停',
                                              'resume_guidance': '继续'}[action],
                         'user_confirmed': True, 'target_ref': {'kind': 'local'}}}

        async def check():
            stamp = now[0] // 1_000_000
            for role, instance, data in (
                ('test_fixture', 'fixture-source', {'scene_state': True}),
                ('interaction', 'fixture-output', {'playback': True})):
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                    'status': 'ok', 'evidence_mode': 'synthetic',
                    'timestamp_mono_ms': stamp, 'clock_id': 'fixture-clock',
                    'producer': {'role': role, 'instance_id': instance}, 'data': data})
            await coordinator.handle(intent('start_guidance', stamp))
            source.rearm('ground_blocked', 1)
            source.request('ground_blocked', 1, 1, now[0] - 33_000_000 + 500_000_000)
            old_scene = dict(source.queue.queue[-1])
            await coordinator.pump()
            old_event = next(x for x in output.messages if x['type'] == 'guidance.event')
            now[0] += 66_000_000
            paused = await coordinator.handle(intent('pause_guidance', now[0] // 1_000_000))
            cancel = next(x for x in paused if x['type'] == 'output.cancel')
            self.assertTrue(source.closed)
            self.assertFalse(source.request('ground_blocked', 1, 2, now[0] + 500_000_000))
            now[0] += 33_000_000
            await coordinator.handle({
                'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
                'status': 'ok', 'evidence_mode': 'synthetic',
                'timestamp_mono_ms': now[0] // 1_000_000,
                'clock_id': 'fixture-clock', 'request_id': cancel['request_id'],
                'reply_to': cancel['message_id'],
                'producer': {'role': 'interaction', 'instance_id': 'fixture-output'},
                'data': {'target_event_id': old_event['data']['event_id'],
                         'device_stopped': True, 'queue_cleared': True,
                         'background_compute_exited': False}})
            now[0] += 33_000_000
            resumed = await coordinator.resume_local_observation(
                intent('resume_guidance', now[0] // 1_000_000), epoch=2,
                sensor=object(), rs=object(), intrinsics={}, scale=.001,
                record=lambda _: None, ground_profile=dict(TRIAL_PROFILE))
            self.assertTrue(next(x for x in resumed if x['type'] == 'control.result')['data']['accepted'])
            self.assertIsNot(coordinator.source, source)
            self.assertEqual(coordinator.source.epoch, 2)
            self.assertEqual(control.mode, 'active_local')
            self.assertTrue(control.local_observing)
            before = len([x for x in output.messages if x['type'] == 'guidance.event'
                          and x['data']['priority'] == 'emergency'])
            await coordinator.handle(old_scene)
            self.assertEqual(len([x for x in output.messages if x['type'] == 'guidance.event'
                                  and x['data']['priority'] == 'emergency']), before)
            new_source = coordinator.source
            self.assertTrue(new_source.rearm('ground_blocked', 2))
            now[0] += 66_000_000
            self.assertTrue(new_source.request('ground_blocked', 2, 1,
                                               now[0] - 33_000_000 + 500_000_000))
            await coordinator.pump()
            events = [x for x in output.messages if x['type'] == 'guidance.event'
                      and x['data']['priority'] == 'emergency']
            self.assertEqual(len(events), 2)
            self.assertNotEqual(events[0]['data']['event_id'], events[1]['data']['event_id'])
            self.assertGreater(control.evidence_sequence, old_scene['data']['sequence'])

        asyncio.run(check())

    def test_saved_occlusion_requests_short_stop_and_held_keeps_original_deadline(self):
        event_file = HERE.parent / 'results/classroom_live_20261114T065926Z_921f/events.jsonl'
        wanted = set(range(5329, 5340))
        saved = {}
        with event_file.open(encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                if row.get('kind') == 'observation' and row.get('seq') in wanted:
                    saved[row['seq']] = row

        class ObservedRiskStub:
            def __init__(self, source):
                self.source = source

            def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
                if row['state'] == 'blocked':
                    reason = (row.get('gap_evidence') or {}).get('reason')
                    if reason == 'occlusion':
                        self.source.request('blocked', 1, seq, observed_ns + 500_000_000)
                    elif reason == 'held':
                        self.source.cancel('风险保持，撤普通描述', reset_segment=True)
                return {'nearGround': {'status': 'unknown'}, 'stopRequired': True,
                        'footSpaceConfirmed': False}

            def audio_event(self, row):
                pass

            def close(self):
                pass

        now = [saved[5329]['emittedNs']]
        source = ObstacleContractPlayer(session='classroom_live_20261114T065926Z_921f',
            producer_id='fixture-source', clock_id='fixture-clock', evidence_mode='replay',
            clock=lambda: now[0])
        runtime = CandidateObstacleRuntime(ObservedRiskStub(source), source, 1)
        for seq in range(5329, 5339):
            old = saved[seq]
            now[0] = old['emittedNs']
            runtime.observe(None, None, {'state': old['state'],
                'gap_evidence': old.get('gapEvidence')}, seq=seq,
                observed_ns=old['observedNs'], sdk_frame=old['original']['depthFrame'])
            if seq == 5329:
                self.assertIsNone(source.active_key)
            if seq == 5337:
                last_true_deadline = source.active_key[3]
                risk_id = source._risk_id
                self.assertTrue(runtime.mark_started(risk_id, 1, seq))
            if seq == 5338:
                self.assertIsNotNone(source.active_key)
                self.assertEqual(source.active_key[3], last_true_deadline)
                self.assertEqual(source._risk_id, risk_id)
        messages = list(source.queue.queue)
        self.assertEqual([x['data']['sequence'] for x in messages],
                         list(range(5330, 5338)))
        self.assertEqual({x['data']['navigation']['speech_fact'] for x in messages},
                         {'停！'})
        self.assertFalse(source.withdrawals)
        old = saved[5339]
        now[0] = max(old['emittedNs'], last_true_deadline)
        runtime.observe(None, None, {'state': old['state'],
            'gap_evidence': old.get('gapEvidence')}, seq=5339,
            observed_ns=old['observedNs'], sdk_frame=old['original']['depthFrame'])
        self.assertIsNone(source.active_key)
        self.assertEqual(len(source.withdrawals), 1)

    def test_independent_source_rejects_wrong_frame_and_ng_unknown_does_not_cancel_it(self):
        now = [110_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])
        row = {'state': 'blocked', 'gap_evidence':
               {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:10'}}
        self.assertFalse(source.request('blocked', 1, 10, now[0] - 33_000_000 + 500_000_000))
        source.bind_frame(row, 1, 10, now[0] - 33_000_000)
        self.assertFalse(source.request('blocked', 1, 11, now[0] - 33_000_000 + 500_000_000))
        self.assertTrue(source.request('blocked', 1, 10, now[0] - 33_000_000 + 500_000_000))
        source.clear_frame()

        class Stub:
            def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
                return {'nearGround': {'status': 'unknown'}}

            def audio_event(self, row):
                pass

            def close(self):
                pass

        runtime = CandidateObstacleRuntime(Stub(), source, 1)
        now[0] += 66_000_000
        runtime.observe(None, None, {'state': 'blocked', 'gap_evidence':
            {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:11'}},
            seq=11, observed_ns=now[0] - 33_000_000, sdk_frame=11)
        self.assertIsNotNone(source.active_key)
        self.assertEqual(source.active_key[0], 'blocked')

    def test_ground_and_independent_risks_share_one_active_source(self):
        now = [120_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])
        source.rearm('ground_blocked', 1)
        self.assertTrue(source.request('ground_blocked', 1, 1,
                                       now[0] - 33_000_000 + 500_000_000))
        ground_id = source._risk_id
        now[0] += 66_000_000
        row = {'state': 'blocked', 'gap_evidence':
               {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:2'}}
        source.bind_frame(row, 1, 2, now[0] - 33_000_000)
        self.assertTrue(source.request('blocked', 1, 2,
                                       now[0] - 33_000_000 + 500_000_000))
        source.clear_frame()
        self.assertEqual(source.active_key[0], 'blocked')
        self.assertNotEqual(source._risk_id, ground_id)
        self.assertEqual(len(source.withdrawals), 1)
        self.assertEqual(source.withdrawals[0]['risk_id'], ground_id)
        independent_id = source._risk_id
        now[0] += 66_000_000
        self.assertTrue(source.request('ground_blocked', 1, 3,
                                       now[0] - 33_000_000 + 500_000_000))
        self.assertEqual(source.active_key[0], 'ground_blocked')
        self.assertEqual(len(source.withdrawals), 2)
        self.assertEqual(source.withdrawals[-1]['risk_id'], independent_id)

    def test_narrow_requires_current_confirmed_source(self):
        now = [130_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])
        row = {'state': 'blocked', 'gap_evidence':
               {'reason': 'narrow', 'sourceRef': 'fixture-session:epoch1:21'}}
        source.bind_frame(row, 1, 21, now[0] - 33_000_000)
        self.assertTrue(source.request('narrow', 1, 21,
                                       now[0] - 33_000_000 + 500_000_000))
        event = source.queue.queue[-1]
        self.assertIn(':narrow:', event['data']['risk_segment_id'])
        self.assertEqual(event['data']['navigation']['speech_fact'], '停！')
        source.clear_frame()
        now[0] += 66_000_000
        row = {'state': 'unknown', 'gap_evidence':
               {'reason': 'narrow', 'sourceRef': 'fixture-session:epoch1:22'}}
        source.bind_frame(row, 1, 22, now[0] - 33_000_000)
        self.assertFalse(source.request('narrow', 1, 22,
                                        now[0] - 33_000_000 + 500_000_000))

    def test_completed_independent_stop_survives_unknown_until_five_clear_frames(self):
        now = [140_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])

        class Stub:
            def __init__(self):
                self.audio_rows = []

            def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
                return {'nearGround': {'status': 'unknown'},
                        'viewStability': {'moving': False}}

            def audio_event(self, row):
                self.audio_rows.append(row)

            def close(self):
                pass

        stub = Stub()
        runtime = CandidateObstacleRuntime(stub, source, 1)
        def clear_row(seq, observed_ns):
            ref = f'fixture-session:epoch1:{seq}'
            return {'state': 'candidate',
                'candidate': {'kind': 'image_gap_observation', 'source_ref': ref,
                              'frame': seq, 'observed_ns': observed_ns,
                              'valid_until_ns': observed_ns + 500_000_000},
                'gap_evidence': {'reason': 'observing', 'sourceRef': ref,
                                 'baselinePx': 130.0, 'currentPx': 130.0},
                'metrics': {'new_near_fraction': .001,
                            'reference_return_fraction': .9}}
        first = {'state': 'blocked', 'gap_evidence':
                 {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:1'}}
        source.bind_frame(first, 1, 1, now[0] - 33_000_000)
        self.assertTrue(source.request('blocked', 1, 1,
                                       now[0] - 33_000_000 + 500_000_000))
        risk_id = source._risk_id
        source.clear_frame()
        self.assertTrue(runtime.mark_completed(risk_id, 1, 1))
        now[0] += 66_000_000
        runtime.observe(None, None, {'state': 'unknown', 'gap_evidence': None},
                        seq=2, observed_ns=now[0] - 33_000_000, sdk_frame=2)
        self.assertEqual(stub.audio_rows[0]['state'], 'completed')
        self.assertIsNone(source.active_key)
        for seq in range(3, 7):
            now[0] += 66_000_000
            runtime.observe(None, None, clear_row(seq, now[0] - 33_000_000),
                            seq=seq, observed_ns=now[0] - 33_000_000, sdk_frame=seq)
        self.assertIn('blocked', source.completed_independent)
        now[0] += 66_000_000
        blocked = {'state': 'blocked', 'gap_evidence':
                   {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:7'}}
        source.bind_frame(blocked, 1, 7, now[0] - 33_000_000)
        self.assertFalse(source.request('blocked', 1, 7,
                                        now[0] - 33_000_000 + 500_000_000))
        source.clear_frame()
        now[0] += 66_000_000
        runtime.observe(None, None, clear_row(8, now[0] - 33_000_000),
                        seq=8, observed_ns=now[0] - 33_000_000, sdk_frame=8)
        self.assertIn('blocked', source.completed_independent)
        for seq in range(9, 14):
            now[0] += 66_000_000
            runtime.observe(None, None, clear_row(seq, now[0] - 33_000_000),
                            seq=seq, observed_ns=now[0] - 33_000_000, sdk_frame=seq)
        self.assertNotIn('blocked', source.completed_independent)
        now[0] += 66_000_000
        blocked['gap_evidence']['sourceRef'] = 'fixture-session:epoch1:14'
        source.bind_frame(blocked, 1, 14, now[0] - 33_000_000)
        self.assertTrue(source.request('blocked', 1, 14,
                                       now[0] - 33_000_000 + 500_000_000))
        self.assertNotEqual(source._risk_id, risk_id)

    def test_held_before_started_revokes_queued_independent_stop(self):
        now = [150_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])
        first = {'state': 'blocked', 'gap_evidence':
                 {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:1'}}
        source.bind_frame(first, 1, 1, now[0] - 33_000_000)
        self.assertTrue(source.request('blocked', 1, 1,
                                       now[0] - 33_000_000 + 500_000_000))
        source.clear_frame()
        now[0] += 66_000_000
        held = {'state': 'blocked', 'gap_evidence':
                {'reason': 'held', 'sourceRef': 'fixture-session:epoch1:2'}}
        source.bind_frame(held, 1, 2, now[0] - 33_000_000)
        self.assertTrue(source.cancel('风险保持，撤普通描述', reset_segment=True))
        self.assertIsNone(source.active_key)
        self.assertEqual(len(source.withdrawals), 1)

    def test_matched_started_allows_only_deadline_bounded_held_tail(self):
        class Stub:
            def audio_event(self, row):
                pass

            def close(self):
                pass

        now = [160_000_033_000_000]
        source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='synthetic', clock=lambda: now[0])
        control = GuidanceControl(instance_id='fixture-source', fixture_mode=True)
        output = FakeOutput()
        runtime = CandidateObstacleRuntime(Stub(), source, 1)
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0],
                                           runtime=runtime)

        async def check():
            stamp = now[0] // 1_000_000
            for role, instance, data in (
                ('test_fixture', 'fixture-source', {'scene_state': True}),
                ('interaction', 'fixture-output', {'playback': True})):
                await coordinator.handle({
                    'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                    'status': 'ok', 'evidence_mode': 'synthetic',
                    'timestamp_mono_ms': stamp, 'clock_id': 'fixture-clock',
                    'producer': {'role': role, 'instance_id': instance}, 'data': data})
            control.mode = 'active_local'  # 仅聚焦真实回执身份与尾播边界。
            control.task_kind = 'local'
            control.task_id = 'fixture-task'
            row = {'state': 'blocked', 'gap_evidence':
                   {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:1'}}
            source.bind_frame(row, 1, 1, now[0] - 33_000_000)
            source.request('blocked', 1, 1, now[0] - 33_000_000 + 500_000_000)
            source.clear_frame()
            await coordinator.pump()
            event = next(x for x in output.messages if x['type'] == 'guidance.event')
            await coordinator.on_receipt({
                'schema_version': 'interaction.v0.1', 'type': 'playback.status',
                'evidence_mode': 'synthetic', 'clock_id': 'fixture-clock',
                'timestamp_mono_ms': stamp + 10,
                'producer': {'role': 'interaction', 'instance_id': 'fixture-output'},
                'data': {'source_event_id': event['data']['event_id'],
                         'utterance_id': 'u1', 'segment_index': 0,
                         'priority': 'emergency', 'state': 'started',
                         'occurred_mono_ms': stamp + 10,
                         'start_basis': 'device_write'}})
            now[0] += 10_000_000
            await coordinator.pump()
            self.assertIn(event['data']['state_id'], source.started_independent_ids)
            now[0] += 66_000_000
            held = {'state': 'blocked', 'gap_evidence':
                    {'reason': 'held', 'sourceRef': 'fixture-session:epoch1:2'}}
            source.bind_frame(held, 1, 2, now[0] - 33_000_000)
            self.assertFalse(source.cancel('风险保持，撤普通描述', reset_segment=True))
            self.assertIsNotNone(source.active_key)
            source.clear_frame()
            now[0] = source.active_key[3]
            source.bind_frame(held, 1, 2, now[0] - 33_000_000)
            self.assertTrue(source.cancel('风险保持，撤普通描述', reset_segment=True))
            self.assertIsNone(source.active_key)

        asyncio.run(check())

    def test_started_short_action_tails_unknown_but_clear_and_manual_stop_cut_it(self):
        class Stub:
            def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
                return {'nearGround': {'status': 'unknown'},
                        'viewStability': {'changed': row.get('view_changed', False),
                                          'moving': False}}

            def audio_event(self, row):
                pass

            def close(self):
                pass

        now = [170_000_033_000_000]

        def active_source():
            source = ObstacleContractPlayer(session='fixture-session',
                producer_id='fixture-source', clock_id='fixture-clock',
                evidence_mode='synthetic', clock=lambda: now[0])
            row = {'state': 'blocked', 'gap_evidence':
                   {'reason': 'occlusion', 'sourceRef': 'fixture-session:epoch1:1'}}
            source.bind_frame(row, 1, 1, now[0] - 33_000_000)
            self.assertTrue(source.request('blocked', 1, 1,
                                           now[0] - 33_000_000 + 500_000_000))
            source.clear_frame()
            runtime = CandidateObstacleRuntime(Stub(), source, 1)
            self.assertTrue(runtime.mark_started(source._risk_id, 1, 1))
            return source, runtime

        source, runtime = active_source()
        original_deadline = source.active_key[3]
        now[0] += 100_000_000
        runtime.observe(None, None, {'state': 'unknown', 'gap_evidence': None,
                                    'view_changed': True}, seq=2,
                        observed_ns=now[0] - 33_000_000, sdk_frame=2)
        self.assertIsNotNone(source.active_key)
        self.assertTrue(source.tail_only)
        self.assertEqual(source.active_key[3], original_deadline)
        self.assertEqual(len(source.queue.queue), 1)
        now[0] = original_deadline
        runtime.observe(None, None, {'state': 'unknown', 'gap_evidence': None},
                        seq=3, observed_ns=now[0] - 33_000_000, sdk_frame=3)
        self.assertIsNone(source.active_key)

        now[0] += 100_000_000
        source, runtime = active_source()
        now[0] += 100_000_000
        runtime.observe(None, None, {'state': 'clear', 'gap_evidence': None},
                        seq=2, observed_ns=now[0] - 33_000_000, sdk_frame=2)
        self.assertIsNone(source.active_key)

        now[0] += 100_000_000
        source, runtime = active_source()
        now[0] += 100_000_000
        source.close()
        self.assertIsNone(source.active_key)
        self.assertTrue(source.closed)

    def test_saved_current_gap_candidate_only_unlocks_when_fresh_and_continuous(self):
        event_file = HERE.parent / 'results/classroom_live_20261114T065926Z_921f/events.jsonl'
        saved = {}
        with event_file.open(encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                if row.get('kind') == 'observation' and row.get('seq') in (5355, 5356):
                    saved[row['seq']] = row

        class Stub:
            def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
                return {'nearGround': {'status': 'unknown'},
                        'viewStability': {'moving': False, 'changed': False}}

            def audio_event(self, row):
                pass

            def close(self):
                pass

        now = [saved[5355]['emittedNs']]
        source = ObstacleContractPlayer(session='classroom_live_20261114T065926Z_921f',
            producer_id='fixture-source', clock_id='fixture-clock',
            evidence_mode='replay', clock=lambda: now[0])
        runtime = CandidateObstacleRuntime(Stub(), source, 1)

        def prior(old):
            return {'state': old['state'], 'candidate': old['candidate'],
                    'gap_evidence': old['gapEvidence'], 'metrics': old['metrics']}

        old = saved[5355]
        self.assertTrue(runtime._current_gap_recovered(prior(old), 5355, old['observedNs']))
        wrong = prior(old)
        wrong['candidate'] = {**wrong['candidate'], 'observed_ns': old['observedNs'] - 1}
        self.assertFalse(runtime._current_gap_recovered(wrong, 5355, old['observedNs']))
        now[0] = old['observedNs'] - 1
        self.assertFalse(runtime._current_gap_recovered(prior(old), 5355, old['observedNs']))
        now[0] = old['emittedNs']
        runtime.observe(None, None, prior(old), seq=5355,
                        observed_ns=old['observedNs'], sdk_frame=5355)
        self.assertEqual(runtime.independent_clear_streak, 1)
        next_old = saved[5356]
        now[0] = next_old['emittedNs']
        runtime.observe(None, None, prior(next_old), seq=5356,
                        observed_ns=next_old['observedNs'], sdk_frame=5356)
        self.assertEqual(runtime.independent_clear_streak, 2)
        gap_observed = next_old['observedNs'] + 500_000_000
        gap_ref = 'classroom_live_20261114T065926Z_921f:epoch1:5357'
        gap_row = {'state': 'candidate',
            'candidate': {**next_old['candidate'], 'source_ref': gap_ref,
                          'frame': 5357, 'observed_ns': gap_observed,
                          'valid_until_ns': gap_observed + 500_000_000},
            'gap_evidence': {**next_old['gapEvidence'], 'sourceRef': gap_ref},
            'metrics': next_old['metrics']}
        now[0] = gap_observed + 33_000_000
        runtime.observe(None, None, gap_row, seq=5357,
                        observed_ns=gap_observed, sdk_frame=5357)
        self.assertEqual(runtime.independent_clear_streak, 1)
        now[0] = next_old['observedNs'] + 500_000_000
        stale = prior(next_old)
        stale['candidate'] = {**stale['candidate'],
                              'observed_ns': now[0] - 33_000_000,
                              'valid_until_ns': now[0] + 467_000_000}
        self.assertFalse(runtime._current_gap_recovered(stale, 5356,
                                                         next_old['observedNs']))


if __name__ == '__main__':
    unittest.main()

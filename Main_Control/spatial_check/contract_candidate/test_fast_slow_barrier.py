"""快险领先慢规划时，唯一出口不得用旧帧撤销停步。"""

import asyncio
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'guidance_control'))
from producer import CandidateCoordinator, ObstacleContractPlayer
from control import GuidanceControl
from test_policy import fact


class Output:
    def __init__(self):
        self.rows = []

    async def publish(self, rows):
        self.rows.extend(rows)


class Control:
    def __init__(self):
        self.mode = 'active_local'
        self.events = {}
        self.cancel_requests = {}
        self.current_event_id = None
        self.policy_calls = []

    def handle(self, message):
        if message['type'] == 'scene.result':
            self.current_event_id = 'fast-event'
            self.events['fast-event'] = {'cancelled': False}
            return [{'type': 'guidance.event', 'data': {'event_id': 'fast-event',
                'refresh': False, 'priority': 'emergency',
                'state_id': message['data']['risk_segment_id']}}]
        if message['type'] == 'guidance.policy_evidence':
            self.policy_calls.append(message['data']['fact']['source_frame_id'])
            self.current_event_id = 'planned-event'
            return [{'type': 'guidance.event', 'data': {'event_id': 'planned-event',
                'priority': 'navigation'}}]
        return []

    def withdraw_observed_risk(self, risk_id, now_ms):
        self.events['fast-event']['cancelled'] = True
        self.cancel_requests['cancel-fast'] = {'target_event_id': 'fast-event',
                                               'ack': 'pending'}
        self.current_event_id = None
        return [{'type': 'output.cancel', 'data': {'target_event_id': 'fast-event'}}]


class FastSlowBarrierTest(unittest.TestCase):
    def test_real_controller_keeps_fast_stop_until_withdrawal_ack_and_new_source_frame(self):
        now = [1_090_000_000]
        source = ObstacleContractPlayer(session='walk-one', producer_id='src',
            clock_id='clock-one', evidence_mode='synthetic', clock=lambda: now[0])
        source.epoch = 1
        control = GuidanceControl(instance_id='review', fixture_mode=True)
        output = Output()
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])

        def envelope(typ, at, role, instance, data):
            return {'schema_version': 'interaction.v0.1', 'type': typ,
                'status': 'ok', 'timestamp_mono_ms': at,
                'clock_id': 'clock-one', 'evidence_mode': 'synthetic',
                'session_id': 'walk-one',
                'producer': {'role': role, 'instance_id': instance}, 'data': data}

        async def run():
            for role, instance, data in (
                    ('test_fixture', 'src', {'scene_state': True, 'guidance_refresh': True}),
                    ('interaction', 'out', {'playback': True, 'guidance_refresh': True})):
                await coordinator.handle(envelope('capabilities.result', 950,
                    role, instance, data))
            control.mode = 'active_local'
            control.task_kind = 'local'
            control.task_id = 'task'
            risk = {'state_id': 'd', 'risk_segment_id': 'd', 'source_epoch': 1,
                'sequence': 12, 'observed_mono_ms': 1060,
                'valid_until_mono_ms': 1560, 'coordinate_frame': 'camera_relative',
                'navigation': {'decision': 'stop', 'movement_permission': False,
                               'speech_fact': '停下。'}}
            await coordinator.handle(envelope('scene.result', 1060,
                'test_fixture', 'src', risk))
            self.assertEqual([item['data'].get('text') for item in output.rows
                              if item['type'] == 'guidance.event'], ['停下。'])
            old = envelope('guidance.policy_evidence', 1090, 'test_fixture', 'src',
                           {'fact': fact(seq=4, now=1000)})
            source.queue.put_nowait(old)
            await coordinator.pump()
            self.assertFalse(any(item['type'] == 'output.cancel' for item in output.rows))

            source.withdrawals.append({'type': 'spatial.risk.withdrawn',
                'session_id': 'walk-one', 'risk_id': 'd', 'timestamp_mono_ms': 1090})
            now[0] = 1_100_000_000
            await coordinator.pump()
            cancel = next(item for item in output.rows if item['type'] == 'output.cancel')
            fresh = envelope('guidance.policy_evidence', 1110, 'test_fixture', 'src',
                {'fact': fact(seq=13, now=1105)})
            source.queue.put_nowait(fresh)
            await coordinator.pump()
            self.assertEqual([item['data'].get('text') for item in output.rows
                              if item['type'] == 'guidance.event'], ['停下。'])
            now[0] = 1_110_000_000
            ack = envelope('output.cancel.result', 1110, 'interaction', 'out',
                {'target_event_id': cancel['data']['target_event_id'],
                 'device_stopped': True, 'queue_cleared': True,
                 'background_compute_exited': True})
            ack.update(request_id=cancel['request_id'], reply_to=cancel['message_id'])
            await coordinator.handle(ack)
            source.queue.put_nowait(fresh)
            await coordinator.pump()
            self.assertEqual([item['data'].get('text') for item in output.rows
                              if item['type'] == 'guidance.event'],
                             ['停下。', '前方有障碍，建议从右侧绕。'])

        asyncio.run(run())

    def test_old_slow_fact_cannot_cancel_new_fast_stop_and_new_fact_waits_for_ack(self):
        now = [1_070_000_000]
        source = ObstacleContractPlayer(session='same-task',
            producer_id='source', clock_id='clock', evidence_mode='synthetic',
            clock=lambda: now[0])
        source.epoch = 1
        control, output = Control(), Output()
        coordinator = CandidateCoordinator(source, control, output, clock=lambda: now[0])
        fast = {'type': 'scene.result', 'session_id': 'same-task',
            'data': {'source_epoch': 1, 'risk_segment_id': 'chair-near',
                'state_id': 'chair-near',
                'observed_mono_ms': 1060, 'valid_until_mono_ms': 1560,
                'navigation': {'decision': 'stop'}}}

        def slow(frame, observed):
            return {'type': 'guidance.policy_evidence', 'data': {'fact': {
                'source_frame_id': frame, 'observed_mono_ms': observed,
                'valid_until_mono_ms': observed + 500}}}

        async def run():
            source.queue.put_nowait(fast)
            await coordinator.pump()
            self.assertEqual(coordinator.fast_risk_id, 'chair-near')
            source.queue.put_nowait(slow('before-fast', 1000))
            await coordinator.pump()
            self.assertEqual(control.policy_calls, [])
            self.assertEqual([x['type'] for x in output.rows], ['guidance.event'])

            source.withdrawals.append({'type': 'spatial.risk.withdrawn',
                'session_id': 'same-task', 'risk_id': 'chair-near',
                'timestamp_mono_ms': 1075})
            now[0] = 1_080_000_000
            await coordinator.pump()
            self.assertEqual(output.rows[-1]['type'], 'output.cancel')
            source.queue.put_nowait(slow('new-but-unacknowledged', 1076))
            await coordinator.pump()
            self.assertEqual(control.policy_calls, [])
            control.cancel_requests['cancel-fast']['ack'] = 'stopped'
            source.queue.put_nowait(slow('before-release', 1075))
            source.queue.put_nowait(slow('after-release', 1076))
            await coordinator.pump()
            self.assertEqual(control.policy_calls, ['after-release'])

        asyncio.run(run())


if __name__ == '__main__':
    unittest.main()

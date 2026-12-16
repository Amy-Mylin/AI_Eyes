"""生产端到控制器再到 NuoClient 的本机 TCP 夹具；不使用 Nuo 服务或音频。"""

import asyncio
import json
from pathlib import Path
import sys
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'guidance_control'))
from control import GuidanceControl
from nuo_client import NuoClient, mono_ms
from producer import CandidateCoordinator, ObstacleContractPlayer


class ProducerNuoLoopbackTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.wire = []
        self.server = await asyncio.start_server(self.peer, '127.0.0.1', 0)
        self.source = ObstacleContractPlayer(session='fixture-session',
            producer_id='fixture-main', clock_id='fixture-clock', evidence_mode='synthetic')
        self.control = GuidanceControl(instance_id='fixture-main', fixture_mode=True)
        self.client = NuoClient('127.0.0.1', self.server.sockets[0].getsockname()[1],
            instance_id='fixture-main', clock_id='fixture-clock',
            evidence_mode='synthetic', guidance_refresh=True,
            on_receipt=lambda message: asyncio.sleep(0))
        self.coordinator = CandidateCoordinator(self.source, self.control, self.client)

    async def asyncTearDown(self):
        await self.client.close()
        self.server.close()
        await self.server.wait_closed()

    async def peer(self, reader, writer):
        async def send(message):
            raw = json.dumps(message).encode('utf-8')
            writer.write(len(raw).to_bytes(4, 'big') + raw)
            await writer.drain()

        try:
            while True:
                size = int.from_bytes(await reader.readexactly(4), 'big')
                message = json.loads((await reader.readexactly(size)).decode('utf-8'))
                self.wire.append(message)
                if message['type'] == 'capabilities.get':
                    await send({'schema_version': 'interaction.v0.1',
                        'type': 'capabilities.result', 'message_id': 'peer-capability',
                        'reply_to': message['message_id'],
                        'request_id': message['request_id'], 'session_id': None,
                        'producer': {'role': 'interaction', 'instance_id': 'fixture-nuo'},
                        'clock_id': 'fixture-clock', 'timestamp_mono_ms': mono_ms(),
                        'evidence_mode': 'synthetic', 'status': 'ok', 'error': None,
                        'data': {'supported_versions': ['interaction.v0.1'],
                                 'capabilities': {'contract': True,
                                                  'guidance_refresh': True,
                                                  'guidance_single_segment': True}}})
        except asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_source_to_client_refresh_and_exact_cancel(self):
        await self.coordinator.connect_output()
        await self.coordinator.pump()
        self.assertTrue(self.control.output_connected)
        self.assertTrue(self.control.output_guidance_refresh)
        now = mono_ms()
        started = await self.coordinator.handle({
            'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': 'fixture-start', 'request_id': 'fixture-start',
            'session_id': 'fixture-session', 'timestamp_mono_ms': now,
            'deadline_mono_ms': now + 100, 'clock_id': 'fixture-clock',
            'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
            'data': {'action': 'start_guidance', 'utterance_id': 'fixture-u',
                     'source_kind': 'synthetic_fixture', 'asr_stage': 'final',
                     'final_transcript': '开始引导', 'user_confirmed': True,
                     'target_ref': {'kind': 'local'}}})
        self.assertTrue(next(x for x in started if x['type'] == 'control.result')['data']['accepted'])
        self.assertTrue(self.source.rearm('ground_blocked', 1))
        progress = []
        for seq in (3189, 3190, 3191):
            now_ns = time.monotonic_ns()
            self.assertTrue(self.source.request('ground_blocked', 1, seq,
                                                now_ns - 30_000_000 + 500_000_000))
            scene = self.source.queue.queue[-1]
            await self.coordinator.pump()
            progress.append((seq, scene['timestamp_mono_ms'], scene['data']['observed_mono_ms'],
                             scene['data']['valid_until_mono_ms'],
                             self.control.events[self.control.current_event_id]['source_seq']
                                if self.control.current_event_id else None))
            await asyncio.sleep(.04)
        self.assertTrue(self.source.cancel('本帧变未知'))
        await self.coordinator.pump()
        for _ in range(20):
            if len([x for x in self.wire if x['type'] == 'output.cancel']) == 1:
                break
            await asyncio.sleep(.01)
        events = [x for x in self.wire if x['type'] == 'guidance.event']
        cancels = [x for x in self.wire if x['type'] == 'output.cancel']
        self.assertEqual(len(events), 3,
            msg={'outputs': [x.get('data', {}) for x in self.coordinator.outputs
                             if x.get('type') == 'guidance.event'],
                 'delivery_log': self.client.delivery_log,
                 'last_source_seq': self.source._last_seq,
                 'control_evidence_seq': self.control.evidence_sequence,
                 'event_source_seq': self.control.events[events[0]['data']['event_id']]['source_seq']
                    if events else None, 'progress': progress})
        self.assertEqual(len({x['data']['event_id'] for x in events}), 1)
        self.assertEqual([x['data'].get('refresh') for x in events], [None, True, True])
        self.assertEqual(len(cancels), 1)
        self.assertEqual(cancels[0]['data']['target_event_id'], events[0]['data']['event_id'])
        self.assertEqual([x['data']['interrupt_policy'] for x in events],
                         ['preempt_ordinary'] * 3)
        self.assertFalse(self.coordinator.delivery_errors)

    def intent(self, action, when):
        return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': f'fixture-{action}-{when}',
            'request_id': f'fixture-{action}-{when}',
            'session_id': 'fixture-session', 'timestamp_mono_ms': when,
            'deadline_mono_ms': when + 100, 'clock_id': 'fixture-clock',
            'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
            'data': {'action': action, 'utterance_id': f'fixture-{action}-{when}',
                     'source_kind': 'synthetic_fixture', 'asr_stage': 'final',
                     'final_transcript': {'pause_guidance': '暂停',
                                          'resume_guidance': '继续'}[action],
                     'user_confirmed': True, 'target_ref': {'kind': 'local'}}}

    async def test_never_dispatched_cancel_resolves_pause_without_device_stop_claim(self):
        await self.coordinator.connect_output()
        await self.coordinator.pump()
        self.control.mode = 'active_local'  # 聚焦本机发送账本，不模拟真人启动。
        self.control.task_kind = 'local'
        self.control.task_id = 'fixture-task'
        now = mono_ms()
        event = self.control._guidance(now - 10, '停！', 'emergency', 'risk', now - 1)
        paused = self.control.handle(self.intent('pause_guidance', now))
        cancel = next(x for x in paused if x['type'] == 'output.cancel')
        self.assertTrue(self.control.pending_pause)
        await self.client.publish([event, *paused])
        await self.coordinator.pump()
        self.assertTrue(self.client.was_never_dispatched(event['data']['event_id'],
                                                         event['message_id']))
        self.assertFalse([x for x in self.wire if x['type'] == 'guidance.event'
                          and x['data']['event_id'] == event['data']['event_id']])
        self.assertFalse([x for x in self.wire if x['type'] == 'output.cancel'
                          and x['data']['target_event_id'] == event['data']['event_id']])
        self.assertEqual(self.control.cancel_requests[cancel['request_id']]['ack'],
                         'never_dispatched')
        self.assertFalse(self.control.pending_pause)
        self.assertEqual(self.control.output_stop, 'unknown')
        self.assertTrue(next(x for x in self.control.handle(
            self.intent('resume_guidance', mono_ms())) if x['type'] == 'control.result')['data']['accepted'])
        forged = {'schema_version': 'main-local-delivery.v1',
            'type': 'guidance.delivery.status',
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-main'},
            'clock_id': 'fixture-clock', 'evidence_mode': 'synthetic',
            'timestamp_mono_ms': mono_ms(),
            'data': {'event_id': event['data']['event_id'],
                     'message_id': 'wrong-message', 'request_id': cancel['request_id'],
                     'state': 'never_dispatched'}}
        with self.assertRaises(ValueError):
            await self.coordinator.handle(forged)
        for change in ({'clock_id': 'other-clock'},
                       {'evidence_mode': 'live'},
                       {'producer': {'role': 'test_fixture', 'instance_id': 'other-main'}}):
            with self.subTest(change=change):
                status = {**forged, **change,
                          'data': {**forged['data'], 'message_id': event['message_id']}}
                with self.assertRaises(ValueError):
                    await self.coordinator.handle(status)

    async def test_sent_or_failed_write_never_uses_local_shortcut(self):
        await self.coordinator.connect_output()
        await self.coordinator.pump()
        self.control.mode = 'active_local'
        self.control.task_kind = 'local'
        self.control.task_id = 'fixture-task'
        now = mono_ms()
        event = self.control._guidance(now, '停！', 'emergency', 'risk', now + 500)
        await self.client.publish([event])
        self.assertFalse(self.client.was_never_dispatched(event['data']['event_id'],
                                                          event['message_id']))
        paused = await self.coordinator.handle(self.intent('pause_guidance', mono_ms()))
        self.assertTrue(self.control.pending_pause)
        self.assertEqual(self.control.cancel_requests[
            next(x for x in paused if x['type'] == 'output.cancel')['request_id']]['ack'], 'pending')
        result = self.control.handle(self.intent('resume_guidance', mono_ms()))
        self.assertFalse(next(x for x in result if x['type'] == 'control.result')['data']['accepted'])
        forged = {'schema_version': 'main-local-delivery.v1',
            'type': 'guidance.delivery.status',
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-main'},
            'clock_id': 'fixture-clock', 'evidence_mode': 'synthetic',
            'timestamp_mono_ms': mono_ms(),
            'data': {'event_id': event['data']['event_id'],
                     'message_id': event['message_id'], 'request_id': None,
                     'state': 'never_dispatched'}}
        with self.assertRaises(ValueError):
            await self.coordinator.handle(forged)

        original_send = self.client._send
        async def failed_send(message):
            if message.get('type') == 'guidance.event':
                raise ConnectionError('测试写失败')
            await original_send(message)
        self.client._send = failed_send
        another = self.control._guidance(mono_ms(), '停！', 'emergency', 'risk-2',
                                         mono_ms() + 500)
        with self.assertRaises(ConnectionError):
            await self.client.publish([another])
        self.assertFalse(self.client.was_never_dispatched(another['data']['event_id'],
                                                          another['message_id']))


if __name__ == '__main__':
    unittest.main()

"""结束确认等待只认同事件可信终态，并按独立期限退出。"""

import asyncio
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_saved_rgbd_to_nuo import wait_control_ack


class AckWaitTest(unittest.IsolatedAsyncioTestCase):
    async def test_same_event_confirmed_completion(self):
        event_id = 'end-event'
        event = {'data': {'event_id': event_id,
                          'valid_until_mono_ms': time.monotonic_ns() // 1_000_000 + 500}}
        class Coordinator:
            receipt_audit = []

            async def pump(self):
                pass
        class Control:
            playback = {}
            events = {event_id: {'terminal_confirmed': False}}
        coordinator, control = Coordinator(), Control()

        async def report():
            await asyncio.sleep(.02)
            coordinator.receipt_audit.append({'type': 'playback.status',
                'data': {'source_event_id': 'other', 'state': 'completed',
                         'utterance_id': 'u0', 'segment_index': 0}})
            await asyncio.sleep(.02)
            receipt = {'type': 'playback.status',
                'data': {'source_event_id': event_id, 'state': 'completed',
                         'utterance_id': 'u1', 'segment_index': 0}}
            coordinator.receipt_audit.append(receipt)
            control.playback[f'{event_id}:u1:0'] = {'state': 'completed'}
            control.events[event_id]['terminal_confirmed'] = True

        task = asyncio.create_task(report())
        result = await wait_control_ack(coordinator, control, event, max_wait_s=.2)
        await task
        self.assertEqual(result['state'], 'completed')
        self.assertTrue(result['verified'])
        self.assertEqual(result['eventId'], event_id)

    async def test_missing_or_unmatched_terminal_exits_without_success(self):
        class Coordinator:
            receipt_audit = [{'type': 'playback.status',
                'data': {'source_event_id': 'wrong', 'state': 'completed',
                         'utterance_id': 'u1', 'segment_index': 0}}]

            async def pump(self):
                pass
        class Control:
            playback = {}
            events = {'end-event': {'terminal_confirmed': False}}
        event = {'data': {'event_id': 'end-event',
                          'valid_until_mono_ms': time.monotonic_ns() // 1_000_000 + 30}}
        result = await wait_control_ack(Coordinator(), Control(), event, max_wait_s=.1)
        self.assertEqual(result['state'], 'expired_without_terminal')
        self.assertFalse(result['verified'])
        none = await wait_control_ack(Coordinator(), Control(), None)
        self.assertEqual(none['state'], 'not_emitted')

    async def test_terminal_arrives_after_prior_pump_but_before_scan(self):
        event_id = 'end-race'
        event = {'data': {'event_id': event_id,
                          'valid_until_mono_ms': time.monotonic_ns() // 1_000_000 + 300}}
        receipt = {'type': 'playback.status',
                   'data': {'source_event_id': event_id, 'state': 'completed',
                            'utterance_id': 'end-u', 'segment_index': 0}}

        class Control:
            playback = {}
            events = {event_id: {'terminal_confirmed': False}}

        control = Control()

        class Coordinator:
            receipt_audit = [receipt]
            pending = [receipt]

            async def pump(self):
                if self.pending:
                    self.pending.clear()
                    control.playback[f'{event_id}:end-u:0'] = {'state': 'completed'}
                    control.events[event_id]['terminal_confirmed'] = True

        result = await wait_control_ack(Coordinator(), control, event, max_wait_s=.2)
        self.assertEqual(result['state'], 'completed')
        self.assertTrue(result['verified'])

    async def test_genuinely_unaccepted_terminal_remains_unverified(self):
        event_id = 'end-rejected'
        event = {'data': {'event_id': event_id,
                          'valid_until_mono_ms': time.monotonic_ns() // 1_000_000 + 40}}
        class Coordinator:
            receipt_audit = [{'type': 'playback.status',
                'data': {'source_event_id': event_id, 'state': 'completed',
                         'utterance_id': 'u1', 'segment_index': 0}}]

            async def pump(self):
                pass
        class Control:
            playback = {}
            events = {event_id: {'terminal_confirmed': False}}
        result = await wait_control_ack(Coordinator(), Control(), event, max_wait_s=.1)
        self.assertEqual(result['state'], 'receipt_unverified')
        self.assertFalse(result['verified'])


if __name__ == '__main__':
    unittest.main()

"""同一真实风险新帧续期的控制器边界；所有时钟与握手均为隔离夹具。"""

import unittest
from unittest.mock import patch

from control import GuidanceControl


class GuidanceRefreshTest(unittest.TestCase):
    def setUp(self):
        self.now = [1_000_000_000]
        self.clock = patch('control.time.monotonic_ns', side_effect=lambda: self.now[0] * 1_000_000)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.c = GuidanceControl(instance_id='refresh-main')

    def handshake(self, main=True, output=True, single=False):
        for role, instance, data in (
            ('main_control', 'source-one', {'scene_state': True, 'guidance_refresh': main}),
            ('interaction', 'output-one', {'playback': True, 'guidance_refresh': output,
                                          'guidance_single_segment': single})):
            self.c.handle({'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                           'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'same-clock',
                           'producer': {'role': role, 'instance_id': instance}, 'data': data})
        # 仅预置 active 状态核事件输出，不构造真人开始指令或空间通行许可。
        self.c.mode = 'active_local'
        self.c.task_kind = 'local'
        self.c.task_id = 'fixture-task'

    def scene(self, when, seq, *, segment='risk-a', epoch=1, observed=None, deadline=None):
        self.now[0] = when
        return {'schema_version': 'interaction.v0.1', 'type': 'scene.result',
                'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'same-clock',
                'producer': {'role': 'main_control', 'instance_id': 'source-one'},
                'data': {'state_id': segment, 'risk_segment_id': segment,
                         'source_epoch': epoch, 'sequence': seq,
                         'observed_mono_ms': when if observed is None else observed,
                         'valid_until_mono_ms': when + 500 if deadline is None else deadline,
                         'coordinate_frame': 'camera_relative',
                         'navigation': {'decision': 'stop', 'movement_permission': False,
                                        'speech_fact': '前下方有凸起，请停下。'}}}

    @staticmethod
    def guidance(rows):
        return [x for x in rows if x['type'] == 'guidance.event']

    def test_negotiated_refresh_keeps_event_and_first_issue_fields(self):
        self.handshake()
        first = self.guidance(self.c.handle(self.scene(1_000_000_000, 3189)))[0]
        second = self.guidance(self.c.handle(self.scene(1_000_000_066, 3190)))[0]
        a, b = first['data'], second['data']
        self.assertEqual(a['event_id'], b['event_id'])
        self.assertNotEqual(first['message_id'], second['message_id'])
        self.assertGreater(b['sequence'], a['sequence'])
        self.assertEqual(b['valid_until_mono_ms'], 1_000_000_566)
        self.assertEqual(b['issued_mono_ms'], a['issued_mono_ms'])
        for field in ('state_id', 'text', 'priority', 'interrupt_policy', 'supersedes_event_id'):
            self.assertEqual(b[field], a[field])
        self.assertNotIn('refresh', a)
        self.assertIs(b['refresh'], True)
        self.assertEqual(self.c.danger_delivery['attempts'], 1)
        event = self.c.events[a['event_id']]
        self.assertEqual(event['first_source_seq'], 3189)
        self.assertEqual(event['first_observed_ms'], 1_000_000_000)

    def test_unnegotiated_and_stale_frames_never_refresh(self):
        for main, output in ((False, True), (True, False)):
            with self.subTest(main=main, output=output):
                self.c = GuidanceControl(instance_id='refresh-main')
                self.now[0] = 1_000_000_000
                self.handshake(main, output)
                self.c.handle(self.scene(1_000_000_000, 1))
                self.assertFalse(self.guidance(self.c.handle(self.scene(1_000_000_066, 2))))
        for args in (
            (1_000_000_066, 2, {'observed': 1_000_000_000}),
            (1_000_000_066, 3, {'deadline': 1_000_000_500}),
            (1_000_000_066, 4, {'deadline': 1_000_000_567}),
            (1_000_000_066, 5, {'observed': 1_000_000_067}),
            (1_000_000_066, 6, {'epoch': 2}),
        ):
            when, seq, kwargs = args
            with self.subTest(seq=seq):
                self.c = GuidanceControl(instance_id='refresh-main')
                self.now[0] = 1_000_000_000
                self.handshake()
                first = self.guidance(self.c.handle(self.scene(1_000_000_000, 1)))[0]
                result = self.guidance(self.c.handle(self.scene(when, seq, **kwargs)))
                self.assertFalse([x for x in result if x['data'].get('refresh') is True])
                self.assertEqual(self.c.events[first['data']['event_id']]['valid_until'],
                                 1_000_000_500)

    def test_completed_and_expired_event_cannot_be_revived(self):
        self.handshake()
        first = self.guidance(self.c.handle(self.scene(1_000_000_000, 1)))[0]
        event_id = first['data']['event_id']
        self.now[0] = 1_000_000_100
        self.c.handle({'type': 'playback.status', 'schema_version': 'interaction.v0.1',
                       'evidence_mode': 'live', 'clock_id': 'same-clock',
                       'producer': {'role': 'interaction', 'instance_id': 'output-one'},
                       'data': {'source_event_id': event_id, 'utterance_id': 'utt-1',
                                'segment_index': 0, 'priority': 'emergency',
                                'state': 'completed', 'occurred_mono_ms': self.now[0]}})
        self.assertFalse(self.guidance(self.c.handle(self.scene(1_000_000_166, 2))))
        expired = self.c.handle(self.scene(1_000_000_500, 3))
        self.assertFalse(self.guidance(expired))
        self.assertTrue(any(x['type'] == 'output.cancel' for x in expired))

    def test_trusted_complete_has_no_expiry_cancel_debt(self):
        self.handshake(single=True)
        first = self.guidance(self.c.handle(self.scene(1_000_000_000, 1)))[0]
        event_id = first['data']['event_id']
        self.now[0] = 1_000_000_100
        self.c.handle({'type': 'playback.status', 'schema_version': 'interaction.v0.1',
                       'evidence_mode': 'live', 'clock_id': 'same-clock',
                       'producer': {'role': 'interaction', 'instance_id': 'output-one'},
                       'data': {'source_event_id': event_id, 'utterance_id': 'utt-1',
                                'segment_index': 0, 'priority': 'emergency',
                                'state': 'completed', 'occurred_mono_ms': self.now[0]}})
        self.assertTrue(self.c.events[event_id]['terminal_confirmed'])
        self.now[0] = 1_000_000_500
        expired = self.c.handle({'type': 'guidance.tick'})
        self.assertFalse([x for x in expired if x['type'] == 'output.cancel' and
                          x['data']['target_event_id'] == event_id])
        self.assertNotEqual(self.c.current_event_id, event_id)

    def test_same_text_new_segment_is_new_event_and_old_receipt_cannot_complete_it(self):
        self.handshake()
        first = self.guidance(self.c.handle(self.scene(1_000_000_000, 1)))[0]
        outputs = self.c.handle(self.scene(1_000_000_066, 2, segment='risk-b'))
        second = self.guidance(outputs)[0]
        self.assertNotEqual(first['data']['event_id'], second['data']['event_id'])
        self.assertTrue(any(x['type'] == 'output.cancel' and
                            x['data']['target_event_id'] == first['data']['event_id'] for x in outputs))
        self.c.handle({'type': 'playback.status', 'schema_version': 'interaction.v0.1',
                       'evidence_mode': 'live', 'clock_id': 'same-clock',
                       'producer': {'role': 'interaction', 'instance_id': 'output-one'},
                       'data': {'source_event_id': first['data']['event_id'], 'utterance_id': 'late',
                                'segment_index': 0, 'priority': 'emergency',
                                'state': 'completed', 'occurred_mono_ms': 1_000_000_066}})
        self.assertEqual(self.c.danger_delivery['last_event_id'], second['data']['event_id'])
        self.assertFalse(self.c.danger_delivery['completed'])

    def test_pause_and_output_disconnect_reject_later_refresh(self):
        for action in ('pause', 'disconnect'):
            with self.subTest(action=action):
                self.c = GuidanceControl(instance_id='refresh-main')
                self.now[0] = 1_000_000_000
                self.handshake()
                first = self.guidance(self.c.handle(self.scene(1_000_000_000, 1)))[0]
                self.now[0] = 1_000_000_066
                if action == 'pause':
                    self.c.handle({
                        'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                        'message_id': 'pause-1', 'request_id': 'pause-1',
                        'session_id': 'fixture-task', 'deadline_mono_ms': self.now[0] + 100,
                        'clock_id': 'same-clock', 'evidence_mode': 'live',
                        'producer': {'role': 'interaction', 'instance_id': 'output-one'},
                        'data': {'action': 'pause_guidance', 'utterance_id': 'button-1',
                                 'source_kind': 'button', 'user_confirmed': True}})
                else:
                    self.c.handle({'type': 'guidance.output_connection',
                                   'clock_id': 'same-clock',
                                   'producer': {'role': 'main_control', 'instance_id': 'refresh-main'},
                                   'data': {'connected': False}})
                self.assertFalse([x for x in self.guidance(
                    self.c.handle(self.scene(1_000_000_132, 2)))
                    if x['data'].get('refresh') is True])
                self.assertTrue(self.c.events[first['data']['event_id']]['cancelled'])


if __name__ == '__main__':
    unittest.main()

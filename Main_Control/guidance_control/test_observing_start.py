"""局部观察可在未获通行许可时启动；路线导航仍需完整依据。"""

import unittest
from unittest.mock import patch

from control import GuidanceControl


class ObservingStartTest(unittest.TestCase):
    def setUp(self):
        self.now = [1_000_000_000]
        self.timer = patch('control.time.monotonic_ns', side_effect=lambda: self.now[0] * 1_000_000)
        self.timer.start()
        self.addCleanup(self.timer.stop)
        self.c = GuidanceControl(instance_id='observing-main')
        for role, instance, data in (
            ('main_control', 'source-one', {'scene_state': True, 'guidance_refresh': True}),
            ('interaction', 'output-one', {'playback': True, 'guidance_refresh': True})):
            self.c.handle({'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
                           'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'same-clock',
                           'producer': {'role': role, 'instance_id': instance}, 'data': data})

    def intent(self, action, when, *, kind='local'):
        self.now[0] = when
        return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                'message_id': f'{action}-{when}', 'request_id': f'{action}-{when}',
                'session_id': 'fixture-session', 'deadline_mono_ms': when + 100,
                'clock_id': 'same-clock', 'evidence_mode': 'live',
                'producer': {'role': 'interaction', 'instance_id': 'output-one'},
                'data': {'action': action, 'utterance_id': f'button-{when}',
                         'source_kind': 'button', 'user_confirmed': True,
                         'target_ref': {'kind': kind}}}

    def scene(self, when, seq, *, segment='risk-a'):
        self.now[0] = when
        return {'schema_version': 'interaction.v0.1', 'type': 'scene.result',
                'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'same-clock',
                'producer': {'role': 'main_control', 'instance_id': 'source-one'},
                'data': {'state_id': segment, 'risk_segment_id': segment,
                         'source_epoch': 1, 'sequence': seq,
                         'observed_mono_ms': when, 'valid_until_mono_ms': when + 500,
                         'coordinate_frame': 'camera_relative',
                         'navigation': {'decision': 'stop', 'movement_permission': False,
                                        'speech_fact': '前下方有凸起，请停下。'}}}

    @staticmethod
    def typed(rows, typ):
        return [x for x in rows if x['type'] == typ]

    def test_local_start_observes_then_risk_refresh_withdraw_pause_end(self):
        started = self.c.handle(self.intent('start_guidance', 1_000_000_000))
        self.assertTrue(self.typed(started, 'control.result')[0]['data']['accepted'])
        self.assertTrue(self.typed(started, 'control.result')[0]['data']['observation_only'])
        self.assertEqual(self.c.mode, 'active_local')
        self.assertTrue(self.c.local_observing)
        self.assertFalse(self.typed(started, 'guidance.event'))
        self.assertFalse(self.typed(self.c.handle({'type': 'guidance.tick'}), 'guidance.event'))
        first = self.typed(self.c.handle(self.scene(1_000_000_066, 3189)), 'guidance.event')[0]
        update = self.typed(self.c.handle(self.scene(1_000_000_132, 3190)), 'guidance.event')[0]
        self.assertEqual(first['data']['event_id'], update['data']['event_id'])
        self.assertTrue(update['data']['refresh'])
        withdrawn = self.c.withdraw_observed_risk('risk-a', 1_000_000_198)
        self.assertEqual(self.typed(withdrawn, 'output.cancel')[0]['data']['target_event_id'],
                         first['data']['event_id'])
        self.assertFalse(self.c.last_evidence)
        paused = self.c.handle(self.intent('pause_guidance', 1_000_000_264))
        self.assertTrue(self.typed(paused, 'control.result')[0]['data']['accepted'])
        self.assertEqual(self.c.mode, 'paused')
        ended = self.c.handle(self.intent('end_guidance', 1_000_000_330))
        self.assertTrue(self.typed(ended, 'control.result')[0]['data']['accepted'])
        self.assertEqual(self.c.mode, 'idle')

    def test_route_start_without_approval_remains_rejected(self):
        result = self.c.handle(self.intent('start_guidance', 1_000_000_000, kind='route'))
        self.assertFalse(self.typed(result, 'control.result')[0]['data']['accepted'])
        self.assertEqual(self.c.mode, 'idle')
        self.assertFalse(self.typed(result, 'guidance.event'))

    def test_local_start_without_output_or_main_handshake_is_rejected(self):
        self.c.output_connected = False
        result = self.c.handle(self.intent('start_guidance', 1_000_000_000))
        self.assertFalse(self.typed(result, 'control.result')[0]['data']['accepted'])
        self.c.output_connected = True
        self.c.main_handshake = False
        result = self.c.handle(self.intent('start_guidance', 1_000_000_066))
        self.assertFalse(self.typed(result, 'control.result')[0]['data']['accepted'])

    def test_observing_source_disconnect_warns_once(self):
        self.c.handle(self.intent('start_guidance', 1_000_000_000))
        self.now[0] = 1_000_000_010
        first = self.c.handle({'type': 'guidance.connection',
                               'data': {'connected': False}})
        self.assertEqual(len(self.typed(first, 'guidance.event')), 1)
        self.assertEqual(self.typed(first, 'guidance.event')[0]['data']['priority'], 'emergency')
        repeated = self.c.handle({'type': 'guidance.connection',
                                  'data': {'connected': False}})
        self.assertFalse(self.typed(repeated, 'guidance.event'))

    def test_local_resume_reenters_observation_without_forward_permission(self):
        self.c.handle(self.intent('start_guidance', 1_000_000_000))
        first = self.typed(self.c.handle(self.scene(1_000_000_066, 3189)),
                           'guidance.event')[0]
        paused = self.c.handle(self.intent('pause_guidance', 1_000_000_132))
        cancel = self.typed(paused, 'output.cancel')[0]
        self.assertEqual(cancel['data']['target_event_id'], first['data']['event_id'])
        self.now[0] = 1_000_000_166
        ack = {'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
               'status': 'ok', 'evidence_mode': 'live', 'clock_id': 'same-clock',
               'request_id': cancel['request_id'], 'reply_to': cancel['message_id'],
               'producer': {'role': 'interaction', 'instance_id': 'output-one'},
               'data': {'target_event_id': first['data']['event_id'],
                        'device_stopped': True, 'queue_cleared': True,
                        'background_compute_exited': False}}
        self.c.handle(ack)
        resumed = self.c.handle(self.intent('resume_guidance', 1_000_000_198))
        result = self.typed(resumed, 'control.result')[0]
        self.assertTrue(result['data']['accepted'])
        self.assertEqual(result['data']['actual_mode'], 'active_local')
        self.assertTrue(result['data']['observation_only'])
        self.assertFalse([x for x in self.typed(resumed, 'guidance.event')
                          if x['data']['priority'] == 'navigation'])
        next_risk = self.typed(self.c.handle(self.scene(1_000_000_264, 3190,
                                                        segment='risk-after-resume')),
                               'guidance.event')
        self.assertEqual(len(next_risk), 1)
        self.assertNotEqual(next_risk[0]['data']['event_id'], first['data']['event_id'])

    def test_route_resume_still_needs_approved_evidence(self):
        self.c.mode = 'paused'
        self.c.task_kind = 'route'
        self.c.route_id = 'route-1'
        self.c.task_id = 'fixture-task'
        resumed = self.c.handle(self.intent('resume_guidance', 1_000_000_198,
                                             kind='route'))
        self.assertFalse(self.typed(resumed, 'control.result')[0]['data']['accepted'])
        self.assertEqual(self.c.mode, 'paused')


if __name__ == '__main__':
    unittest.main()

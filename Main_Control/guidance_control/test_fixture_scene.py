"""显式 synthetic 来源与唯一输出实例的合同边界。"""

import unittest

from control import GuidanceControl


class FixtureSceneTest(unittest.TestCase):
    def setUp(self):
        self.c = GuidanceControl(instance_id='fixture-control', fixture_mode=True)
        self.source_cap = {'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
            'status': 'ok', 'evidence_mode': 'synthetic', 'clock_id': 'fixture-clock',
            'timestamp_mono_ms': 1000,
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-source'},
            'data': {'scene_state': True, 'guidance_refresh': True}}
        self.output_cap = {'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
            'status': 'ok', 'evidence_mode': 'synthetic', 'clock_id': 'fixture-clock',
            'timestamp_mono_ms': 1000,
            'producer': {'role': 'interaction', 'instance_id': 'fixture-output'},
            'data': {'playback': True, 'guidance_refresh': True,
                     'guidance_single_segment': True}}

    def start(self):
        self.c.handle(self.source_cap)
        self.c.handle(self.output_cap)
        return self.c.handle({'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': 'start-message', 'request_id': 'start-request',
            'session_id': 'fixture-session', 'timestamp_mono_ms': 1010,
            'deadline_mono_ms': 1110, 'clock_id': 'fixture-clock',
            'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
            'data': {'action': 'start_guidance', 'utterance_id': 'fixture-utterance',
                     'final_transcript': '开始引导', 'asr_stage': 'final',
                     'source_kind': 'synthetic_fixture', 'user_confirmed': True,
                     'target_ref': {'kind': 'local'}}})

    def scene(self, when=1020, seq=1):
        return {'schema_version': 'interaction.v0.1', 'type': 'scene.result',
            'status': 'ok', 'evidence_mode': 'synthetic', 'clock_id': 'fixture-clock',
            'timestamp_mono_ms': when,
            'producer': {'role': 'test_fixture', 'instance_id': 'fixture-source'},
            'data': {'state_id': 'risk-1', 'risk_segment_id': 'risk-1',
                     'source_epoch': 1, 'sequence': seq,
                     'observed_mono_ms': when, 'valid_until_mono_ms': when + 500,
                     'coordinate_frame': 'camera_relative',
                     'navigation': {'decision': 'stop', 'movement_permission': False,
                                    'speech_fact': '前下方有凸起，请停下。'}}}

    def test_bound_fixture_scene_refresh_and_interaction_receipt(self):
        started = self.start()
        self.assertTrue(next(x for x in started if x['type'] == 'control.result')['data']['accepted'])
        self.assertEqual(self.c.mode, 'active_local')
        first = next(x for x in self.c.handle(self.scene()) if x['type'] == 'guidance.event')
        update = next(x for x in self.c.handle(self.scene(1086, 2)) if x['type'] == 'guidance.event')
        self.assertEqual(update['data']['event_id'], first['data']['event_id'])
        self.assertTrue(update['data']['refresh'])
        self.assertEqual(update['producer']['role'], 'test_fixture')
        self.assertEqual(update['evidence_mode'], 'synthetic')
        receipt = {'schema_version': 'interaction.v0.1', 'type': 'playback.status',
            'evidence_mode': 'synthetic', 'clock_id': 'fixture-clock',
            'timestamp_mono_ms': 1100,
            'producer': {'role': 'interaction', 'instance_id': 'fixture-output'},
            'data': {'source_event_id': first['data']['event_id'],
                     'utterance_id': 'fixture-utterance', 'segment_index': 0,
                     'priority': 'emergency', 'state': 'completed',
                     'occurred_mono_ms': 1100}}
        self.c.handle(receipt)
        self.assertTrue(self.c.events[first['data']['event_id']]['terminal_confirmed'])
        wrong = {**receipt, 'producer': {'role': 'test_fixture',
                                        'instance_id': 'fixture-output'}}
        with self.assertRaises(ValueError):
            self.c.handle(wrong)

    def test_wrong_source_clock_or_missing_handshake_rejected(self):
        with self.assertRaises(ValueError):
            self.c.handle(self.scene())
        with self.assertRaises(ValueError):
            self.c.handle(self.output_cap)
        self.start()
        for change in ({'clock_id': 'wrong-clock'},
                       {'producer': {'role': 'test_fixture', 'instance_id': 'other'}},
                       {'evidence_mode': 'live'}):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    self.c.handle({**self.scene(), **change})

    def test_source_clock_change_revokes_old_output_binding(self):
        self.start()
        changed = {**self.source_cap, 'clock_id': 'new-clock', 'timestamp_mono_ms': 1100}
        self.c.handle(changed)
        self.assertFalse(self.c.output_connected)
        self.assertIsNone(self.c.output_instance)
        with self.assertRaises(ValueError):
            self.c.handle({**self.output_cap, 'timestamp_mono_ms': 1100})


if __name__ == '__main__':
    unittest.main()

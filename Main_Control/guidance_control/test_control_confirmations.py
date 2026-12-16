"""控制确认只表示任务状态；真实停声仍由独立回执决定。"""

import unittest

from control import GuidanceControl


class ControlConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.c = GuidanceControl(instance_id='confirm-main', fixture_mode=True)
        for role, instance, data in (
            ('test_fixture', 'confirm-source', {'scene_state': True}),
            ('interaction', 'confirm-output', {'playback': True})):
            self.c.handle({'schema_version': 'interaction.v0.1',
                'type': 'capabilities.result', 'status': 'ok',
                'timestamp_mono_ms': 1000, 'evidence_mode': 'synthetic',
                'clock_id': 'confirm-clock',
                'producer': {'role': role, 'instance_id': instance}, 'data': data})
        self.c.handle(self.intent('start_guidance', 1010))

    def intent(self, action, when, *, request_id=None, transcript=None):
        utterance = {'start_guidance': '开始引导', 'pause_guidance': '暂停',
                     'resume_guidance': '继续', 'end_guidance': '结束'}[action]
        req = request_id or f'{action}-{when}'
        return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
                'message_id': f'msg-{req}', 'request_id': req,
                'session_id': 'confirm-session', 'timestamp_mono_ms': when,
                'deadline_mono_ms': when + 100, 'clock_id': 'confirm-clock',
                'evidence_mode': 'synthetic',
                'producer': {'role': 'test_fixture', 'instance_id': 'fixture-user'},
                'data': {'action': action, 'utterance_id': f'utt-{req}',
                         'source_kind': 'synthetic_fixture', 'asr_stage': 'final',
                         'final_transcript': transcript or utterance,
                         'user_confirmed': True, 'target_ref': {'kind': 'local'}}}

    def risk(self, when, seq, *, epoch=1):
        return {'schema_version': 'interaction.v0.1', 'type': 'scene.result',
                'status': 'ok', 'timestamp_mono_ms': when,
                'evidence_mode': 'synthetic', 'clock_id': 'confirm-clock',
                'producer': {'role': 'test_fixture', 'instance_id': 'confirm-source'},
                'data': {'state_id': f'risk-{epoch}', 'risk_segment_id': f'risk-{epoch}',
                         'source_epoch': epoch, 'sequence': seq,
                         'observed_mono_ms': when, 'valid_until_mono_ms': when + 500,
                         'coordinate_frame': 'camera_relative',
                         'navigation': {'decision': 'stop', 'movement_permission': False,
                                        'speech_fact': '前下方有凸起，请停下。'}}}

    @staticmethod
    def typed(rows, typ):
        return [x for x in rows if x['type'] == typ]

    def test_pause_and_end_each_confirm_once_without_claiming_stop(self):
        risk = self.typed(self.c.handle(self.risk(1020, 1)), 'guidance.event')[0]
        paused = self.c.handle(self.intent('pause_guidance', 1030))
        cancels = self.typed(paused, 'output.cancel')
        info = self.typed(paused, 'guidance.event')
        result = self.typed(paused, 'control.result')[0]['data']
        self.assertEqual(len(cancels), 1)
        self.assertEqual(cancels[0]['data']['target_event_id'], risk['data']['event_id'])
        self.assertEqual([(x['data']['priority'], x['data']['text']) for x in info],
                         [('information', '已暂停。')])
        self.assertEqual((result['actual_mode'], result['operation_state']),
                         ('paused', 'completed'))
        self.assertTrue(result['output_cancel_pending'])
        self.assertEqual(result['output_stop'], 'unknown')
        self.assertFalse(self.typed(self.c.handle(self.intent('pause_guidance', 1040)),
                                    'guidance.event'))
        self.assertFalse(self.typed(self.c.handle(self.risk(1050, 2)), 'guidance.event'))
        ended = self.c.handle(self.intent('end_guidance', 1060))
        self.assertEqual([x['data']['text'] for x in self.typed(ended, 'guidance.event')],
                         ['已结束。'])
        self.assertEqual(self.typed(ended, 'control.result')[0]['data']['actual_mode'], 'idle')
        self.assertEqual(self.typed(ended, 'control.result')[0]['data']['output_stop'], 'unknown')
        self.assertFalse(self.typed(self.c.handle(self.intent('end_guidance', 1070)),
                                    'guidance.event'))

    def test_resume_after_confirmed_cancel_announces_observation_then_danger_preempts(self):
        self.c.handle(self.risk(1020, 1))
        paused = self.c.handle(self.intent('pause_guidance', 1030))
        cancel = self.typed(paused, 'output.cancel')[0]
        acknowledged = self.c.handle({'schema_version': 'interaction.v0.1',
            'type': 'output.cancel.result', 'status': 'ok',
            'timestamp_mono_ms': 1040, 'evidence_mode': 'synthetic',
            'clock_id': 'confirm-clock', 'request_id': cancel['request_id'],
            'reply_to': cancel['message_id'],
            'producer': {'role': 'interaction', 'instance_id': 'confirm-output'},
            'data': {'target_event_id': cancel['data']['target_event_id'],
                     'device_stopped': True, 'queue_cleared': True,
                     'background_compute_exited': False}})
        self.assertFalse(self.typed(acknowledged, 'guidance.event'))
        self.assertFalse(self.c.pending_pause)
        resumed = self.c.handle(self.intent('resume_guidance', 1050))
        self.assertEqual([x['data']['text'] for x in self.typed(resumed, 'guidance.event')],
                         ['已继续，正在重新确认。'])
        self.assertTrue(self.typed(resumed, 'control.result')[0]['data']['observation_only'])
        danger = self.c.handle(self.risk(1060, 3, epoch=2))
        self.assertEqual(len([x for x in self.typed(danger, 'guidance.event')
                              if x['data']['priority'] == 'emergency']), 1)
        self.assertTrue(self.typed(danger, 'output.cancel'))

    def test_invalid_or_disconnected_intent_never_fakes_audio_confirmation(self):
        stale = self.intent('pause_guidance', 1030)
        stale['deadline_mono_ms'] = 1030
        self.assertFalse(self.typed(self.c.handle(stale), 'guidance.event'))
        negated = self.intent('pause_guidance', 1040, transcript='不要暂停')
        self.assertFalse(self.typed(self.c.handle(negated), 'guidance.event'))
        self.c.handle({'type': 'guidance.output_connection',
                       'timestamp_mono_ms': 1050,
                       'producer': {'role': 'test_fixture', 'instance_id': 'confirm-main'},
                       'clock_id': 'confirm-clock', 'data': {'connected': False}})
        paused = self.c.handle(self.intent('pause_guidance', 1060))
        self.assertTrue(self.typed(paused, 'control.result')[0]['data']['accepted'])
        self.assertFalse(self.typed(paused, 'guidance.event'))
        self.assertEqual(self.typed(paused, 'control.result')[0]['data']['output_stop'], 'unknown')

    def test_future_never_dispatched_claim_is_rejected_before_mutation(self):
        event = self.c._guidance(1020, '停！', 'emergency', 'risk', 1520)
        claim = {'schema_version': 'main-local-delivery.v1',
            'type': 'guidance.delivery.status',
            'producer': {'role': 'test_fixture', 'instance_id': 'confirm-main'},
            'clock_id': 'confirm-clock', 'evidence_mode': 'synthetic',
            'timestamp_mono_ms': 1030,
            'data': {'event_id': event['data']['event_id'],
                     'message_id': event['message_id'], 'request_id': None,
                     'state': 'never_dispatched'}}
        with self.assertRaises(ValueError):
            self.c.note_never_dispatched(claim)
        self.assertFalse(self.c.events[event['data']['event_id']].get('never_dispatched'))


if __name__ == '__main__':
    unittest.main()

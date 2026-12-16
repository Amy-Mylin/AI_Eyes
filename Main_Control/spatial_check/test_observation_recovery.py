"""主动恢复语义的独立软件回归，不代替盒端或佩戴现场验收。"""

import unittest

from observation_recovery import ObservationRecovery


class ObservationRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.recovery = ObservationRecovery()

    def frame(self, seq, **changes):
        row = {'session': 'walk-1', 'epoch': 1, 'seq': seq,
               'observedNs': seq * 100_000_000,
               'nowNs': seq * 100_000_000 + 10_000_000,
               'sourceRef': f'camera:1:{seq}', 'rawState': 'unknown'}
        row.update(changes)
        return self.recovery.update(row)

    def test_confirmed_block_same_frame_overrides_retry_and_cue(self):
        first = self.frame(1, lowQualityReason='blur')
        self.assertEqual(first['recoveryState'], 'automatic_retry')
        blocked = self.frame(2, rawState='confirmed_blocked', rawStopRequired=True,
                             lowQualityReason='blur')
        self.assertEqual(blocked['recoveryState'], 'blocked')
        self.assertTrue(blocked['stopRequired'])
        self.assertEqual(blocked['cueKind'], 'blocked')
        self.assertIsNone(blocked['request'])
        self.assertIsNone(self.frame(3, rawState='blocked')['cue'])

    def test_one_real_retry_then_specific_look(self):
        first = self.frame(1, lowQualityReason='exposure', missingArea='foot')
        request_id = first['request']['requestId']
        self.assertEqual(self.frame(2, lowQualityReason='exposure')['recoveryState'],
                         'awaiting_observation')
        failed = self.frame(3, lowQualityReason='exposure', missingArea='foot',
                            attemptResult={'requestId': request_id, 'status': 'failed'})
        self.assertEqual(failed['recoveryState'], 'request_look_down')
        self.assertIn('脚前地面', failed['cue'])
        self.assertIsNone(self.frame(4, lowQualityReason='exposure', missingArea='foot')['cue'])
        self.assertIsNone(self.frame(4, lowQualityReason='exposure')['request'])

    def test_retry_not_cleared_by_clear_label_without_real_result(self):
        first = self.frame(1, lowQualityReason='blur')
        self.assertEqual(self.frame(2, rawState='clear')['recoveryState'],
                         'awaiting_observation')
        self.assertTrue(self.frame(3, rawState='clear')['stopRequired'])
        good = self.frame(4, rawState='clear', attemptResult={
            'requestId': first['request']['requestId'], 'status': 'completed',
            'qualityRecovered': True, 'sourceRef': 'camera:1:4',
            'observedNs': 400_000_000})
        self.assertEqual(good['recoveryState'], 'idle')
        self.assertFalse(good['stopRequired'])

    def test_false_or_old_attempt_cannot_clear(self):
        first = self.frame(1, lowQualityReason='blur')
        bad = self.frame(2, attemptResult={
            'requestId': first['request']['requestId'], 'status': 'completed',
            'qualityRecovered': True, 'sourceRef': 'camera:1:1',
            'observedNs': 100_000_000}, missingArea='exit')
        self.assertEqual(bad['recoveryState'], 'request_look_down')
        self.assertIn('通道出口', bad['cue'])
        self.assertTrue(bad['stopRequired'])

    def test_unknown_look_cues_are_deduplicated_by_area(self):
        a = self.frame(1, missingArea='foot')
        self.assertIn('脚前', a['cue'])
        self.assertIsNone(self.frame(2, missingArea='foot')['cue'])
        self.assertIn('通道侧边', self.frame(3, missingArea='side')['cue'])
        self.assertIn('通道出口', self.frame(4, missingArea='exit')['cue'])

    def test_local_facts_keep_own_source_and_deadline(self):
        facts = [
            {'kind': 'obstacle', 'sourceRef': 'camera:1:2', 'observedNs': 200_000_000,
             'session': 'walk-1',
             'deadlineNs': 350_000_000, 'epoch': 1, 'distanceM': 1.2},
            {'kind': 'left_gap', 'sourceRef': 'depth:1:0', 'observedNs': 0,
             'deadlineNs': 50_000_000, 'epoch': 1, 'session': 'walk-1'},
            {'kind': 'right_gap', 'sourceRef': 'depth:1:1', 'observedNs': 100_000_000,
             'deadlineNs': 900_000_000, 'epoch': 1, 'session': 'walk-1'},
        ]
        out = self.frame(2, localFacts=facts, missingArea='exit')
        self.assertEqual([f['kind'] for f in out['localFacts']], ['obstacle'])
        self.assertEqual(out['localFacts'][0]['deadlineNs'], 350_000_000)
        self.assertTrue(out['stopRequired'])
        later = self.frame(4, localFacts=facts)
        self.assertEqual(later['localFacts'], [])

    def test_stale_frame_clears_pending_and_epoch_resets(self):
        self.frame(1, lowQualityReason='blur')
        stale = self.frame(2, observedNs=100_000_000, nowNs=700_000_000)
        self.assertEqual(stale['recoveryState'], 'awaiting_observation')
        self.assertEqual(stale['cueKind'], 'stale')
        self.assertIsNone(stale['request'])
        # 旧片段的补测次数不会因断流重置。
        self.assertIsNone(self.frame(3, lowQualityReason='blur')['request'])
        new_epoch = self.frame(1, epoch=2, sourceRef='camera:2:1',
                               lowQualityReason='blur')
        self.assertEqual(new_epoch['recoveryState'], 'automatic_retry')
        delayed = self.frame(4, epoch=1, sourceRef='camera:1:4', rawState='clear')
        self.assertTrue(delayed['stopRequired'])
        self.assertEqual(delayed['recoveryState'], 'automatic_retry')

    def test_pause_stop_resume_require_new_observation(self):
        self.frame(1, missingArea='foot')
        pause = self.frame(1, command='pause')
        self.assertEqual(pause['cue'], '已暂停。')
        self.assertIsNone(self.frame(2, rawState='blocked')['cue'])
        self.assertIsNone(self.frame(2, command='pause')['cue'])
        resume = self.frame(2, command='resume')
        self.assertEqual(resume['recoveryState'], 'awaiting_observation')
        self.assertTrue(self.frame(1, rawState='clear')['stopRequired'])
        self.assertIn('脚前', self.frame(3, missingArea='foot')['cue'])
        self.assertEqual(self.frame(3, command='stop')['cue'], '已结束。')
        self.assertIsNone(self.frame(4, command='stop')['cue'])
        self.assertEqual(self.frame(5, rawState='clear')['recoveryState'], 'ended')

    def test_clear_label_with_missing_region_does_not_release(self):
        out = self.frame(1, rawState='clear', missingArea='foot')
        self.assertTrue(out['stopRequired'])
        self.assertEqual(out['recoveryState'], 'request_look_down')
        self.assertIn('脚前', out['cue'])

    def test_pause_then_explicit_stop_confirms_once(self):
        self.frame(1, lowQualityReason='blur')
        paused = self.frame(1, command='pause')
        self.assertEqual(paused['cue'], '已暂停。')
        self.assertIsNotNone(paused['cancelRequestId'])
        ended = self.frame(1, command='stop')
        self.assertEqual(ended['cue'], '已结束。')
        self.assertEqual(ended['recoveryState'], 'ended')

    def test_cane_ack_and_direction_fact_do_not_clear_unknown(self):
        self.frame(1, missingArea='foot')
        ack = self.frame(2, command='cane_ack', rawState='clear')
        self.assertTrue(ack['stopRequired'])
        self.assertEqual(ack['recoveryState'], 'request_look_down')
        fact = {'kind': 'left_gap', 'direction': 'left', 'sourceRef': 'camera:1:3',
                'session': 'walk-1', 'epoch': 1, 'observedNs': 300_000_000,
                'deadlineNs': 600_000_000}
        out = self.frame(3, localFacts=[fact], missingArea='exit')
        self.assertEqual(out['localFacts'][0]['direction'], 'left')
        self.assertTrue(out['stopRequired'])

    def test_detector_reason_is_not_limited_to_fixed_vocabulary(self):
        out = self.frame(1, lowQualityReason='曝光不足')
        self.assertEqual(out['recoveryState'], 'automatic_retry')
        self.assertEqual(out['request']['reason'], '曝光不足')

    def test_fact_must_match_current_source_and_observation(self):
        base = {'kind': 'obstacle', 'session': 'walk-1', 'epoch': 1,
                'sourceRef': 'camera:1:1', 'observedNs': 100_000_000,
                'deadlineNs': 400_000_000}
        mismatched_source = dict(base, sourceRef='other:1:1')
        mismatched_time = dict(base, observedNs=90_000_000)
        missing_session = {k: v for k, v in base.items() if k != 'session'}
        out = self.frame(1, localFacts=[base, mismatched_source,
                                        mismatched_time, missing_session])
        self.assertEqual(out['localFacts'], [base])

    def test_camera_terminal_failures_go_to_look(self):
        for status in ('reverted', 'unsupported', 'aborted'):
            recovery = ObservationRecovery()
            first = recovery.update({'session': status, 'epoch': 1, 'seq': 1,
                'observedNs': 100_000_000, 'nowNs': 110_000_000,
                'sourceRef': f'{status}:1:1', 'rawState': 'unknown',
                'lowQualityReason': 'exposure'})
            out = recovery.update({'session': status, 'epoch': 1, 'seq': 2,
                'observedNs': 200_000_000, 'nowNs': 210_000_000,
                'sourceRef': f'{status}:1:2', 'rawState': 'unknown',
                'missingArea': 'exit', 'attemptResult': {
                    'requestId': first['request']['requestId'], 'status': status}})
            self.assertEqual(out['recoveryState'], 'request_look_down')
            self.assertIn('出口', out['cue'])

    def test_held_risk_stops_without_new_confirmed_block_cue(self):
        self.frame(1, rawState='blocked')
        held = self.frame(2, rawState='held', rawStopRequired=True)
        self.assertTrue(held['stopRequired'])
        self.assertEqual(held['recoveryState'], 'blocked')
        self.assertIsNone(held['cue'])
        self.assertIsNone(held['request'])


if __name__ == '__main__':
    unittest.main()

"""固定参数恢复票反例：原全ROI分母、当前近物、旧帧和失效不能变为恢复。"""

import unittest
from unittest.mock import patch

import numpy as np

from classroom_recovery import RecoveryTrend, RecoveryVotes, reference_quality
from classroom_runner import BoxMonitor, change_metrics


class RecoveryTests(unittest.TestCase):
    def prepare(self, depth=2000, unstable=False):
        base = np.full((40, 40), depth, dtype=np.float32)
        def source(seq, mm):
            return {'mm': mm.copy(), 'id': {'seq': seq, 'epoch': 1,
                    'observed_ns': seq * 100_000_000,
                    'deadline_ns': seq * 100_000_000 + 500_000_000}}
        ten = [source(i, base) for i in range(10)]
        if unstable:
            for i, item in enumerate(ten):
                item['mm'][:, :12] = depth + (400 if i % 2 else -400)
        five = [source(i+10, base) for i in range(5)]
        quality = reference_quality(base, [0, 0, 40, 40], ten, five)
        return base, quality

    def feed(self, votes, current, seq, observed, epoch=1, now=None):
        return votes.update(current, seq=seq, epoch=epoch, observed_ns=observed,
            now_ns=observed if now is None else now,
            raw_metrics=change_metrics(current, votes.baseline, votes.roi),
            pair={'gap_px': 30}, blocked=False)

    def test_two_of_three_and_current_near_component_veto(self):
        base, quality = self.prepare()
        self.assertEqual(quality['reference_pixels'], 1600)
        votes = RecoveryVotes(base, [0, 0, 40, 40], quality)
        for seq in (1, 2):
            result = self.feed(votes, base, seq, seq * 100_000_000)
            self.assertFalse(result['eligible'])
        current = base.copy()
        current[0:8, 0:9] = 1600  # 连片4.5%，raw near<6%，旧两帧不可洗掉当前障碍。
        result = self.feed(votes, current, 3, 300_000_000)
        self.assertTrue(result['eligible'])
        self.assertLess(result['raw_metrics']['new_near_fraction'], .06)
        self.assertGreaterEqual(result['largest_current_near_component_fraction'], .04)
        self.assertNotEqual(result['reason'], '恢复票满足原清楚阈值')

    def test_six_to_four_metres_and_missing_or_noisy_reference(self):
        base, quality = self.prepare(6000)
        votes = RecoveryVotes(base, [0, 0, 40, 40], quality)
        self.feed(votes, base, 1, 100_000_000)
        self.feed(votes, base, 2, 200_000_000)
        result = self.feed(votes, np.full((40, 40), 4000, np.float32), 3, 300_000_000)
        self.assertGreaterEqual(result['raw_metrics']['new_near_fraction'], .12)
        self.assertNotEqual(result['reason'], '恢复票满足原清楚阈值')
        bad = base.copy()
        bad[:, :12] = 0
        self.assertLess(self.feed(votes, bad, 4, 400_000_000)['voted_return_fraction'], .75)
        _, unstable = self.prepare(6000, unstable=True)
        self.assertLess(unstable['stable_reference_pixels'], unstable['reference_pixels'])
        self.assertEqual(unstable['reference_pixels'], 1600)

    def test_unstable_ray_requires_current_and_one_previous_return(self):
        base, quality = self.prepare(2000, unstable=True)
        votes = RecoveryVotes(base, [0, 0, 40, 40], quality)
        bad = base.copy()
        bad[:, :12] = 2600
        self.feed(votes, base, 1, 100_000_000)
        self.feed(votes, bad, 2, 200_000_000)
        result = self.feed(votes, base, 3, 300_000_000)
        self.assertEqual(result['unstable_return_pixels'], 40 * 12)
        self.assertEqual(result['voted_return_fraction'], 1.0)
        result = self.feed(votes, bad, 4, 400_000_000)
        self.assertEqual(result['unstable_return_pixels'], 0)

    def test_duplicate_epoch_and_exact_deadline_have_no_vote(self):
        base, quality = self.prepare()
        votes = RecoveryVotes(base, [0, 0, 40, 40], quality)
        self.feed(votes, base, 1, 100_000_000)
        self.feed(votes, base, 2, 200_000_000)
        self.assertFalse(self.feed(votes, base, 2, 200_000_000)['eligible'])
        self.feed(votes, base, 3, 300_000_000)
        self.assertFalse(self.feed(votes, base, 4, 400_000_000, epoch=2)['eligible'])
        votes = RecoveryVotes(base, [0, 0, 40, 40], quality)
        self.feed(votes, base, 1, 100_000_000)
        self.feed(votes, base, 2, 200_000_000)
        result = self.feed(votes, base, 3, 300_000_000, now=600_000_000)
        self.assertFalse(result['eligible'])
        self.assertEqual(result['earliest_deadline_ns'], 600_000_000)

    def test_candidate_deadline_is_earliest_of_three_sources(self):
        monitor = BoxMonitor('synthetic-source', 1, recovery_mode=True)
        raw = np.full((480, 640), 2000, dtype=np.uint16)
        pair = {'gap_px': 100, 'span_px': [293, 261, 426, 261]}
        with patch('classroom_runner.visible_pair', return_value=pair):
            for seq in range(1, 40):
                observed = 1_000_000_000 + seq * 100_000_000
                result = monitor.update(raw, .001, seq, observed, now_ns=observed)
                if result['candidate']:
                    self.assertEqual(result['candidate']['valid_until_ns'], observed + 300_000_000)
                    self.assertEqual(result['decision_deadline_ns'], observed + 300_000_000)
                    self.assertEqual(len(result['recovery_metrics']['sources']), 3)
                    break
            else:
                self.fail('稳定合成源没有形成带三来源期限的候选')

    def test_expired_recovery_history_does_not_shorten_fresh_stop_or_unknown(self):
        base = np.full((480, 640), 2000, np.float32)
        roi = [200, 200, 240, 240]
        quality = {'mask': np.ones((40, 40), bool), 'reference_pixels': 1600,
                   'stable_reference_pixels': 1600, 'unstable_reference_pixels': 0}
        pair = {'gap_px': 100, 'span_px': [293, 261, 426, 261]}
        with patch('classroom_runner.visible_pair', return_value=pair):
            for stopped in (False, True):
                monitor = BoxMonitor('expiry-fixture', 1, recovery_mode=True)
                monitor.baseline, monitor.roi, monitor.baseline_gap = base, roi, 100
                monitor.recovery = RecoveryVotes(base, roi, quality)
                for seq, observed in ((1, 0), (2, 300_000_000)):
                    monitor.update(base.astype(np.uint16), .001, seq, observed,
                                   now_ns=observed)
                monitor.blocked = stopped
                current = base.astype(np.uint16)
                if stopped:
                    current[200:240, 200:240] = 1600
                row = monitor.update(current, .001, 3, 550_000_000,
                                     now_ns=560_000_000)
                self.assertEqual(row['recovery_metrics']['reason'], '最早原观察已到期')
                self.assertEqual(row['state'], 'blocked' if stopped else 'unknown')
                self.assertEqual(row['decision_deadline_ns'], 1_050_000_000)

    def test_weak_holds_original_sources_but_not_deadline_or_confirmation(self):
        trend = RecoveryTrend()
        raw = {'new_near_fraction': .01, 'current_valid_fraction': .90}
        def vote(seq, observed, good=True):
            return {'eligible': True, 'reason': '恢复票满足原清楚阈值' if good else '恢复票仍不足',
                    'voted_near_fraction': .01, 'largest_current_near_component_fraction': 0,
                    'sources': [{'seq': seq-2}, {'seq': seq-1}, {'seq': seq}],
                    'earliest_deadline_ns': observed + 300_000_000}
        for seq, observed in enumerate((0, 100_000_000, 200_000_000, 300_000_000,
                                         400_000_000), 1):
            result = trend.update(vote(seq, observed), observed_ns=observed,
                now_ns=observed, raw_metrics=raw, pair_matches=True,
                current_risk=False, had_confirmed_risk=True)
        self.assertEqual(result['qualified_count'], 5)
        self.assertEqual(result['fifth_ticket_start_ns'], 400_000_000)
        first_sources = result['held_sources']
        weak = trend.update(vote(6, 600_000_000, False), observed_ns=600_000_000,
            now_ns=710_000_000, raw_metrics=raw, pair_matches=True,
            current_risk=False, had_confirmed_risk=True)
        self.assertTrue(weak['neutral_weak'])
        self.assertTrue(weak['output_gap'])
        self.assertEqual(weak['held_sources'], first_sources)
        self.assertEqual(weak['held_deadline_ns'], 700_000_000)
        self.assertEqual(weak['qualified_count'], 5)
        self.assertFalse(weak['ready_new_vote'])
        # 原输出曾过期，但新票原采集仍在前票截止前，评价时自身新鲜。
        fresh = trend.update(vote(7, 680_000_000), observed_ns=680_000_000,
            now_ns=720_000_000, raw_metrics=raw, pair_matches=True,
            current_risk=False, had_confirmed_risk=True)
        self.assertEqual(fresh['qualified_count'], 6)
        self.assertEqual(fresh['fifth_ticket_start_ns'], 400_000_000)
        for seq, observed in enumerate(range(930_000_000, 2_181_000_000, 250_000_000), 8):
            fresh = trend.update(vote(seq, observed), observed_ns=observed,
                now_ns=observed + 10_000_000, raw_metrics=raw, pair_matches=True,
                current_risk=False, had_confirmed_risk=True)
        self.assertFalse(fresh['ready_new_vote'])
        ready = trend.update(vote(14, 2_430_000_000), observed_ns=2_430_000_000,
            now_ns=2_440_000_000, raw_metrics=raw, pair_matches=True,
            current_risk=False, had_confirmed_risk=True)
        self.assertTrue(ready['ready_new_vote'])
        self.assertGreaterEqual(ready['source_span_ns'], 2_000_000_000)

    def test_strong_near_veto_clears_held_trend(self):
        trend = RecoveryTrend()
        vote = {'eligible': True, 'reason': '恢复票满足原清楚阈值',
                'voted_near_fraction': .01, 'largest_current_near_component_fraction': 0,
                'sources': [{'seq': 1}], 'earliest_deadline_ns': 400_000_000}
        raw = {'new_near_fraction': .01, 'current_valid_fraction': .90}
        trend.update(vote, observed_ns=100_000_000, now_ns=100_000_000,
                     raw_metrics=raw, pair_matches=True, current_risk=False,
                     had_confirmed_risk=True)
        bad = dict(vote, voted_near_fraction=.04)
        result = trend.update(bad, observed_ns=200_000_000, now_ns=200_000_000,
            raw_metrics=raw, pair_matches=True, current_risk=False,
            had_confirmed_risk=True)
        self.assertEqual(result['qualified_count'], 0)
        self.assertEqual(result['held_sources'], [])

    def test_old_five_count_cannot_approve_after_source_gap(self):
        base = np.full((480, 640), 2000, np.float32)
        monitor = BoxMonitor('gap-fixture', 1, recovery_mode=True)
        monitor.baseline = base
        monitor.roi = [200, 200, 240, 240]
        monitor.baseline_gap = 100
        monitor.clear_count = 5
        monitor.trend.qualified_count = 5
        monitor.trend.trend_start_ns = 0
        monitor.trend.held = {'sources': [{'seq': 10}], 'deadline_ns': 500_000_000}
        monitor.display.session = monitor.identity
        monitor.display.last_frame = 10
        monitor.display.last_observed_ns = 100_000_000
        class NewVote:
            def update(self, *args, **kwargs):
                return {'eligible': True, 'reason': '恢复票满足原清楚阈值',
                        'voted_near_fraction': 0.0,
                        'largest_current_near_component_fraction': 0.0,
                        'sources': [{'seq': 9}, {'seq': 10}, {'seq': 11}],
                        'earliest_deadline_ns': 900_000_000}
        monitor.recovery = NewVote()
        pair = {'gap_px': 100, 'span_px': [293, 261, 426, 261]}
        with patch('classroom_runner.visible_pair', return_value=pair):
            result = monitor.update(base.astype(np.uint16), .001, 11,
                                    600_000_000, now_ns=610_000_000)
        self.assertEqual(result['recovery_trend']['qualified_count'], 1)
        self.assertEqual(monitor.clear_count, 1)
        self.assertIsNone(result['candidate'])


if __name__ == '__main__':
    unittest.main()

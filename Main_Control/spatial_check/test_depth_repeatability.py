"""深度重复性只提供附加证据；合成点不代表物理障碍验收。"""

import unittest

import numpy as np

from depth_repeatability import DepthRepeatability


STATIC = np.array([[0., 0.2, 1.8], [0.01, 0.2, 1.8],
                   [0.02, 0.2, 1.8]], dtype=float)
CELL = np.array([[3, 5], [3, 5], [3, 5]], dtype=int)


def sample(checker, seq, *, identity='session-a', points=STATIC, cells=CELL,
           host_ms=None, sdk_ms=None, evaluated_ms=None, verdict='空间不足',
           domain='hardware_clock'):
    host_ms = seq * 100 if host_ms is None else host_ms
    sdk_ms = seq * 100 if sdk_ms is None else sdk_ms
    evaluated_ms = host_ms if evaluated_ms is None else evaluated_ms
    return checker.update(identity=identity, frame_seq=seq,
                          host_ns=int(host_ms * 1e6),
                          evaluation_host_ns=int(evaluated_ms * 1e6),
                          sdk_ms=sdk_ms, sdk_domain=domain,
                          blocked_xyz_m=points, voxel_rc=cells,
                          raw_verdict=verdict)


class RepeatabilityTest(unittest.TestCase):
    def test_first_obstacle_stops_then_three_static_frames_repeat(self):
        checker = DepthRepeatability()
        first = sample(checker, 1)
        second = sample(checker, 2)
        third = sample(checker, 3)
        self.assertTrue(first['raw_stop_required'])
        self.assertEqual(first['depth_status'], 'insufficient_samples')
        self.assertEqual(second['depth_status'], 'insufficient_samples')
        self.assertEqual(third['depth_status'], 'repeatable_depth')
        self.assertEqual(third['repeatable_cells_rc'], [[3, 5]])
        self.assertEqual(third['matched_current_point_count'], 3)
        self.assertEqual(third['history_frame_seqs'], [1, 2, 3])
        self.assertFalse(third['movement_permission'])

    def test_moving_points_and_thin_rod_remain_unconfirmed_but_stop(self):
        moving = DepthRepeatability()
        for seq in (1, 2, 3):
            out = sample(moving, seq, points=STATIC + [seq * .1, 0, 0])
        self.assertEqual(out['depth_status'], 'unconfirmed_depth')
        self.assertTrue(out['raw_stop_required'])
        rod = DepthRepeatability()
        for seq in (1, 2, 3):
            out = sample(rod, seq, points=STATIC[:2], cells=CELL[:2])
        self.assertEqual(out['matched_current_point_count'], 2)
        self.assertEqual(out['depth_status'], 'unconfirmed_depth')
        self.assertTrue(out['raw_stop_required'])

    def test_missing_frame_and_new_identity_do_not_continue_old_evidence(self):
        checker = DepthRepeatability()
        sample(checker, 1)
        sample(checker, 2)
        missing = sample(checker, 3, points=np.empty((0, 3)), cells=np.empty((0, 2), dtype=int),
                         verdict='未知')
        self.assertEqual(missing['depth_status'], 'unconfirmed_depth')
        self.assertTrue(missing['raw_stop_required'])
        next_one = sample(checker, 4)
        self.assertEqual(next_one['depth_status'], 'unconfirmed_depth')
        changed = sample(checker, 1, identity='session-b')
        self.assertEqual(changed['depth_status'], 'insufficient_samples')
        self.assertEqual(changed['reset_reason'], 'identity_changed')
        self.assertEqual(changed['history_frame_seqs'], [1])

    def test_old_sequence_rejected_and_history_cleared(self):
        checker = DepthRepeatability()
        sample(checker, 1)
        sample(checker, 2)
        old = sample(checker, 2)
        self.assertEqual(old['depth_status'], 'rejected_frame')
        self.assertEqual(old['history_frame_seqs'], [])
        self.assertTrue(old['raw_stop_required'])
        self.assertEqual(sample(checker, 3)['depth_status'], 'insufficient_samples')

    def test_future_expired_reversed_and_dual_clock_mismatch(self):
        checker = DepthRepeatability()
        future = sample(checker, 1, evaluated_ms=50)
        self.assertFalse(future['frame_accepted'])
        self.assertEqual(future['reset_reason'], 'future_or_expired_frame')
        expired = sample(checker, 2, evaluated_ms=701)
        self.assertFalse(expired['frame_accepted'])
        sample(checker, 3)
        reversed_time = sample(checker, 4, host_ms=250, sdk_ms=400)
        self.assertEqual(reversed_time['reset_reason'], 'clock_reversed')
        sample(checker, 5)
        mismatch = sample(checker, 6, host_ms=600, sdk_ms=700)
        self.assertEqual(mismatch['reset_reason'], 'dual_clock_interval_mismatch')
        self.assertEqual(mismatch['depth_status'], 'insufficient_samples')
        self.assertEqual(mismatch['history_frame_seqs'], [6])

    def test_window_ttl_recent_three_and_clear_never_grants_move(self):
        checker = DepthRepeatability()
        sample(checker, 1, host_ms=0, sdk_ms=0)
        sample(checker, 2, host_ms=300, sdk_ms=300)
        out = sample(checker, 3, host_ms=600, sdk_ms=600)
        self.assertEqual(out['history_frame_seqs'], [2, 3])
        self.assertEqual(out['depth_status'], 'insufficient_samples')
        sample(checker, 4, host_ms=700, sdk_ms=700)
        out = sample(checker, 5, host_ms=800, sdk_ms=800)
        self.assertEqual(out['history_frame_seqs'], [3, 4, 5])
        self.assertEqual(out['depth_status'], 'repeatable_depth')
        checker.clear()
        empty = sample(checker, 6, points=np.empty((0, 3)),
                       cells=np.empty((0, 2), dtype=int), verdict='通过候选')
        self.assertEqual(empty['depth_status'], 'insufficient_samples')
        self.assertFalse(empty['movement_permission'])
        self.assertFalse(sample(checker, 7, points=[], cells=[],
                                verdict='通过候选')['movement_permission'])

    def test_invalid_shapes_and_nonfinite_rejected(self):
        checker = DepthRepeatability()
        with self.assertRaises(ValueError):
            sample(checker, 1, points=np.array([[np.nan, 0, 0]]), cells=np.array([[0, 0]]))
        with self.assertRaises(ValueError):
            sample(checker, 1, cells=np.array([[0, 0]]))
        with self.assertRaises(ValueError):
            sample(checker, 1, verdict='通过候选')


if __name__ == '__main__':
    unittest.main()

"""视角变化、慢移、低关联和停稳重建的定向回归。"""
from pathlib import Path
import unittest

import cv2
import numpy as np

from view_stability import ViewStability


HERE = Path(__file__).resolve().parent
CAPTURE = HERE / 'results' / 'passage_20261113T081304Z_fa6170'


class ViewStabilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(15)
        noise = rng.integers(0, 256, (480, 640), dtype=np.uint8)
        cls.base = cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR)

    def test_recorded_static_45_rgb_has_no_false_motion(self):
        gate = ViewStability()
        events = []
        for file in sorted(CAPTURE.glob('*_rgb.png')):
            events.append(gate.observe(cv2.imread(str(file))))
        self.assertEqual(len(events), 45)
        self.assertTrue(all(not event['moving'] and not event['changed']
                            for event in events))
        self.assertFalse(events[0]['associationReliable'])
        self.assertTrue(all(event['associationReliable'] for event in events[1:]))

    def test_slow_six_raw_pixel_shift_stays_moving_until_eight_still(self):
        gate = ViewStability()
        gate.observe(self.base)
        motion = [gate.observe(np.roll(self.base, 6 * i, axis=1)) for i in range(1, 7)]
        self.assertTrue(all(event['moving'] for event in motion))
        self.assertEqual(sum(event['changed'] for event in motion), 1)
        self.assertTrue(all(not event['settled'] for event in motion))
        still = [gate.observe(np.roll(self.base, 36, axis=1)) for _ in range(8)]
        self.assertTrue(all(event['moving'] and not event['settled']
                            for event in still[:-1]))
        self.assertTrue(still[-1]['settled'])
        self.assertFalse(still[-1]['moving'])

    def test_return_to_original_angle_does_not_reuse_old_anchor(self):
        gate = ViewStability()
        gate.observe(self.base)
        gate.observe(np.roll(self.base, 12, axis=1))
        back = gate.observe(self.base)
        self.assertTrue(back['moving'])
        self.assertFalse(back['settled'])
        still = [gate.observe(self.base) for _ in range(8)]
        self.assertTrue(still[-1]['settled'])
        again = gate.observe(np.roll(self.base, 12, axis=1))
        self.assertTrue(again['changed'])

    def test_subthreshold_steps_trigger_on_cumulative_anchor(self):
        gate = ViewStability()
        gate.observe(self.base)
        events = [gate.observe(np.roll(self.base, 2 * i, axis=1))
                  for i in range(1, 20)]
        self.assertTrue(any(event['changed'] for event in events))
        self.assertTrue(events[-1]['moving'])

    def test_low_texture_and_nonfinite_withdraw_once_then_settle(self):
        gate = ViewStability()
        gate.observe(self.base)
        blank = np.zeros_like(self.base)
        first = gate.observe(blank)
        second = gate.observe(blank)
        self.assertTrue(first['moving'] and first['changed'])
        self.assertFalse(first['associationReliable'])
        self.assertTrue(second['moving'])
        self.assertFalse(second['changed'])
        self.assertFalse(second['associationReliable'])
        bad = self.base.astype('float32')
        bad[0, 0, 0] = np.nan
        self.assertFalse(gate.observe(bad)['associationReliable'])
        gate.observe(self.base)
        events = [gate.observe(self.base) for _ in range(8)]
        self.assertTrue(events[-1]['settled'])

    def test_clear_for_pause_requires_new_reference(self):
        gate = ViewStability()
        gate.observe(self.base)
        self.assertTrue(gate.observe(np.roll(self.base, 12, axis=1))['moving'])
        gate.clear()
        restarted = gate.observe(self.base)
        self.assertFalse(restarted['moving'])
        self.assertFalse(restarted['settled'])
        self.assertTrue(gate.observe(np.roll(self.base, 12, axis=1))['changed'])

    def test_short_stop_then_movement_cannot_settle(self):
        gate = ViewStability()
        gate.observe(self.base)
        moving = np.roll(self.base, 12, axis=1)
        self.assertTrue(gate.observe(moving)['changed'])
        for _ in range(5):
            self.assertTrue(gate.observe(moving)['moving'])
        resumed = np.roll(self.base, 24, axis=1)
        self.assertTrue(gate.observe(resumed)['moving'])
        self.assertFalse(gate.observe(resumed)['settled'])
        still = [gate.observe(resumed) for _ in range(7)]
        self.assertTrue(still[-1]['settled'])

    def test_local_foreground_change_does_not_move_camera(self):
        gate = ViewStability()
        gate.observe(self.base)
        for offset in (8, 16, 24, 32):
            frame = self.base.copy()
            frame[:240, :320] = np.roll(self.base[:240, :320], offset, axis=1)
            event = gate.observe(frame)
            self.assertFalse(event['changed'])
            self.assertFalse(event['moving'])


if __name__ == '__main__':
    unittest.main()

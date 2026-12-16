"""核回放的原时间、独立期限、重复读取和撤销边界。"""

import unittest

from replay_clock import ReplayClock


class ReplayClockTests(unittest.TestCase):
    def test_independent_expiry_and_duplicate_no_renewal(self):
        clock = ReplayClock('recorded-session', 'timestamp_domain.system_time')
        first = clock.publish('perception', 'f1', 1, 1000, 300, 'epoch-1')
        clock.publish('spatial', 'f1', 1, 1000, 500, 'epoch-1')
        clock.advance(1350)
        self.assertFalse(clock.valid('perception'))
        self.assertTrue(clock.valid('spatial'))
        self.assertEqual(clock.publish('perception', 'f1', 1, 1000, 300, 'epoch-1'), first)
        self.assertFalse(clock.valid('perception'))
        clock.advance(1500)
        self.assertFalse(clock.valid('spatial'))

    def test_pause_resume_requires_new_frame(self):
        clock = ReplayClock('recorded-session', 'timestamp_domain.system_time')
        clock.publish('spatial', 'f1', 1, 1000, 500, 'epoch-1')
        clock.pause()
        self.assertFalse(clock.valid('spatial'))
        clock.resume()
        with self.assertRaisesRegex(ValueError, '新的原始帧'):
            clock.publish('spatial', 'f1', 1, 1000, 500, 'epoch-1')
        clock.publish('spatial', 'f2', 2, 1100, 500, 'epoch-1')
        self.assertTrue(clock.valid('spatial'))
        clock.disconnect()
        self.assertFalse(clock.valid('spatial'))

    def test_reference_epoch_reset_revokes_other_state(self):
        clock = ReplayClock('recorded-session', 'timestamp_domain.system_time')
        clock.publish('spatial', 'f1', 1, 1000, 500, 'epoch-1')
        clock.publish('route', 'f1', 1, 1000, 1000, 'epoch-1')
        clock.publish('spatial', 'f2', 2, 1100, 500, 'epoch-2')
        self.assertTrue(clock.valid('spatial'))
        self.assertFalse(clock.valid('route'))

    def test_lost_revokes_before_original_deadline(self):
        clock = ReplayClock('recorded-session', 'timestamp_domain.system_time')
        clock.publish('pose', 'f33', 33, 1000, 700, 'epoch-1')
        clock.advance(1100)
        self.assertTrue(clock.valid('pose'))
        clock.revoke('pose')
        self.assertFalse(clock.valid('pose'))
        clock.publish('route', 'f34', 34, 1100, 700, 'epoch-1')
        clock.set_epoch('epoch-2')
        self.assertFalse(clock.valid('route'))


if __name__ == '__main__':
    unittest.main()

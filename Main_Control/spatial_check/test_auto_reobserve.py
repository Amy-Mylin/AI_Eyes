"""只用模拟 SDK 验证补测时序、画质决策与参数恢复。"""

import unittest

import numpy as np

from auto_reobserve import AutoReobserveSession


class Region:
    def __init__(self, values=(80, 60, 560, 420)):
        self.min_x, self.min_y, self.max_x, self.max_y = values


class RS:
    region_of_interest = Region

    class option:
        enable_auto_exposure = 'ae'


class Sensor:
    def __init__(self, roi=(80, 60, 560, 420), ae=1):
        self.roi = roi
        self.ae = ae
        self.fail_focus = False
        self.writes = []

    def as_roi_sensor(self):
        return self

    def get_region_of_interest(self):
        return Region(self.roi)

    def set_region_of_interest(self, region):
        values = (region.min_x, region.min_y, region.max_x, region.max_y)
        if self.fail_focus and values == (200, 180, 440, 460):
            raise RuntimeError('mock ROI 写入失败')
        self.roi = values
        self.ae = 0  # 模拟 SDK 写 ROI 后的 AE 副作用。
        self.writes.append(('roi', values))

    def supports(self, option):
        return option == 'ae'

    def get_option(self, option):
        return self.ae

    def set_option(self, option, value):
        self.ae = value
        self.writes.append(('ae', value))


ROIS = {'forward': (280, 180, 368, 310),
        'ground': (250, 350, 390, 465)}


def frame(forward_bad=False, ground_bad=False):
    raw = np.full((480, 640), 1200, dtype=np.uint16)
    if forward_bad:
        raw[180:310, 280:324] = 0
    if ground_bad:
        raw[350:465, 250:320] = 0
    return raw


class AutoReobserveTests(unittest.TestCase):
    def session(self, sensor, **kwargs):
        return AutoReobserveSession(sensor, RS, required_rois=ROIS,
                                    baseline_frames=2, warmup_frames=2,
                                    sample_frames=2, request_id='req-1',
                                    source_ref='source-old', **kwargs)

    def feed(self, session, i, raw, age=100_000_000):
        observed = 1_000_000_000 + i * 100_000_000
        return session.feed(raw, source_frame_id=f'frame-{i}',
                            observed_ns=observed, now_ns=observed + age)

    def test_improvement_is_capture_only_and_end_restores(self):
        sensor = Sensor()
        session = self.session(sensor)
        self.assertEqual(session.start()['status'], 'started')
        self.feed(session, 1, frame(forward_bad=True))
        self.assertIsNone(self.feed(session, 2, frame(), age=500_000_001))
        self.assertEqual(self.feed(session, 3, frame(forward_bad=True))['status'],
                         'focus_applied')
        self.assertEqual(sensor.roi, (200, 180, 440, 460))
        self.assertEqual(sensor.ae, 1)
        self.assertIsNone(self.feed(session, 4, frame()))
        self.assertIsNone(self.feed(session, 5, frame()))
        self.assertIsNone(self.feed(session, 6, frame()))
        event = self.feed(session, 7, frame())
        self.assertEqual(event['status'], 'quality_improved')
        self.assertTrue(event['capture_only'])
        self.assertEqual(event['requestId'], 'req-1')
        self.assertEqual(event['sourceRef'], 'source-old')
        self.assertEqual([x['source_frame_id'] for x in event['source_frames']['before']],
                         ['frame-1', 'frame-3'])
        self.assertEqual(session.end()['restoration']['ok'], True)
        self.assertEqual((sensor.roi, sensor.ae), ((80, 60, 560, 420), 1))

    def test_ground_regression_rejects_and_rolls_back(self):
        sensor = Sensor()
        session = self.session(sensor)
        session.start()
        self.feed(session, 1, frame(forward_bad=True))
        self.feed(session, 2, frame(forward_bad=True))
        self.feed(session, 3, frame())
        self.feed(session, 4, frame())
        self.feed(session, 5, frame(ground_bad=True))
        event = self.feed(session, 6, frame(ground_bad=True))
        self.assertEqual(event['status'], 'request_reobserve')
        self.assertTrue(event['restoration']['ok'])
        self.assertLess(event['changes']['ground'], 0)
        self.assertGreater(event['changes']['forward'], 0)
        self.assertEqual((sensor.roi, sensor.ae), ((80, 60, 560, 420), 1))

    def test_unsupported_and_failed_write_restore(self):
        off = Sensor(ae=0)
        unsupported = self.session(off)
        self.assertEqual(unsupported.start()['status'], 'unsupported')
        self.assertTrue(unsupported.end()['restoration']['ok'])
        self.assertEqual(off.writes, [])
        sensor = Sensor()
        sensor.fail_focus = True
        session = self.session(sensor)
        session.start()
        self.feed(session, 1, frame())
        event = self.feed(session, 2, frame())
        self.assertEqual(event['status'], 'request_reobserve')
        self.assertTrue(event['restoration']['ok'])
        self.assertEqual((sensor.roi, sensor.ae), ((80, 60, 560, 420), 1))

    def test_duplicate_expired_and_pause(self):
        sensor = Sensor()
        session = self.session(sensor)
        session.start()
        self.feed(session, 1, frame())
        self.assertIsNone(session.feed(frame(), source_frame_id='frame-1',
                                       observed_ns=1_200_000_000,
                                       now_ns=1_300_000_000))
        self.assertIsNone(self.feed(session, 2, frame(), age=500_000_001))
        self.assertIsNone(self.feed(session, 2, frame(), age=500_000_000))
        self.assertEqual(len(session.before), 1)
        self.assertTrue(session.pause()['restoration']['ok'])
        self.assertIsNone(self.feed(session, 3, frame()))

    def test_source_sequence_regression_aborts_comparison(self):
        sensor = Sensor()
        session = self.session(sensor)
        session.start()
        session.feed(frame(), source_frame_id='a', source_sequence=3,
                     observed_ns=1_000_000_000, now_ns=1_100_000_000)
        event = session.feed(frame(), source_frame_id='b', source_sequence=1,
                             observed_ns=1_100_000_000, now_ns=1_200_000_000)
        self.assertEqual(event['attemptResult'], 'aborted')
        self.assertTrue(event['restoration']['ok'])
        self.assertEqual(sensor.roi, (80, 60, 560, 420))


if __name__ == '__main__':
    unittest.main()

"""佩戴近表面停步候选的假原生深度闭环；无 SDK 或声音设备。"""

import time
import unittest
from unittest.mock import patch

import numpy as np

from front_surface import FrontSurface
from producer import ObstacleContractPlayer
from wearable_stop_runtime import WearableStopRuntime


class WearableStopRuntimeTest(unittest.TestCase):
    def test_true_front_surface_stop_completion_and_far_unlock(self):
        clock = [0]
        source = ObstacleContractPlayer(session='wear-test',
            producer_id='test-main', clock_id='test-clock',
            evidence_mode='synthetic', clock=lambda: clock[0])
        runtime = WearableStopRuntime(FrontSurface(), source=source, scale=.001, epoch=1)
        near = np.full((480, 640), 2400, dtype=np.uint16)
        near[205:275, 300:350] = 800
        far = np.full((480, 640), 2400, dtype=np.uint16)

        def observe(raw, seq):
            observed = seq * 70_000_000
            clock[0] = observed + 1_000_000
            with patch('wearable_stop_runtime.time.monotonic_ns', return_value=clock[0]):
                row = {'state': 'unknown', 'candidate': None}
                result = runtime.observe(raw, None, row, seq=seq,
                    observed_ns=observed, sdk_frame=seq)
            self.assertFalse(result['movementPermission'])
            self.assertFalse(result['footSpaceConfirmed'])
            return result

        for seq in (1, 2):
            self.assertEqual(observe(near, seq)['frontSurface']['status'], 'unknown')
        self.assertEqual(observe(near, 3)['frontSurface']['status'], 'blocked')
        self.assertEqual(len(source.queue.queue), 0)
        observe(near, 4)
        self.assertEqual(len(source.queue.queue), 0)
        self.assertTrue(observe(near, 5)['frontSurface']['dispatchReady'])
        first = source.queue.queue[-1]
        self.assertEqual(first['data']['navigation']['speech_fact'], '停下。')
        self.assertIn(':front_surface:', first['data']['risk_segment_id'])
        self.assertEqual(first['data']['valid_until_mono_ms'], 850)
        self.assertTrue(runtime.mark_completed(source._risk_id, 1, 5))
        observe(near, 6)
        self.assertEqual(len(source.queue.queue), 1)
        for seq in (7, 8):
            observe(far, seq)
        self.assertIn('front_surface', source.completed_independent)
        self.assertTrue(observe(far, 9)['frontSurface']['clearConfirmed'])
        self.assertNotIn('front_surface', source.completed_independent)
        for seq in (10, 11, 12, 13):
            observe(near, seq)
        self.assertTrue(observe(near, 14)['frontSurface']['dispatchReady'])
        self.assertEqual(len(source.queue.queue), 2)
        self.assertNotEqual(source.queue.queue[0]['data']['risk_segment_id'],
                            source.queue.queue[-1]['data']['risk_segment_id'])

    def test_brief_confirmed_near_surface_cannot_start_audio(self):
        clock = [0]
        source = ObstacleContractPlayer(session='brief-test', producer_id='test-main',
            clock_id='test-clock', evidence_mode='synthetic', clock=lambda: clock[0])
        runtime = WearableStopRuntime(FrontSurface(), source=source, scale=.001, epoch=1)
        near = np.full((480, 640), 2400, dtype=np.uint16)
        near[420:450, 300:330] = 900
        far = np.full((480, 640), 2400, dtype=np.uint16)
        for seq in range(1, 11):
            clock[0] = seq * 70_000_000 + 1_000_000
            raw = near if seq < 5 or seq >= 6 else far
            with patch('wearable_stop_runtime.time.monotonic_ns', return_value=clock[0]):
                result = runtime.observe(raw, None, {}, seq=seq,
                    observed_ns=seq * 70_000_000, sdk_frame=seq)
            if seq < 10:
                self.assertEqual(len(source.queue.queue), 0)
            else:
                self.assertTrue(result['frontSurface']['dispatchReady'])
                self.assertEqual(len(source.queue.queue), 1)


if __name__ == '__main__':
    unittest.main()

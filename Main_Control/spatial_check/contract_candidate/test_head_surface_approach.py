"""同锚光学闭合短停的合成正反例，不作现场阈值验收。"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from head_surface_approach import HeadSurfaceApproach


class HeadSurfaceApproachTest(unittest.TestCase):
    def setUp(self):
        self.detector = HeadSurfaceApproach()
        self.cal = {'depth_to_color_matrix': np.eye(4).tolist(),
            'depth': {'fx': 600., 'fy': 600., 'cx': 320., 'cy': 240.},
            'depth_scale_m': .001}
        self.mask = np.zeros((345, 88), dtype=bool)
        self.mask[30:75, 20:55] = True

    def sample(self, seq, t_ms, depth_mm, camera_z, *, status='unknown', mask=True):
        raw = np.full((480, 640), depth_mm, dtype=np.uint16)
        pose_matrix = np.eye(4)
        pose_matrix[2, 3] = camera_z
        source = f's:epoch1:{seq}'
        front = {'status': status, 'session': 's', 'sourceEpoch': 1,
                 'sourceRef': source, 'observedNs': t_ms * 1_000_000}
        if mask:
            front['_overlap_mask'] = self.mask
        pose = {'tracking': 'tracking', 'source_epoch': 1,
                'reference_epoch': 1, 'frame_id': source,
                'T_anchor_camera': pose_matrix.tolist()}
        return self.detector.observe(raw, front, pose, self.cal,
            observed_ns=t_ms * 1_000_000, source_epoch=1)

    def test_closing_surface_activates_and_same_surface_can_finish_after_standing(self):
        self.sample(1, 1000, 1040, 0.)
        self.sample(2, 1200, 1020, .02)
        first = self.sample(3, 1400, 1000, .04, status='blocked')
        self.assertTrue(first['imminent'])
        self.assertGreaterEqual(first['long_window']['surface_agreement'], .85)
        still = self.sample(4, 1460, 1000, .04, status='blocked')
        self.assertTrue(still['imminent'])
        self.assertEqual(still['status'], 'same_near_surface_still_current')
        cleared = self.sample(5, 1520, 1800, .04, status='clear')
        self.assertFalse(cleared['imminent'])

    def test_stationary_or_changed_surface_never_inherits_urgent_permission(self):
        self.sample(1, 1000, 1000, 0.)
        self.sample(2, 1200, 1000, 0.)
        stationary = self.sample(3, 1400, 1000, 0., status='blocked')
        self.assertFalse(stationary['imminent'])
        self.detector.reset()
        self.sample(1, 1000, 1040, 0.)
        self.sample(2, 1200, 1020, .02)
        self.assertTrue(self.sample(3, 1400, 1000, .04,
                                    status='blocked')['imminent'])
        changed = self.sample(4, 1460, 750, .04, status='blocked')
        self.assertFalse(changed['imminent'])
        self.assertEqual(changed['status'], 'near_surface_identity_changed')


if __name__ == '__main__':
    unittest.main()

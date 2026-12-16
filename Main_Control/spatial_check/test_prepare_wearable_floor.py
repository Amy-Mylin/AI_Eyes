"""初始化只核地面几何、原帧身份与独立互验，无设备操作。"""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from prepare_wearable_floor import derive_floor_reference
from connected_bypass_candidate import intrinsics_fingerprint


class WearableFloorTest(unittest.TestCase):
    def test_current_ground_reference_and_incompatible_height(self):
        intr = dict(width=640, height=480, fx=384., fy=384., cx=320., cy=240.,
                    source='合成内参',distortion_model='none',coefficients=[0.,0.,0.,0.,0.])
        y, x = np.indices((480, 640))
        angle = np.deg2rad(35.)
        normal = np.array([0., -np.cos(angle), -np.sin(angle)])
        rays = np.stack(((x-320.)/384., (y-240.)/384., np.ones_like(x)), axis=-1)
        denominator = rays @ normal
        depth = np.divide(-1.6, denominator, out=np.zeros_like(denominator),
                          where=denominator < -1e-6)
        depth[(depth < .1) | (depth >= 8)] = 0
        context = dict(session_id='fixture-session', source_epoch=1, reference_epoch=2,
            source_frame_id='f1', boot_id='fixture-boot', device_serial='fixture-camera',
            depth_intrinsics_sha256=intrinsics_fingerprint(intr), color_intrinsics_sha256='fixture-colour',
            T_anchor_rgb=np.eye(4).tolist(), T_rgb_depth=np.eye(4).tolist())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'depth.png'
            Image.fromarray(np.rint(depth*1000).astype(np.uint16)).save(path)
            result = derive_floor_reference(path, intr, .001, 1.6, context,
                ground_source='合成地面', measurement_source='合成高度')
            self.assertEqual(result['source_frame_id'], 'f1')
            self.assertEqual(result['reference_epoch'], 2)
            self.assertLess(max(result['holdout_p95_m']), .003)
            self.assertAlmostEqual(result['camera_to_world']['height_depth_m'],1.6,places=2)
            with self.assertRaisesRegex(ValueError, '高度'):
                derive_floor_reference(path, intr, .001, 1.2, context,
                    ground_source='合成地面', measurement_source='不相容高度')
            context['boot_id'] = None
            with self.assertRaisesRegex(ValueError, '身份'):
                derive_floor_reference(path,intr,.001,1.6,context,
                    ground_source='合成地面',measurement_source='合成高度')


if __name__ == '__main__':
    unittest.main()

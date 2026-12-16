"""合成平面只检查姿态拟合分支，不代表真实安装标定。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from calibrate_floor import fit_floor


class FloorFitTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / 'z16.png'
        self.intr = {'width': 640, 'height': 480, 'fx': 300, 'fy': 300,
                     'cx': 320, 'cy': 240, 'distortion_model': 'none',
                     'coefficients': [0, 0, 0, 0, 0], 'source': 'synthetic pinhole'}
        self.roi = {'x0': 80, 'y0': 270, 'x1': 560, 'y1': 470}

    def tearDown(self):
        self.folder.cleanup()

    def test_known_height_and_downward_tilt(self):
        yy, _ = np.indices((480, 640))
        tilt = np.deg2rad(10)
        down = (yy - 240) / 300
        denominator = np.cos(tilt) * down + np.sin(tilt)
        depth = np.divide(1.0, denominator, out=np.zeros_like(down), where=denominator > 0.15)
        Image.fromarray(np.clip(np.round(depth * 1000), 0, 65535).astype(np.uint16)).save(self.path)
        result = fit_floor(self.path, self.intr, 0.001, self.roi, 1.0)
        self.assertAlmostEqual(result['height_depth_m'], 1.0, delta=0.02)
        self.assertLess(result['floor_residual_p95_m'], 0.01)

    def test_wall_rejected(self):
        Image.fromarray(np.full((480, 640), 2000, dtype=np.uint16)).save(self.path)
        with self.assertRaises(ValueError):
            fit_floor(self.path, self.intr, 0.001, self.roi, 1.0)

    def test_sparse_points_rejected(self):
        raw = np.zeros((480, 640), dtype=np.uint16)
        raw[300:310, 300:310] = 2000
        Image.fromarray(raw).save(self.path)
        with self.assertRaisesRegex(ValueError, '不足'):
            fit_floor(self.path, self.intr, 0.001, self.roi, 1.0)


if __name__ == '__main__':
    unittest.main()

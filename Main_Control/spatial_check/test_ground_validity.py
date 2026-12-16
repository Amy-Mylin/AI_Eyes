"""合成深度验证有限地面校准区的越界撤销，不涉及现场设备。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from check import inspect
from test_check import scene, settings


class GroundValidityTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        Image.fromarray(scene(())).save(self.root / 'depth.png')

    def tearDown(self):
        self.folder.cleanup()

    def spec(self):
        result = settings('depth.png')
        result['camera_to_world']['ground_validity'] = {
            'source': 'synthetic qualified floor region', 'x_min_m': -0.3,
            'x_max_m': 0.3, 'z_near_m': 1.5, 'z_far_m': 2.0}
        return result

    def test_full_cell_must_be_inside_qualified_region(self):
        spec = self.spec()
        spec['camera_to_world']['ground_validity'].update(x_min_m=-0.275, z_near_m=1.525)
        result = inspect(spec, self.root)
        allowed = np.asarray(result['ground_qualified_cells'])
        self.assertFalse(allowed[0].any())
        self.assertFalse(allowed[:, 2].any())
        self.assertTrue(allowed[2, 4])
        self.assertTrue(np.all(np.asarray(result['grid'])[~allowed] == '未知'))
        self.assertTrue(np.all(np.asarray(result['floor_returns_per_third'])[~allowed] == 0))

    def test_obstacles_outside_region_remain_blocked(self):
        Image.fromarray(scene([(-0.4, -0.1, 2.1, 2.2, 1.6)])).save(self.root / 'depth.png')
        result = inspect(self.spec(), self.root)
        allowed = np.asarray(result['ground_qualified_cells'])
        self.assertTrue(np.any((np.asarray(result['grid']) == '受阻') & ~allowed))
        self.assertIsNone(result['measured_edge_clearance_m'])

    def test_boundary_measurements_stay_in_region(self):
        Image.fromarray(scene([(-0.4, -0.3, 1.8, 2.2, 1.6),
                               (0.3, 0.4, 1.8, 2.2, 1.6)])).save(self.root / 'depth.png')
        plain = settings('depth.png')
        self.assertTrue(inspect(plain, self.root)['boundary_measurements'])
        self.assertFalse(inspect(self.spec(), self.root)['boundary_measurements'])

    def test_invalid_region_rejected(self):
        for changes in ({'x_min_m': 0.4}, {'z_far_m': 1.0}, {'source': ''}, {'x_max_m': True}):
            with self.subTest(changes=changes):
                spec = self.spec()
                spec['camera_to_world']['ground_validity'].update(changes)
                with self.assertRaises(ValueError):
                    inspect(spec, self.root)

    def test_large_metadata_cannot_enlarge_boundary_tolerance(self):
        spec = self.spec()
        expected = inspect(spec, self.root)['ground_qualified_cells']
        spec['camera_to_world']['ground_validity']['sample_count'] = 10**100
        self.assertEqual(inspect(spec, self.root)['ground_qualified_cells'], expected)

    def test_distant_limit_cannot_relax_near_or_lateral_boundary(self):
        spec = self.spec()
        spec['camera_to_world']['ground_validity'].update(
            x_min_m=-0.275, x_max_m=1e20, z_near_m=1.525, z_far_m=1e20)
        allowed = np.asarray(inspect(spec, self.root)['ground_qualified_cells'])
        self.assertFalse(allowed[0].any())
        self.assertFalse(allowed[:, 2].any())
        self.assertTrue(allowed[2, 4])


if __name__ == '__main__':
    unittest.main()

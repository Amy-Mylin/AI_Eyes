"""左右截面比较的合成输入回归；不代表现场量距或通行验收。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from side_space import inspect_side_space, read_depth_png


def synthetic_spec():
    return {
        'schema': 'side-space-input.v1',
        'depth': {
            'source': 'synthetic-depth', 'session': 'synthetic-session',
            'epoch': 'synthetic-epoch', 'frame_id': 1,
            'scale_m': 0.001, 'max_depth_m': 5.0,
            'clock_domain': 'offline_replay',
        },
        'intrinsics': {
            'source': 'synthetic-depth', 'width': 21, 'height': 4,
            'fx': 10.0, 'fy': 10.0, 'cx': 10.0, 'cy': 1.5,
            'distortion_model': 'none', 'coefficients': [0, 0, 0, 0, 0],
        },
        'scope': {
            'source': 'synthetic-depth', 'plane_z_m': 1.0,
            'row_start': 1, 'row_end': 2,
            'inner_lateral_m': 0.1, 'outer_lateral_m': 0.9,
        },
        'clock': {
            'domain': 'offline_replay', 'explicit': True,
            'observed_at_s': 10.0, 'evaluation_at_s': 10.1,
            'valid_until_s': 10.5,
        },
    }


def synthetic_depth():
    return np.full((4, 21), 2000, dtype=np.uint16)


class SideSpaceTest(unittest.TestCase):
    def test_all_blocked_keeps_unsampled_interval(self):
        result = inspect_side_space(synthetic_spec(), np.full((4, 21), 500, dtype=np.uint16))
        self.assertAlmostEqual(result['left']['upper_bound']['width_m'], 0.1)
        self.assertEqual(result['left']['upper_bound']['column_count'], 0)
        self.assertIsNone(result['direction'])

    def test_left_right_swap_and_equal(self):
        spec = synthetic_spec()
        raw = synthetic_depth()
        raw[1:3, 11:18] = 500
        left = inspect_side_space(spec, raw)
        self.assertEqual(left['direction'], 'left')
        self.assertEqual(left['left']['lower_bound']['column_count'], 9)
        self.assertAlmostEqual(left['left']['lower_bound']['width_m'], 0.8)
        self.assertFalse(left['movement_permission'])
        swapped = synthetic_depth()
        swapped[1:3, 4:11] = 500
        self.assertEqual(inspect_side_space(spec, swapped)['direction'], 'right')
        self.assertIsNone(inspect_side_space(spec, synthetic_depth())['direction'])

    def test_unknown_upper_bound_controls_comparison(self):
        spec = synthetic_spec()
        raw = synthetic_depth()
        raw[1:3, 11:20] = 0
        result = inspect_side_space(spec, raw)
        self.assertIsNone(result['direction'])
        self.assertEqual(result['right']['upper_bound']['column_count'], 9)
        raw[1:3, 14:20] = 500
        result = inspect_side_space(spec, raw)
        self.assertEqual(result['direction'], 'left')
        self.assertEqual(result['right']['upper_bound']['column_count'], 3)

    def test_near_object_wins_over_missing_and_cropped_is_unknown(self):
        spec = synthetic_spec()
        raw = synthetic_depth()
        raw[1, 12] = 500
        raw[2, 12] = 0
        result = inspect_side_space(spec, raw)
        self.assertEqual(result['right']['blocked_columns'], 1)
        self.assertEqual(result['right']['unknown_columns'], 0)
        spec['scope']['outer_lateral_m'] = 1.2
        result = inspect_side_space(spec, raw)
        self.assertGreater(result['left']['unknown_columns'], 0)
        self.assertGreater(result['right']['unknown_columns'], 0)
        self.assertIsNone(result['direction'])

    def test_expired_clears_direction_and_clock_mismatch_rejected(self):
        spec = synthetic_spec()
        spec['clock']['evaluation_at_s'] = 10.5
        result = inspect_side_space(spec, synthetic_depth())
        self.assertEqual(result['status'], 'expired')
        self.assertIsNone(result['left'])
        self.assertIsNone(result['direction'])
        spec['clock']['domain'] = 'live'
        with self.assertRaises(ValueError):
            inspect_side_space(spec, synthetic_depth())

    def test_invalid_shape_distortion_identity_and_pixels(self):
        spec = synthetic_spec()
        raw = synthetic_depth()
        with self.assertRaises(ValueError):
            inspect_side_space(spec, raw[:, :-1])
        spec['intrinsics']['coefficients'][0] = 0.1
        with self.assertRaises(ValueError):
            inspect_side_space(spec, raw)
        spec = synthetic_spec()
        spec['depth']['session'] = ''
        with self.assertRaises(ValueError):
            inspect_side_space(spec, raw)
        spec = synthetic_spec()
        spec['scope']['source'] = 'different-depth'
        with self.assertRaises(ValueError):
            inspect_side_space(spec, raw)
        with self.assertRaises(ValueError):
            inspect_side_space(synthetic_spec(), raw.astype(np.int32) + 65535)

    def test_int32_decoded_z16_allowed(self):
        result = inspect_side_space(synthetic_spec(), synthetic_depth().astype(np.int32))
        self.assertEqual(result['left']['lower_bound']['column_count'], 9)

    def test_single_ray_and_non_aligned_physical_roi(self):
        spec = synthetic_spec()
        spec['scope']['inner_lateral_m'] = 0.16
        spec['scope']['outer_lateral_m'] = 0.94
        raw = synthetic_depth()
        raw[1:3, 2:9] = 500
        one_ray = inspect_side_space(spec, raw)['left']['lower_bound']
        self.assertEqual(one_ray['column_count'], 1)
        self.assertEqual(one_ray['width_m'], 0.0)
        raw = synthetic_depth()
        raw[1:3, 12:20] = 0
        result = inspect_side_space(spec, raw)
        self.assertAlmostEqual(result['left']['lower_bound']['width_m'], 0.7)
        self.assertAlmostEqual(result['right']['upper_bound']['width_m'], 0.78)
        self.assertEqual(result['right']['upper_bound']['x_m'], [0.16, 0.94])
        self.assertIsNone(result['direction'])
        raw[1:3, 13:20] = 500
        result = inspect_side_space(spec, raw)
        self.assertAlmostEqual(result['right']['upper_bound']['width_m'], 0.14)
        self.assertEqual(result['direction'], 'left')

    def test_arbitrary_clock_domain_is_rejected(self):
        spec = synthetic_spec()
        spec['depth']['clock_domain'] = 'live'
        spec['clock']['domain'] = 'live'
        with self.assertRaises(ValueError):
            inspect_side_space(spec, synthetic_depth())

    def test_invalid_and_overrange_depth_are_unknown(self):
        raw = synthetic_depth()
        raw[1:3, 11] = 65535
        raw[1:3, 12] = 6000
        raw[1:3, 13] = 100
        result = inspect_side_space(synthetic_spec(), raw)
        self.assertEqual(result['right']['unknown_columns'], 3)
        self.assertEqual(result['right']['blocked_columns'], 0)

    def test_png_z16_round_trip(self):
        raw = synthetic_depth()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'depth.png'
            Image.fromarray(raw).save(path)
            decoded = read_depth_png(path)
        self.assertTrue(np.array_equal(raw, decoded))
        self.assertEqual(inspect_side_space(synthetic_spec(), decoded)['status'], 'inconclusive')


if __name__ == '__main__':
    unittest.main()

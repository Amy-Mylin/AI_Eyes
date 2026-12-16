"""核对裁剪计算与原中位数在实际受检射线上完全相同。"""

import unittest

import numpy as np

from classroom_runner import median_reference_roi
from continuous_box import median_depth


class ReferenceRoiTests(unittest.TestCase):
    def test_same_reference_with_invalid_depth_and_no_input_mutation(self):
        rng = np.random.default_rng(12)
        samples = [rng.integers(0, 10000, size=(48, 64)).astype(np.float32) for _ in range(10)]
        for item in samples:
            item[3:8, 10:15] = 0
            item[12:15, 20:25] = 65535
        original = [item.copy() for item in samples]
        roi = [9, 2, 46, 40]
        full = median_depth(samples)
        cropped = median_reference_roi(samples, roi)
        np.testing.assert_array_equal(cropped[2:40, 9:46], full[2:40, 9:46])
        self.assertTrue(np.isnan(cropped[:2]).all())
        self.assertTrue(np.isnan(cropped[:, :9]).all())
        for before, after in zip(original, samples):
            np.testing.assert_array_equal(before, after)


if __name__ == '__main__':
    unittest.main()

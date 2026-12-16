"""评测口径回归：验证解码、未知忽略及危险误分的分母。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from metrics import quality, read_truth, summarize_quality


class MetricsTests(unittest.TestCase):
    def test_semantic_is_red(self):
        with tempfile.TemporaryDirectory() as directory:
            array = np.zeros((8,8,3),np.uint8)
            array[:,:,0],array[:,:,2] = 3,21
            path = Path(directory)/"mask.png"
            Image.fromarray(array).save(path)
            self.assertTrue(np.all(read_truth(path)==3))

    def test_perfect_with_boundary(self):
        truth = np.full((32,32),3,np.uint8)
        truth[:16] = 7
        pred = np.full((32,32),1,np.uint8)
        pred[:16] = 2
        result = summarize_quality([quality(pred,truth)])
        self.assertEqual(result["miou"],1)
        self.assertEqual(result["boundary_f1_tolerance_3px"],1)
        self.assertEqual(result["candidate_ground_precision"],1)

    def test_obstacle_is_not_ground(self):
        truth = np.full((8,8),20,np.uint8)
        pred = np.ones((8,8),np.uint8)
        result = quality(pred,truth)
        self.assertEqual(result["risk_as_ground"],64)
        self.assertEqual(result["risk_pixels"],64)
        self.assertEqual(result["correct_ground"],0)
        self.assertEqual(result["common_pixels"],0)

    def test_ignore_is_not_ground_truth(self):
        truth = np.zeros((8,8),np.uint8)
        result = quality(np.ones((8,8),np.uint8),truth)
        self.assertEqual(result["predicted_ground_labeled"],0)
        self.assertEqual(result["labeled_pixels"],0)
        self.assertEqual(result["pred_boundary"],0)


if __name__ == "__main__":
    unittest.main()

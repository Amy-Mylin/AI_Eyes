"""真实格组件的完整可见边界与稳定身份；不替代路径证书。"""

import unittest
import numpy as np

from observed_obstacle import ObservedObstacle


class ObservedObstacleTest(unittest.TestCase):
    def spec(self, seq):
        return {'session_id': 'walk-1', 'source_epoch': 1,
                'source_frame_id': f'f{seq}', 'frame_monotonic_s': seq * .1,
                'max_age_s': .5, 'scope': {'left_m': -1., 'near_m': .1,
                                          'cell_m': .1}}

    def grid(self):
        grid = np.full((30, 20), '已观测', dtype='<U3')
        grid[10:13, 9:12] = '受阻'
        return grid

    def test_full_ring_stable_id_and_current_body_sweep(self):
        tracker = ObservedObstacle()
        first = tracker.update({'grid': self.grid().tolist()}, self.spec(1),
            reference_epoch=1, effective_radius_m=.4,
            current_center_xz_m=(0., .5))
        second = tracker.update({'grid': self.grid().tolist()}, self.spec(2),
            reference_epoch=1, effective_radius_m=.4,
            current_center_xz_m=(0., .6))
        self.assertTrue(first['extent_complete'])
        self.assertEqual(first['source_kind'], 'depth_observed_complete_extent')
        self.assertEqual(first['id'], second['id'])
        self.assertTrue(first['intersects_forward_sweep'])
        self.assertFalse(tracker.update({'grid': self.grid().tolist()}, self.spec(3),
            reference_epoch=1, effective_radius_m=.4,
            current_center_xz_m=(.9, .5))['intersects_forward_sweep'])

    def test_unknown_side_neighbor_keeps_partial_extent(self):
        grid = self.grid()
        grid[11, 8] = '未知'
        out = ObservedObstacle().update({'grid': grid.tolist()}, self.spec(1),
            reference_epoch=1, effective_radius_m=.4,
            current_center_xz_m=(0., .5))
        self.assertFalse(out['extent_complete'])
        self.assertEqual(out['source_kind'], 'observed_depth_partial_extent')

    def test_one_zero_depth_frame_withdraws_fact_then_same_raw_object_keeps_id(self):
        tracker = ObservedObstacle()
        first = tracker.update({'grid': self.grid().tolist()}, self.spec(1),
            reference_epoch=1)
        blank = np.full((30,20), '未知', dtype='<U3').tolist()
        self.assertIsNone(tracker.update({'grid': blank}, self.spec(2),
                                         reference_epoch=1))
        resumed = tracker.update({'grid': self.grid().tolist()}, self.spec(3),
            reference_epoch=1)
        self.assertEqual(resumed['id'], first['id'])
        self.assertIsNone(tracker.update({'grid': blank}, self.spec(4),
                                         reference_epoch=1))
        self.assertIsNone(tracker.update({'grid': blank}, self.spec(5),
                                         reference_epoch=1))
        fresh = tracker.update({'grid': self.grid().tolist()}, self.spec(6),
            reference_epoch=1)
        self.assertNotEqual(fresh['id'], first['id'])

    def test_moving_query_thin_tail_requires_original_point_match(self):
        full = np.full((30, 20), '已观测', dtype='<U3')
        full[10:15, 9:14] = '受阻'
        thin = np.full((30, 20), '已观测', dtype='<U3')
        thin[0:1, 9:14] = '受阻'
        later = self.spec(2)
        later['scope'] = {**later['scope'], 'near_m': 1.55}
        tracker = ObservedObstacle()
        before = tracker.update({'grid': full.tolist()}, self.spec(1),
            reference_epoch=1, controlled_single_chair=True)
        after = tracker.update({'grid': thin.tolist()}, later,
            reference_epoch=1, controlled_single_chair=True)
        self.assertNotEqual(before['id'], after['id'])
        old_points = {((x+8192)<<28) | ((y+8192)<<14) | 8192
                      for x in range(10) for y in range(10)}
        self.assertTrue(ObservedObstacle._same_raw_points(
            old_points, old_points, (.4, .4)))
        shifted = {((x+40+8192)<<28) | ((y+8192)<<14) | 8192
                   for x in range(10) for y in range(10)}
        self.assertFalse(ObservedObstacle._same_raw_points(
            old_points, shifted, (.4, .4)))
        tracker = ObservedObstacle()
        before = tracker.update({'grid': full.tolist()}, self.spec(1),
            reference_epoch=1)
        after = tracker.update({'grid': thin.tolist()}, later, reference_epoch=1)
        self.assertNotEqual(before['id'], after['id'])
        other = np.full((30, 20), '已观测', dtype='<U3')
        other[0:1, 1:6] = '受阻'
        later = self.spec(3)
        later['scope'] = {**later['scope'], 'near_m': 1.55}
        new_object = tracker.update({'grid': other.tolist()}, later,
            reference_epoch=1, controlled_single_chair=True)
        self.assertNotEqual(new_object['id'], after['id'])

    def test_outside_controlled_region_cannot_replace_chair_identity(self):
        tracker = ObservedObstacle()
        scene = [-1., 1., 0., 2.]
        first = tracker.update({'grid': self.grid().tolist()}, self.spec(1),
            reference_epoch=1, controlled_scene_bounds=scene)
        self.assertIsNotNone(first)
        far = np.full((30, 20), '已观测', dtype='<U3')
        far[24:27, 9:12] = '受阻'
        self.assertIsNone(tracker.update({'grid': far.tolist()}, self.spec(2),
            reference_epoch=1, controlled_scene_bounds=scene))


if __name__ == '__main__':
    unittest.main()

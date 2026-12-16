"""固定机位单帧直带的合成网格回归，不代表设备或量距验收。"""

import copy
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from fixed_lane import summarize_lanes
from check import inspect
from test_check import scene, settings


def frame(grid, *, verdict='未知', width=0.3, age=0.1):
    return {
        'schema': 'spatial-check-result.v2', 'grid': grid,
        'scope': {'left_m': -0.8, 'right_m': 0.8, 'near_m': 1.5,
                  'far_m': 1.5 + len(grid) * 0.1, 'cell_m': 0.1},
        'body': {'width_m': width, 'height_m': 1.78, 'depth_m': 0.05,
                 'clearance_m': 0.0, 'width_source': '实测',
                 'height_source': '实测', 'depth_source': '实测',
                 'clearance_source': '当前设定'},
        'body_parameters_status': 'complete_provisional',
        'required_width_m': width, 'analysis_height_m': 1.78,
        'verdict': verdict,
        'frame_monotonic_s': 10.0, 'evaluation_monotonic_s': 10 + age,
        'max_age_s': 0.5, 'evaluation_mode': 'offline_replay',
        'age_origin': 'offline_injected',
    }


def rows(*layouts):
    return [re.findall('已观测|受阻|未知', layout) for layout in layouts]


class FixedLaneTest(unittest.TestCase):
    def test_accepts_same_frame_from_check_inspect(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            Image.fromarray(scene([])).save(base / 'depth.png')
            spec = settings('depth.png')
            spec['body']['height_m'] = 1.78
            checked = inspect(spec, base)
        out = summarize_lanes(checked)
        self.assertEqual(out['centered_verdict'], checked['verdict'])
        self.assertEqual(out['checked_z_range_m'], [1.5, 2.3])
        self.assertFalse(out['movement_permission'])

    def test_center_blocked_but_shifted_full_band(self):
        # 两个深度格均为同一段 [0.2, 0.7)，中心处受阻。
        grid = rows('受阻' * 10 + '已观测' * 5 + '受阻',
                    '受阻' * 10 + '已观测' * 5 + '受阻')
        out = summarize_lanes(frame(grid, verdict='空间不足'))
        self.assertEqual(out['centered_verdict'], '空间不足')
        self.assertEqual(out['widest_fully_observed_band']['column_range'], [10, 15])
        self.assertEqual(out['widest_fully_observed_band']['width_m'], 0.5)
        self.assertEqual(out['nearest_fully_observed_body_center']['body_center_x_range_m'], [0.35, 0.55])
        self.assertEqual(out['nearest_fully_observed_body_center']['nearest_zero_offset_m'], 0.35)
        self.assertEqual(out['checked_z_range_m'], [1.5, 1.7])
        self.assertEqual(out['body_center_z_range_m'], [1.525, 1.675])
        self.assertFalse(out['movement_permission'])

    def test_staggered_rows_do_not_join_or_shift_by_row(self):
        grid = rows('已观测' * 5 + '受阻' * 11,
                    '受阻' * 11 + '已观测' * 5)
        out = summarize_lanes(frame(grid))
        self.assertIsNone(out['widest_fully_observed_band'])
        self.assertIsNone(out['widest_unblocked_pending_band'])

    def test_one_row_interrupts_complete_band(self):
        grid = rows('受阻' * 9 + '已观测' * 7,
                    '受阻' * 9 + '已观测' * 3 + '受阻' + '已观测' * 3)
        out = summarize_lanes(frame(grid, width=0.4))
        self.assertEqual(out['widest_fully_observed_band']['width_m'], 0.3)
        self.assertIsNone(out['nearest_fully_observed_body_center'])

    def test_unknown_only_extends_pending_band(self):
        grid = rows('受阻' * 8 + '未知' * 3 + '已观测' * 4 + '受阻',
                    '受阻' * 8 + '未知' * 3 + '已观测' * 4 + '受阻')
        out = summarize_lanes(frame(grid, width=0.6))
        self.assertEqual(out['widest_fully_observed_band']['width_m'], 0.4)
        self.assertIsNone(out['nearest_fully_observed_body_center'])
        self.assertEqual(out['widest_unblocked_pending_band']['width_m'], 0.7)
        self.assertIsNotNone(out['nearest_unblocked_pending_body_center'])
        self.assertEqual(out['centered_verdict'], '未知')

    def test_exact_ten_centimeter_boundary(self):
        grid = rows('受阻' * 10 + '已观测' + '受阻' * 5,
                    '受阻' * 10 + '已观测' + '受阻' * 5)
        out = summarize_lanes(frame(grid, width=0.1))
        self.assertEqual(out['widest_fully_observed_band']['width_m'], 0.1)
        self.assertEqual(out['nearest_fully_observed_body_center']['body_center_x_range_m'], [0.25, 0.25])
        narrower = frame(grid, width=0.10001)
        self.assertIsNone(summarize_lanes(narrower)['nearest_fully_observed_body_center'])

    def test_nearest_feasible_is_not_necessarily_widest(self):
        grid = rows('已观测' * 5 + '受阻' * 3 + '已观测' * 3 + '受阻' * 5,
                    '已观测' * 5 + '受阻' * 3 + '已观测' * 3 + '受阻' * 5)
        out = summarize_lanes(frame(grid, width=0.3))
        self.assertEqual(out['widest_fully_observed_band']['column_range'], [0, 5])
        self.assertEqual(out['nearest_fully_observed_body_center']['support_band']['column_range'], [8, 11])
        self.assertEqual(out['nearest_fully_observed_body_center']['nearest_zero_offset_m'], 0.15)

    def test_expired_and_bad_clock_revoke_geometry(self):
        full = rows('已观测' * 16, '已观测' * 16, '已观测' * 16, '已观测' * 16)
        source = frame(full, verdict='通过候选', age=0.51)
        out = summarize_lanes(source)
        self.assertEqual(out['centered_verdict'], '未知')
        self.assertIsNone(out['widest_fully_observed_band'])
        source = frame(full, verdict='通过候选')
        source['evaluation_mode'] = 'live'
        source['age_origin'] = 'host_monotonic'
        self.assertIsNone(summarize_lanes(source)['nearest_fully_observed_body_center'])

    def test_unknown_verdict_and_grid_mismatch_cannot_upgrade_center(self):
        full = rows('已观测' * 16, '已观测' * 16)
        source = frame(full, verdict='未知')
        self.assertEqual(summarize_lanes(source)['centered_verdict'], '未知')
        source['verdict'] = '通过候选'
        self.assertEqual(summarize_lanes(source)['centered_verdict'], '通过候选')
        source['grid'][0][8] = '未知'
        self.assertEqual(summarize_lanes(source)['centered_verdict'], '未知')

    def test_body_pending_cannot_make_feasible_center(self):
        source = frame(rows('已观测' * 16, '已观测' * 16), verdict='未知')
        source['body_parameters_status'] = 'pending'
        source['required_width_m'] = None
        source['body']['height_m'] = None
        out = summarize_lanes(source)
        self.assertEqual(out['centered_verdict'], '未知')
        self.assertIsNone(out['nearest_fully_observed_body_center'])
        self.assertIsNotNone(out['widest_fully_observed_band'])

    def test_invalid_inputs_rejected(self):
        source = frame(rows('已观测' * 16, '已观测' * 16))
        for change in (
            lambda s: s['grid'][0].pop(),
            lambda s: s['grid'][0].__setitem__(0, '通行'),
            lambda s: s['scope'].__setitem__('cell_m', float('nan')),
            lambda s: s['body'].__setitem__('height_m', float('inf')),
            lambda s: s.__setitem__('analysis_height_m', 0.4),
            lambda s: s.__setitem__('analysis_height_m', 1.77),
            lambda s: s.__setitem__('required_width_m', 0.5),
        ):
            bad = copy.deepcopy(source)
            change(bad)
            with self.assertRaises(ValueError):
                summarize_lanes(bad)


if __name__ == '__main__':
    unittest.main()

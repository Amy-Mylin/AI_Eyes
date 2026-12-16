"""合成光线只验证软件的几何和失效分支，不代表实机或量具验收。"""

import tempfile
import unittest
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from check import inspect


def scene(boxes, camera_height_m=1.0):
    height, width = 480, 640
    yy, xx = np.indices((height, width))
    dx = (xx - 320) / 300
    dy = -(yy - 240) / 300
    depth = np.full((height, width), 5.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        floor_t = np.where(dy < -0.001, -camera_height_m / dy, np.inf)
    depth = np.minimum(depth, floor_t)
    for left, right, near, far, top in boxes:
        # 从镜头沿射线求盒子的首个相交点，确保遮挡后的地面不会被伪造。
        with np.errstate(divide='ignore', invalid='ignore'):
            x1, x2 = np.minimum(left / dx, right / dx), np.maximum(left / dx, right / dx)
        z1 = np.full_like(dx, near)
        z2 = np.full_like(dx, far)
        with np.errstate(divide='ignore', invalid='ignore'):
            y1, y2 = np.minimum((0 - camera_height_m) / dy, (top - camera_height_m) / dy), np.maximum((0 - camera_height_m) / dy, (top - camera_height_m) / dy)
        enter = np.maximum.reduce((x1, z1, y1))
        leave = np.minimum.reduce((x2, z2, y2))
        depth = np.where((enter > 0) & (enter <= leave), np.minimum(depth, enter), depth)
    return np.clip(np.round(depth * 1000), 0, 65534).astype(np.uint16)


def settings(filename):
    return {
        'schema': 'spatial-check-input.v1',
        'depth': {'png': filename, 'scale_m': 0.001, 'source': '合成光线'},
        'intrinsics': {'width': 640, 'height': 480, 'fx': 300, 'fy': 300,
                       'cx': 320, 'cy': 240, 'distortion_model': 'none',
                       'coefficients': [0, 0, 0, 0, 0], 'source': '合成针孔'},
        'camera_to_world': {'matrix': [[-1, 0, 0, 0], [0, -1, 0, 1],
                                       [0, 0, 1, 0], [0, 0, 0, 1]],
                            'source': '合成安装'},
        'scope': {'left_m': -0.4, 'right_m': 0.4, 'near_m': 1.5,
                  'far_m': 2.3, 'cell_m': 0.05, 'cell_source': 'synthetic provisional grid',
                  'source': '合成有限通道'},
        'body': {'width_m': 0.4, 'height_m': 1.6, 'depth_m': 0.3, 'clearance_m': 0.05,
                 'source': '合成占用示例', 'width_source': '合成', 'height_source': '合成',
                 'depth_source': '合成', 'clearance_source': '合成'},
        'frame_monotonic_s': 10, 'evaluation_monotonic_s': 10.1,
        'max_age_s': 0.5,
        'max_age_source': 'synthetic provisional',
        'evaluation_mode': 'offline_replay', 'age_origin': 'offline_injected',
        'boot_id': 'synthetic-boot', 'session_id': 'synthetic-session',
    }


class SpatialCheckTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.base = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def run_scene(self, boxes=(), mutate=None):
        Image.fromarray(scene(boxes)).save(self.base / 'depth.png')
        spec = settings('depth.png')
        if mutate:
            mutate(spec)
        return inspect(spec, self.base)

    def test_wide_then_narrow_then_restore(self):
        wide = self.run_scene()
        narrow = self.run_scene([(-0.42, -0.12, 1.8, 2.15, 1.7),
                                 (0.12, 0.42, 1.8, 2.15, 1.7)])
        restored = self.run_scene()
        self.assertEqual(wide['verdict'], '通过候选')
        self.assertEqual(narrow['verdict'], '空间不足')
        self.assertLess(narrow['narrowest_observed_width_m'], wide['narrowest_observed_width_m'])
        self.assertIsNotNone(narrow['measured_edge_clearance_m'])
        self.assertAlmostEqual(narrow['measured_edge_clearance_m'], 0.24, delta=0.07)
        self.assertIsNone(wide['measured_edge_clearance_m'])
        self.assertEqual(restored['verdict'], '通过候选')

    def test_rear_block_and_invalid_then_recovery(self):
        rear = self.run_scene([(-0.15, 0.15, 2.05, 2.3, 1.7)])
        self.assertEqual(rear['verdict'], '空间不足')
        invalid = self.run_scene(mutate=lambda s: s.update(evaluation_monotonic_s=11))
        self.assertEqual(invalid['verdict'], '未知')
        blank = self.run_scene(mutate=lambda s: s.update(evaluation_monotonic_s=10.1))
        self.assertEqual(blank['verdict'], '通过候选')

    def test_missing_depth_cannot_pass(self):
        Image.fromarray(np.zeros((480, 640), dtype=np.uint16)).save(self.base / 'depth.png')
        result = inspect(settings('depth.png'), self.base)
        self.assertEqual(result['verdict'], '未知')
        self.assertIsNone(result['narrowest_observed_width_m'])

    def test_unknown_distortion_rejected(self):
        with self.assertRaisesRegex(ValueError, '去畸变'):
            self.run_scene(mutate=lambda s: s['intrinsics'].update(distortion_model='brown'))

    def test_zero_brown_coefficients_accepted(self):
        result = self.run_scene(mutate=lambda s: s['intrinsics'].update(distortion_model='distortion.brown_conrady'))
        self.assertEqual(result['verdict'], '通过候选')

    def test_offset_gaps_do_not_form_one_straight_corridor(self):
        result = self.run_scene([(-0.4, -0.1, 1.65, 1.9, 1.7),
                                 (0.1, 0.4, 2.0, 2.25, 1.7)])
        self.assertEqual(result['verdict'], '空间不足')
        self.assertTrue(result['blocked_z_m'])
        self.assertIsNone(result['measured_edge_clearance_m'])

    def test_missing_upper_view_is_unknown(self):
        raw = scene(())
        raw[:240] = 0
        Image.fromarray(raw).save(self.base / 'depth.png')
        self.assertEqual(inspect(settings('depth.png'), self.base)['verdict'], '未知')

    def test_one_visible_side_has_no_edge_clearance(self):
        result = self.run_scene([(-0.4, -0.12, 1.8, 2.15, 1.7)])
        self.assertIsNone(result['measured_edge_clearance_m'])
        self.assertTrue(any(s['negative_x_returns'] + s['positive_x_returns'] > 0
                            for s in result['boundary_support_by_layer']))

    def test_two_wide_visible_obstacles_have_gap_and_candidate(self):
        result = self.run_scene([(-0.42, -0.35, 1.8, 2.15, 1.7),
                                 (0.35, 0.42, 1.8, 2.15, 1.7)])
        self.assertEqual(result['verdict'], '通过候选')
        self.assertIsNotNone(result['measured_edge_clearance_m'])
        self.assertAlmostEqual(result['measured_edge_clearance_m'], 0.7, delta=0.08)
        self.assertTrue(result['boundary_measurements'])
        pair = result['boundary_measurements'][0]
        self.assertLess(pair['negative_x_inner_point']['x_m'], 0)
        self.assertGreater(pair['positive_x_inner_point']['x_m'], 0)

    def test_pending_body_still_measures_geometry(self):
        def pending(spec):
            spec['body'].update(width_m=None, height_m=None, depth_m=None, clearance_m=None,
                                width_source='待实测', height_source='待实测',
                                depth_source='待实测', clearance_source='待商定')
            spec['scope'].update(measurement_height_m=1.6,
                                 measurement_height_source='合成几何观察高度，非人体高度')
        result = self.run_scene([(-0.42, -0.12, 1.8, 2.15, 1.7),
                                 (0.12, 0.42, 1.8, 2.15, 1.7)], mutate=pending)
        self.assertEqual(result['verdict'], '未知')
        self.assertEqual(result['body_parameters_status'], 'pending')
        self.assertIsNotNone(result['measured_edge_clearance_m'])
        self.assertIsNone(result['required_width_m'])

    def test_occluded_gap_cannot_measure_clearance(self):
        raw = scene([(-0.42, -0.12, 1.8, 2.15, 1.7),
                     (0.12, 0.42, 1.8, 2.15, 1.7)])
        raw[:, 310:331] = 0
        Image.fromarray(raw).save(self.base / 'depth.png')
        result = inspect(settings('depth.png'), self.base)
        self.assertIsNone(result['measured_edge_clearance_m'])

    def test_live_requires_matching_clock_identity(self):
        with self.assertRaisesRegex(ValueError, 'boot/session'):
            self.run_scene(mutate=lambda s: s.update(evaluation_mode='live', age_origin='host_monotonic',
                                                     evaluation_boot_id='other', evaluation_session_id=s['session_id']))

    def test_nonfinite_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '有限'):
            self.run_scene(mutate=lambda s: s['scope'].update(left_m=float('nan')))

    def test_capture_manifest_to_stale_offline_input(self):
        spec = settings('00000.png')
        stage_dir = self.base / '00_宽'
        stage_dir.mkdir()
        Image.fromarray(scene(())).save(stage_dir / '00000.png')
        manifest = {'schema': 'spatial-capture.v1', 'boot_id': 'synthetic-boot',
                    'session_id': 'synthetic-session', 'setup': {'body': spec['body']},
                    'depth': {'intrinsics': spec['intrinsics'], 'scale_m': 0.001},
                    'stages': [{'label': '宽', 'status': 'captured', 'frames': [
                        {'file': '00000.png', 'frame_number': 1, 'host_monotonic_ns': 10000000000,
                         'sdk_timestamp_ms': 1000, 'sdk_timestamp_domain': 'synthetic'}]}]}
        (self.base / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
        (self.base / 'pose.json').write_text(json.dumps(spec['camera_to_world']), encoding='utf-8')
        (self.base / 'scope.json').write_text(json.dumps(spec['scope']), encoding='utf-8')
        script = Path(__file__).parent / 'prepare_input.py'
        subprocess.run([sys.executable, str(script), str(self.base / 'manifest.json'),
                        '--stage', '宽', '--pose', str(self.base / 'pose.json'),
                        '--scope', str(self.base / 'scope.json'), '--age-s', '1',
                        '--out', str(self.base / 'input.json')], check=True, capture_output=True)
        prepared = json.loads((self.base / 'input.json').read_text(encoding='utf-8'))
        result = inspect(prepared, self.base)
        self.assertEqual(result['verdict'], '未知')
        self.assertEqual(result['session_id'], 'synthetic-session')
        self.assertEqual(result['evaluation_mode'], 'offline_replay')

    def test_capture_preflight_does_not_create_output(self):
        body = settings('depth.png')['body']
        body.update(width_m=None, height_m=None, depth_m=None, clearance_m=None,
                    width_source='待实测', height_source='待实测',
                    depth_source='待实测', clearance_source='待商定')
        setup = {'camera_mount': {'source': 'synthetic', 'height_m': 1,
                                  'orientation': 'forward', 'fixation': 'tripod'},
                 'body': body,
                 'ruler': {'source': 'synthetic', 'instrument': 'tape'},
                 'scene': {'source': 'synthetic', 'fixed_forward': 'marked line'},
                 'operator': {'source': 'synthetic'}}
        setup_file = self.base / 'setup.json'
        setup_file.write_text(json.dumps(setup, ensure_ascii=False), encoding='utf-8')
        out = self.base / 'capture_output'
        script = Path(__file__).parent / 'capture.py'
        process = subprocess.run([sys.executable, str(script), '--setup', str(setup_file),
                                  '--out', str(out)], check=True, capture_output=True, text=True)
        self.assertIn('未启流', process.stdout)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()

"""固定机位射线缓存不得改变越界、遮挡与格子计数。"""

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from PIL import Image

import check
from check import inspect
from test_check import scene, settings


HERE = Path(__file__).resolve().parent
CAPTURE = HERE / 'results' / 'depth_quality_20261113T040510256095Z'


def reference_count_free_rays(x, y, z, valid, pose, intr, scope, analysis_height, rows, cols):
    """优化前的逐截面计算，供差分测试使用。"""
    cell = scope['cell_m']
    levels = math.ceil(analysis_height / cell)
    rays = np.zeros((levels, rows, cols, 3), dtype=np.int32)
    origin = pose[:3, 3]
    inverse_pose = np.linalg.inv(pose)
    pixel_to_valid = np.full(valid.shape, -1, dtype=np.int32)
    pixel_to_valid[valid] = np.arange(len(z), dtype=np.int32)
    for row in range(rows):
        target_z = scope['near_m'] + (row + 0.5) * cell
        right_edge = max(scope['right_m'], scope['left_m'] + cols * cell)
        corners = np.array([[scope['left_m'], 0, target_z, 1],
                            [right_edge, 0, target_z, 1],
                            [scope['left_m'], analysis_height, target_z, 1],
                            [right_edge, analysis_height, target_z, 1]], dtype=float).T
        camera_corners = inverse_pose @ corners
        if np.all(camera_corners[2] > 1e-9):
            projected_u = intr['fx'] * camera_corners[0] / camera_corners[2] + intr['cx']
            projected_v = intr['fy'] * camera_corners[1] / camera_corners[2] + intr['cy']
            if np.isfinite(projected_u).all() and np.isfinite(projected_v).all():
                u0 = max(0, math.floor(float(projected_u.min())) - 2)
                u1 = min(valid.shape[1], math.ceil(float(projected_u.max())) + 3)
                v0 = max(0, math.floor(float(projected_v.min())) - 2)
                v1 = min(valid.shape[0], math.ceil(float(projected_v.max())) + 3)
                if u0 >= u1 or v0 >= v1:
                    continue
                ids = pixel_to_valid[v0:v1, u0:u1].ravel()
                ids = ids[ids >= 0]
            else:
                ids = np.arange(len(z))
        else:
            ids = np.arange(len(z))
        if not len(ids):
            continue
        zi, xi, yi = z[ids], x[ids], y[ids]
        dz = zi - origin[2]
        fraction = np.divide(target_z - origin[2], dz,
                             out=np.full_like(dz, np.nan), where=np.abs(dz) > 1e-9)
        forward = (fraction > 0) & (fraction < 1 - cell / (2 * np.maximum(np.abs(dz), 1e-9))) & np.isfinite(fraction)
        sample_x = origin[0] + fraction * (xi - origin[0])
        sample_y = origin[1] + fraction * (yi - origin[1])
        safe = forward & np.isfinite(sample_x) & np.isfinite(sample_y)
        col = np.floor(np.where(safe, (sample_x - scope['left_m']) / cell, -1)).astype(int)
        level = np.floor(np.where(safe, sample_y / cell, -1)).astype(int)
        inside = safe & (col >= 0) & (col < cols) & (level >= 0) & (level < levels) & (sample_y < analysis_height)
        subx = (sample_x[inside] - scope['left_m']) / cell
        sub = np.minimum(2, np.floor((subx - np.floor(subx)) * 3).astype(int))
        flat = (level[inside] * cols + col[inside]) * 3 + sub
        rays[:, row] = np.bincount(flat, minlength=levels * cols * 3).reshape(levels, cols, 3).astype(np.int32)
    return rays


class FixedRayCacheTests(unittest.TestCase):
    def test_fully_outside_view_has_no_rays(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            Image.fromarray(scene(())).save(base / 'depth.png')
            spec = settings('depth.png')
            spec['camera_to_world']['matrix'][0][3] = 10.0
            result = inspect(spec, base)
            self.assertEqual(int(np.asarray(result['ray_counts']).sum()), 0)
            self.assertEqual(result['verdict'], '未知')

    def test_cached_profile_changes_do_not_reuse_previous_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            Image.fromarray(scene(())).save(base / 'depth.png')
            original = settings('depth.png')
            first = inspect(original, base)
            shifted = copy.deepcopy(original)
            shifted['camera_to_world']['matrix'][0][3] = 10.0
            outside = inspect(shifted, base)
            again = inspect(original, base)
            self.assertEqual(first['ray_counts'], again['ray_counts'])
            self.assertNotEqual(first['ray_counts'], outside['ray_counts'])

    def test_wide_narrow_box_and_rotated_synthetic_match_original(self):
        cases = {
            'wide': [],
            'narrow': [(-0.42, -0.12, 1.8, 2.15, 1.7),
                       (0.12, 0.42, 1.8, 2.15, 1.7)],
            'box': [(-0.15, 0.15, 2.05, 2.3, 1.7)],
        }
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for label, boxes in cases.items():
                with self.subTest(case=label):
                    Image.fromarray(scene(boxes)).save(base / 'depth.png')
                    spec = settings('depth.png')
                    fast = inspect(spec, base)
                    with patch.object(check, 'count_free_rays', reference_count_free_rays):
                        original = inspect(spec, base)
                    self.assertEqual(fast, original)
            Image.fromarray(scene(cases['narrow'])).save(base / 'depth.png')
            spec = settings('depth.png')
            angle = 0.08
            c, s = math.cos(angle), math.sin(angle)
            matrix = np.asarray(spec['camera_to_world']['matrix'], dtype=float)
            matrix[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ matrix[:3, :3]
            spec['camera_to_world']['matrix'] = matrix.tolist()
            rotated = inspect(spec, base)
            with patch.object(check, 'count_free_rays', reference_count_free_rays):
                original_rotated = inspect(spec, base)
            self.assertEqual(rotated, original_rotated)

    def test_exact_side_view_has_no_runtime_warning(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            Image.fromarray(scene(())).save(base / 'depth.png')
            spec = settings('depth.png')
            spec['intrinsics']['cx'] = 320
            spec['camera_to_world']['matrix'][0][:3] = [0, 0, 1]
            spec['camera_to_world']['matrix'][2][:3] = [1, 0, 0]
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                fast = inspect(spec, base)
            with patch.object(check, 'count_free_rays', reference_count_free_rays):
                original = inspect(spec, base)
            self.assertEqual(fast, original)

    def test_15_real_frames_match_frozen_review(self):
        record = json.loads((CAPTURE / 'result.json').read_text('utf8'))
        checks = json.loads((CAPTURE / 'review' / 'corridor_checks.json').read_text('utf8'))
        template = json.loads((CAPTURE / 'review' / 'corridor_input.json').read_text('utf8'))
        for frame, expected in zip(record['phases'][0]['frames'], checks['frames'], strict=True):
            with self.subTest(frame=frame['sdkFrame']):
                spec = copy.deepcopy(template)
                spec['depth'] = {'png': frame['file'], 'scale_m': record['scale_m'],
                                 'source': f"彩绘墙SDK帧{frame['sdkFrame']}"}
                spec['frame_number'] = frame['sdkFrame']
                spec['frame_monotonic_s'] = frame['observedNs'] / 1e9
                spec['evaluation_monotonic_s'] = spec['frame_monotonic_s']
                result = inspect(spec, CAPTURE)
                grid = np.asarray(result['grid'])
                rays = np.asarray(result['ray_counts'])
                floor = np.asarray(result['floor_returns_per_third'])
                self.assertEqual(int((grid == '已观测').sum()), expected['observedCells'])
                self.assertEqual(int(np.all(rays > 0, axis=(0, 3)).sum()), expected['completeHeightCells'])
                self.assertEqual(int(np.all(floor > 0, axis=2).sum()), expected['floorCells'])
                self.assertEqual(result['measured_edge_clearance_m'], expected['edgeClearanceM'])
                self.assertEqual(result['verdict'], '未知')

                with patch.object(check, 'count_free_rays', reference_count_free_rays):
                    original = inspect(spec, CAPTURE)
                self.assertEqual(result, original)

    def test_large_world_coordinates_fall_back_to_original(self):
        template = json.loads((CAPTURE / 'review' / 'corridor_input.json').read_text('utf8'))
        record = json.loads((CAPTURE / 'result.json').read_text('utf8'))
        template['depth']['png'] = record['phases'][0]['frames'][0]['file']
        for offset in (1e10, 1e11):
            with self.subTest(offset=offset):
                spec = copy.deepcopy(template)
                spec['camera_to_world']['matrix'][2][3] += offset
                spec['scope']['near_m'] += offset
                spec['scope']['far_m'] += offset
                fast = inspect(spec, CAPTURE)
                with patch.object(check, 'count_free_rays', reference_count_free_rays):
                    original = inspect(spec, CAPTURE)
                self.assertEqual(fast, original)


if __name__ == '__main__':
    unittest.main()

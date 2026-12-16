"""圆柱绕行候选的来源、整段扫掠与未知边界定向检查。"""

import copy
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from connected_bypass_candidate import (ConnectedBypassCandidate, _cell_bounds,
                                        _target_states, _ground_outside_depth_fov,
                                        _checked_result, intrinsics_fingerprint,
                                        _center_bound_binding_valid,
                                        _wearable_ground_binding_valid,
                                        _target_subcell_layers,
                                        _target_occupied_mask,
                                        _merge_collinear_edges)
from check import inspect as full_inspect
from engine import SpatialEngine
from connected_bypass_native import moving_scope_reader
from test_engine import event
from test_check import scene


@contextmanager
def mocked_frames(frames):
    """路径状态机定向测试与原Z16绑定测试分开。"""
    with patch('connected_bypass_candidate.make_checked_frame', return_value={}), \
            patch('connected_bypass_candidate._checked_result', side_effect=frames):
        yield


def candidate_inputs():
    spec, pose, task, _ = event(1)
    spec['source_epoch'] = 1
    spec['source_capture'] = 'synthetic_capture'
    spec['stream_id'] = 'synthetic_stream:source_epoch_1'
    spec['evaluation_boot_id'] = spec['boot_id']
    spec['evaluation_session_id'] = spec['session_id']
    spec['sdk_timestamp_domain'] = 'timestamp_domain.global_time'
    pose['clock'] = 'timestamp_domain.global_time'
    pose.update(evidence_mode='offline_replay', source_capture=spec['source_capture'],
                stream_id=spec['stream_id'], source_epoch=1,
                depth_frame_id=spec['frame_number'], rgb_frame_id=1)
    spec['scope'].update(left_m=-2, right_m=2, near_m=.1, far_m=5.1, cell_m=.1)
    spec['body'].update(width_m=.497, depth_m=.245, height_m=1.78, clearance_m=.05)
    spec['camera_to_world'].update(source_kind='synthetic_fixture', version='synthetic-ground-v1')
    spec['rgb_from_depth'] = {'matrix': np.eye(4).tolist(), 'source_kind': 'synthetic_fixture',
                              'version': 'synthetic-rgb-depth-v1', 'source': 'synthetic aligned optical'}
    pose['T_anchor_camera'][2][3] = .6
    task['map_scope'].update(x_min_m=-2, x_max_m=2, z_min_m=0, z_max_m=5,
                             cell_m=.1)
    task.update(origin_anchor_m=[0, 1, 0], task_forward_anchor=[0, 0, 1],
                task_forward_source='synthetic locked axis', task_axis_locked=True,
                ground_up_anchor=[0, -1, 0], ground_up_source='synthetic anchor floor',
                ground_up_tolerance_deg=2, reference_epoch=1,
                goal_center_xz_m=[0, 3.5], static_floor_ttl_s=3.0,
                forward_continuation_m=.2,
                forward_continuation_source='synthetic stop margin',
                static_floor_ttl_source='synthetic trial parameter',
                static_floor_scope='synthetic_fixture',
                static_floor_bounds_xz_m=[-2, 2, 0, 5],
                static_floor_bounds_source='synthetic scene bounds',
                max_pose_step_m=1.5,
                max_pose_turn_deg=30, pose_jump_source='synthetic bound')
    obstacle = {'id': 'synthetic-chair', 'session_id': spec['session_id'],
                'source_epoch': 1, 'source_frame_id': 'f1',
                'source_kind': 'synthetic_fixture', 'extent_complete': True,
                'valid_until_s': 10.5, 'x_min_m': -.2, 'x_max_m': .2,
                'z_near_m': 1.5, 'z_far_m': 1.9}
    center = {'source_kind': 'synthetic_fixture', 'version': 'synthetic-offset-v1',
              'source': 'synthetic bounded offset', 'valid_scope': 'synthetic',
              'max_offset_m': .05, 'geometry_error_m': .02,
              'valid_until_s': 10.5}
    return spec, pose, task, obstacle, center


def synthetic_grid(with_obstacle=True):
    grid = np.full((50, 40), '已观测', dtype='<U3')
    occupied = np.zeros((50, 40), dtype=np.int32)
    # 相机到任务轴的当前映射使来源 z=0.9–1.3 对应椅子 z=1.5–1.9。
    if with_obstacle:
        grid[8:12, 18:22] = '受阻'
        occupied[8:12, 18:22] = 3
    return {'grid': grid.tolist(), 'floor_returns_per_third': np.ones((50, 40, 3), dtype=int).tolist(),
            'ray_counts': np.ones((1, 50, 40, 3), dtype=int).tolist(),
            'obstacle_returns': occupied.tolist(),
            'frame_age_s': .01, 'verdict': '空间不足', 'reason': 'synthetic'}


def clipped_grid(frame, start, stop):
    result = copy.deepcopy(frame)
    for key in ('grid', 'floor_returns_per_third', 'obstacle_returns'):
        result[key] = result[key][start:stop]
    result['ray_counts'] = [level[start:stop] for level in result['ray_counts']]
    return result


def make_second_frame(spec, pose, obstacle):
    spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
    spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f2'
    spec['frame_number'] = 2
    spec['frame_monotonic_s'] += .03
    spec['evaluation_monotonic_s'] += .03
    spec['sdk_timestamp_ms'] += 30
    pose['rgb_timestamp_ms'] += 30
    pose['valid_until_ms'] += 30
    pose['depth_frame_id'] = 2
    pose['rgb_frame_id'] = 2
    pose['T_anchor_camera'][2][3] = .6
    return spec, pose, obstacle


def controlled_scene(spec, obstacle, task):
    task.update(static_free_ttl_s=3.0, static_free_ttl_source='synthetic measured walk window',
                static_free_bounds_xz_m=[-2, 2, 0, 5],
                static_free_bounds_source='synthetic bounded room',
                static_structure_ttl_s=3.0,
                static_structure_ttl_source='synthetic fixed chair window')
    return {'schema': 'controlled-single-chair.v1',
            'source_kind': 'verified_controlled_static_single_chair',
            'id': 'synthetic-controlled-chair', 'source': 'synthetic test scene',
            'session_id': spec['session_id'], 'source_epoch': 1,
            'obstacle_id': None,
            'single_obstacle_binding': 'first_verified_complete_extent',
            'no_other_movers_verified': True, 'chair_stationary_verified': True,
            'bounds_xz_m': [-2, 2, 0, 5],
            'declared_at_s': 10., 'valid_until_s': 15.}


class ConnectedBypassTests(unittest.TestCase):
    def test_rotated_scene_allocation_aabb_does_not_authorize_outside_original_ground(self):
        spec, pose, _, _, _ = candidate_inputs()
        spec['camera_to_world']['ground_candidate_bounds_xz_m'] = [-1., 1., .1, 2.]
        angle = np.radians(45)
        mapping = np.array(((np.cos(angle), -np.sin(angle)),
                            (np.sin(angle), np.cos(angle))))
        translation = np.array((0., 1.))
        grid = {'x_min_m': -2., 'x_max_m': 2.,
                'z_min_m': -1., 'z_max_m': 4., 'cell_m': .1,
                'source': 'synthetic finite scene', 'cell_source': 'synthetic grid'}
        candidate = ConnectedBypassCandidate()
        states = candidate._fuse(synthetic_grid(False), spec, grid, mapping,
            translation, 10.5, 3., [-2., 2., -1., 4.],
            {'id':'scene','valid_until_s':15.}, 3., [-2., 2., -1., 4.],
            pose, 10.01, 'a'*64)
        valid = np.all(candidate.static_layer_expiry > 10.01, axis=(2,3))
        rr, cc = np.indices(valid.shape)
        cell = grid['cell_m']
        corners = np.stack([np.stack([grid['x_min_m'] + (cc + dx) * cell,
            grid['z_min_m'] + (rr + dz) * cell],axis=-1)
            for dx,dz in ((0,0),(1,0),(0,1),(1,1))],axis=2)
        original = (corners - translation) @ np.linalg.inv(mapping).T
        inside = np.all((original[...,0] >= -1.-1e-9) &
            (original[...,0] <= 1.+1e-9) &
            (original[...,1] >= .1-1e-9) &
            (original[...,1] <= 2.+1e-9),axis=2)
        self.assertGreater(np.count_nonzero(valid), 0)
        self.assertEqual(np.count_nonzero(valid & ~inside), 0)
        self.assertEqual(np.count_nonzero((states == '已观测') & ~inside), 0)

    def test_connected_raw_floor_extension_needs_second_frame_and_old_overlap(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        task['static_floor_bounds_xz_m'] = [-2, 2, 0, 5]
        spec['camera_to_world']['ground_expansion_mode'] = 'controlled_connected_raw'
        spec['camera_to_world']['ground_candidate_bounds_xz_m'] = [-2, 2, 0, 5]
        frame = synthetic_grid(False)
        candidate_floor = np.asarray(frame['floor_returns_per_third'])
        restricted = candidate_floor.copy()
        restricted[19:] = 0
        frame['floor_returns_per_third'] = restricted.tolist()
        frame['candidate_floor_returns_per_third'] = candidate_floor.tolist()
        candidate = ConnectedBypassCandidate()
        with mocked_frames([copy.deepcopy(frame) for _ in range(3)]):
            candidate.observe_frame(spec, '.', pose, task, center,
                                    scene_control=control)
            first = int(np.count_nonzero(np.all(
                candidate.static_layer_expiry[:,:,:,0] > 10.01, axis=2)))
            spec, pose, _ = make_second_frame(spec, pose, obstacle)
            candidate.observe_frame(spec, '.', pose, task, center,
                                    scene_control=control)
            second = int(np.count_nonzero(np.all(
                candidate.static_layer_expiry[:,:,:,0] > 10.04, axis=2)))
            self.assertGreater(np.count_nonzero(candidate.floor_candidate_first_seq), 0)
            spec, pose, _ = make_second_frame(spec, pose, obstacle)
            spec['source_frame_id'] = pose['frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
            candidate.observe_frame(spec, '.', pose, task, center,
                                    scene_control=control)
            third = int(np.count_nonzero(np.all(
                candidate.static_layer_expiry[:,:,:,0] > 10.07, axis=2)))
        self.assertEqual(first, second)
        self.assertGreater(third, second)

    def test_fixed_ground_moving_scope_uses_current_depth_foot_only(self):
        spec, *_ = candidate_inputs()
        base_scope = dict(spec['scope'])
        transform = np.asarray(spec['camera_to_world']['matrix'], dtype=float)
        transform[0, 3], transform[2, 3] = 3., -.25
        spec['camera_to_world']['matrix'] = transform.tolist()
        spec['scope'] = {**base_scope, 'left_m': base_scope['left_m'] + 3.,
                         'right_m': base_scope['right_m'] + 3.,
                         'near_m': base_scope['near_m'] - .25,
                         'far_m': base_scope['far_m'] - .25,
                         'moving_query': {'mode': 'fixed_ground_translation_only',
                             'base_scope': base_scope,
                             'camera_foot_xz_m': [3., -.25],
                             'source': 'current pose and profile'}}
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            Image.fromarray(scene(())).save(base / 'depth.png')
            checked = ConnectedBypassCandidate().check(spec, base)
            self.assertEqual(checked['result']['scope'], spec['scope'])
            forged = copy.deepcopy(spec)
            forged['scope']['near_m'] += .1
            with self.assertRaisesRegex(ValueError, '随动查询窗'):
                ConnectedBypassCandidate().check(forged, base)

    def test_sparse_occupied_projection_matches_full_sat(self):
        scope = {'left_m': -1.625, 'right_m': 1.625,
                 'near_m': .1, 'far_m': 4.35, 'cell_m': .125}
        grid = {'x_min_m': -2.5, 'x_max_m': 2.5,
                'z_min_m': -1., 'z_max_m': 6., 'cell_m': .125}
        mask = np.zeros((34, 26), bool)
        mask[4:7, 11:15] = True
        mask[28, 25] = True
        source = np.full(mask.shape, '已观测', dtype='<U3')
        source[mask] = '受阻'
        for angle in (0, .8, 13, 65):
            rad = np.radians(angle)
            mapping = np.array(((np.cos(rad), -np.sin(rad)),
                                (np.sin(rad), np.cos(rad))))
            inverse = np.linalg.inv(mapping)
            shift = np.array((.017, .23))
            shape = (56, 40)
            expected = (_target_states(source, scope, grid, shape, inverse,
                                       shift) == '受阻')
            actual = _target_occupied_mask(mask, scope, grid, shape, inverse,
                                           shift)
            np.testing.assert_array_equal(actual, expected)

    def test_fast_axis_sweep_matches_original_closed_grid(self):
        candidate = ConnectedBypassCandidate()
        grid = {'x_min_m': -2., 'x_max_m': 2., 'z_min_m': 0.,
                'z_max_m': 5., 'cell_m': .1}
        states = np.full((50, 40), '已观测', dtype='<U3')
        states[12, 14] = '未知'
        states[20, 22] = '受阻'
        cases = [((-.125, .4), (-.125, 2.4), .415),
                 ((-1.1, 1.25), (1.1, 1.25), .414759),
                 ((.15, 1.15), (.15, 1.15), .4),
                 ((-1.75, .45), (-1.75, .95), .25),
                 ((-.5, 4.75), (.8, 4.75), .2)]
        for a, b, radius in cases:
            old_cells, new_cells = set(), set()
            old = candidate.engine.sweep(a, b, states, grid, radius, radius,
                                         old_cells)[0]
            new = candidate._axis_sweep(a, b, states, grid, radius, new_cells)[0]
            self.assertEqual(new, old, (a, b))
            if old == '已观测':
                self.assertEqual(new_cells, old_cells, (a, b))

    def test_locked_side_fast_revalidation_uses_new_raw_and_old_static_deadline(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        candidate = ConnectedBypassCandidate()
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13),
                            synthetic_grid(), synthetic_grid()]):
            candidate.observe_frame(spec, '.', pose, task, center,
                                    scene_control=control)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['scope']['far_m'] = 5.1
            initial = candidate.update(spec, '.', pose, task, obstacle, center,
                                       scene_control=control)
            self.assertEqual(initial['left']['status'], 'certified_observed')
            old_static_deadline = min(candidate.static_layer_expiry[
                candidate.static_layer_expiry > 0])
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
            fresh = candidate.update(spec, '.', pose, task, obstacle, center,
                                     scene_control=control, preferred_side='left')
        self.assertTrue(fresh.get('current_frame_fast_revalidated'), fresh.get('reason'))
        self.assertEqual(fresh['left']['status'], 'certified_observed')
        cert = fresh['left']['certificate']
        self.assertGreater(cert['current_revalidation']['positive_swept_cells'], 0)
        self.assertIn('f3', cert['source_frame_ids'])
        self.assertLessEqual(cert['earliest_expiry_s'], spec['frame_monotonic_s'] + .5)
        self.assertEqual(min(candidate.static_layer_expiry[
            candidate.static_layer_expiry > 0]), old_static_deadline)

    def test_full_four_segment_certificate_and_expiry(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        with mocked_frames([synthetic_grid(False), synthetic_grid()]):
            first = candidate.update(spec, '.', pose, task, obstacle, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            result = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(first['status'], 'unknown')
        self.assertEqual(result['schema'], 'local-bypass-evidence.v1')
        self.assertFalse(result['movement_permission'])
        self.assertEqual(result['status'], 'candidate', result['reason'] if 'reason' in result else '')
        for side in ('left', 'right'):
            self.assertEqual(result[side]['status'], 'certified_observed', result[side]['missing'])
            self.assertEqual(set(result[side]['segments']), {'approach', 'alongside', 'turn', 'exit'})
            self.assertTrue(result[side]['certificate']['swept_cells'])
            self.assertEqual(result[side]['certificate']['source_frame_ids'], ['f1', 'f2'])
            self.assertEqual(result[side]['width_margin_m'],
                             result[side]['certificate']['width_margin_m'])
        radius = result['envelope']['effective_radius_m']
        self.assertAlmostEqual(radius, .3447517215 + .07, delta=.0001)
        deadline = result['valid_until_monotonic_s']
        self.assertIsNone(candidate.invalidate(deadline - .001, boot_id=spec['boot_id'],
                                               session_id=spec['session_id'], source_epoch=1))
        expired = candidate.invalidate(deadline, boot_id=spec['boot_id'],
                                       session_id=spec['session_id'], source_epoch=1)
        self.assertEqual(expired['status'], 'unknown')
        self.assertTrue(expired['revoke_previous'])

    def test_unknown_source_cell_never_fills_target(self):
        candidate = ConnectedBypassCandidate()
        source = np.full((4, 4), '已观测', dtype='<U3')
        scope = {'left_m': 0, 'right_m': 2, 'near_m': 0, 'far_m': 2, 'cell_m': .5}
        target = (.5, 1., .5, 1.)
        origin = np.array((.1, .1))
        inv = np.eye(2)
        self.assertEqual(candidate._target_state(target, source, scope, inv, origin), '已观测')
        source[1, 1] = '未知'
        self.assertEqual(candidate._target_state(target, source, scope, inv, origin), '未知')
        self.assertEqual(candidate._target_state((0, .5, 0, .5), source, scope, inv, origin), 'partial_scope')

    def test_missing_wearable_geometry_does_not_use_old_rig(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        spec['camera_to_world'].pop('source_kind')
        center['source_kind'] = 'wearable_measured_bound'
        center['max_offset_m'] = 0
        result = ConnectedBypassCandidate().update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(result['status'], 'unknown')
        reasons = {item['reason'] for item in result['left']['missing']}
        self.assertIn('wearable_ground_transform_missing', reasons)
        self.assertFalse(result['movement_permission'])

    def test_epoch_and_stale_frame_revoke(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        with mocked_frames([synthetic_grid(False), synthetic_grid(), synthetic_grid()]):
            first = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(first['status'], 'unknown')
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            second = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(second['status'], 'candidate')
            old = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(old['status'], 'unknown')
            self.assertTrue(old['revoke_previous'])
            spec = copy.deepcopy(spec)
            spec['source_epoch'] = 2
            spec['stream_id'] = 'synthetic_stream:source_epoch_2'
            spec['source_frame_id'] = 'f3'
            spec['frame_number'] = 3
            spec['frame_monotonic_s'] += .03
            spec['evaluation_monotonic_s'] += .03
            pose = copy.deepcopy(pose)
            pose['frame_id'] = 'f3'
            pose['reference_epoch'] = 2
            pose['source_epoch'] = 2
            pose['stream_id'] = spec['stream_id']
            pose['depth_frame_id'] = 3
            pose['rgb_frame_id'] = 3
            pose['rgb_timestamp_ms'] += 30
            pose['valid_until_ms'] += 30
            spec['sdk_timestamp_ms'] += 30
            obstacle = dict(obstacle, source_epoch=2, source_frame_id='f3')
            task = dict(task, reference_epoch=2)
            revived = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(revived['status'], 'unknown')
            self.assertFalse(revived['movement_permission'])
            self.assertEqual(candidate.identity[2], 2)

    def test_remaining_path_after_entering_chair_side(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        with mocked_frames([synthetic_grid(False), synthetic_grid(),
                            synthetic_grid(False), synthetic_grid(False)]):
            candidate.update(spec, '.', pose, task, obstacle, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            original = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(original['left']['status'], 'certified_observed')
            spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = 3
            pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] += .03
            spec['evaluation_monotonic_s'] += .03
            spec['sdk_timestamp_ms'] += 30
            pose['rgb_timestamp_ms'] += 30
            pose['valid_until_ms'] += 30
            # 在已核左侧路径上，仍须重新扫当前位置至出口，不能拿旧脚前段续期。
            pose['T_anchor_camera'][0][3] = -.75
            pose['T_anchor_camera'][2][3] = 1.55
            remaining = candidate.update(spec, '.', pose, task, obstacle, center)
            spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f4'
            spec['frame_number'] = pose['depth_frame_id'] = 4
            pose['rgb_frame_id'] = 4
            spec['frame_monotonic_s'] += .03
            spec['evaluation_monotonic_s'] += .03
            spec['sdk_timestamp_ms'] += 30
            pose['rgb_timestamp_ms'] += 30
            pose['valid_until_ms'] += 30
            pose['T_anchor_camera'][2][3] = 2.55
            past_rear = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(remaining['left']['status'], 'certified_observed', remaining['left']['missing'])
        self.assertTrue(remaining['left']['certificate']['remaining_only'])
        self.assertGreater(remaining['left']['certificate']['progress_along_locked_path_m'], 0)
        self.assertEqual(remaining['left']['segments']['approach']['status'], 'passed_not_current')
        self.assertFalse(remaining['movement_permission'])
        self.assertEqual(past_rear['left']['status'], 'certified_observed', past_rear['left']['missing'])
        self.assertTrue(past_rear['left']['certificate']['obstacle_rear_cleared_geom_only'])
        self.assertFalse(past_rear['movement_permission'])

    def test_current_ground_gap_vetoes_saved_floor(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        missing_floor = synthetic_grid(False)
        missing_floor['floor_returns_per_third'] = np.zeros((50, 40, 3), dtype=int).tolist()
        with mocked_frames([synthetic_grid(False), synthetic_grid(), missing_floor]):
            candidate.update(spec, '.', pose, task, obstacle, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            valid = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(valid['left']['status'], 'certified_observed')
            self.assertTrue(any(item['floor_expires_at_s'] > item['expires_at_s']
                                for item in valid['left']['certificate']['swept_cells']))
            spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = 3
            pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] += .03
            spec['evaluation_monotonic_s'] += .03
            spec['sdk_timestamp_ms'] += 30
            pose['rgb_timestamp_ms'] += 30
            pose['valid_until_ms'] += 30
            result = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(result['left']['status'], 'unknown')
        self.assertIsNone(result['left']['certificate'])
        self.assertTrue(candidate.floor_cells)

    def test_recorded_context_accepts_offline_without_fake_boot_but_live_rejects(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        spec['boot_id'] = spec['evaluation_boot_id'] = None
        spec['recording_context_id'] = 'events-sha256:synthetic-session'
        spec['source_boot_id_unknown'] = True
        with mocked_frames([synthetic_grid(False)]):
            offline = ConnectedBypassCandidate().update(spec, '.', pose, task, obstacle, center)
        self.assertNotIn('live_boot_or_offline_recording_context_missing',
                         {item['reason'] for item in offline['left']['missing']})
        self.assertEqual(offline['deadline_clock_domain'], 'recorded_monotonic_context')
        spec['evaluation_mode'] = pose['evidence_mode'] = 'live'
        spec['age_origin'] = 'host_monotonic'
        spec['sdk_timestamp_domain'] = pose['clock'] = 'timestamp_domain.system_time'
        live = ConnectedBypassCandidate().update(spec, '.', pose, task, obstacle, center)
        self.assertIn('live_boot_or_offline_recording_context_missing',
                      {item['reason'] for item in live['left']['missing']})
        self.assertFalse(live['movement_permission'])

    def test_vectorized_projection_matches_closed_cell_oracle(self):
        rng = np.random.default_rng(42)
        source = rng.choice(['已观测', '受阻', '未知'], size=(20, 20), p=[.9, .04, .06])
        scope = {'left_m': -1., 'right_m': 1., 'near_m': 0., 'far_m': 2., 'cell_m': .1}
        grid = {'x_min_m': -1., 'z_min_m': 0., 'cell_m': .1}
        spec, *_ = candidate_inputs()
        for degrees, shift in ((0, (0, 0)), (.8, (.13, .07)), (13, (-.43, .39))):
            angle = np.deg2rad(degrees)
            inverse = np.array(((np.cos(angle), -np.sin(angle)),
                                (np.sin(angle), np.cos(angle)))).T
            translation = np.asarray(shift)
            batch = _target_states(source, scope, grid, (20, 20), inverse, translation)
            fov = _ground_outside_depth_fov(spec, grid, (20, 20), inverse, translation)
            for row, col in np.ndindex(20, 20):
                target = _cell_bounds(grid, row, col)
                old = ConnectedBypassCandidate._target_state(target, source, scope,
                                                              inverse, translation)
                self.assertEqual(batch[row, col], old or '无交集')
                old_fov = ConnectedBypassCandidate._ground_visibility(target, inverse,
                                                                      translation, spec)
                self.assertEqual(fov[row, col], old_fov == 'outside_depth_fov')

    def test_subcell_layers_exact_identity_and_missing_height(self):
        source = np.ones((2, 6, 3), dtype=bool)
        source[1, 4, 2] = False
        scope = {'left_m': 0., 'right_m': .2, 'near_m': .1, 'far_m': .3,
                 'cell_m': .1}
        grid = {'x_min_m': 0., 'z_min_m': .1, 'cell_m': .1}
        result = _target_subcell_layers(source, scope, grid, (2, 2),
                                        np.eye(2), np.zeros(2))
        self.assertEqual(result.shape, (2, 2, 3, 3))
        self.assertTrue(np.array_equal(result, source.reshape(2, 2, 3, 3)))

    def test_controlled_full_height_layers_join_only_real_positive_subcells(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        first = synthetic_grid(False)
        second = synthetic_grid(False)
        first_rays = np.zeros((18, 50, 40, 3), dtype=np.int32)
        second_rays = np.zeros_like(first_rays)
        first_rays[:9] = 1
        second_rays[9:] = 1
        first['ray_counts'] = first_rays.tolist()
        second['ray_counts'] = second_rays.tolist()
        candidate = ConnectedBypassCandidate()
        with mocked_frames([first, second]):
            a = candidate.observe_frame(spec, '.', pose, task, center,
                                        scene_control=control)
            self.assertNotIn((20, 20), candidate.static_free_cells)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            b = candidate.observe_frame(spec, '.', pose, task, center,
                                        scene_control=control)
        self.assertEqual(a['status'], 'observed_only')
        self.assertEqual(b['status'], 'observed_only')
        self.assertIn((20, 20), candidate.static_free_cells)
        self.assertEqual(candidate.cells[(20, 20)]['support_kind'],
                         'controlled_static_free_memory')
        self.assertEqual(set(candidate.static_layer_source[20, 20].ravel()), {1, 2})

    def test_new_obstacle_on_locked_side_revokes_only_that_certificate(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        new_block = synthetic_grid(False)
        occupied = np.asarray(new_block['obstacle_returns'])
        occupied[15:18, 27:30] = 3
        new_block['obstacle_returns'] = occupied.tolist()
        with mocked_frames([synthetic_grid(False), synthetic_grid(), new_block]):
            candidate.update(spec, '.', pose, task, obstacle, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            before = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(before['left']['status'], 'certified_observed')
            spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = 3
            pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] += .03
            spec['evaluation_monotonic_s'] += .03
            spec['sdk_timestamp_ms'] += 30
            pose['rgb_timestamp_ms'] += 30
            pose['valid_until_ms'] += 30
            after = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertNotEqual(after['left']['status'], 'certified_observed')
        self.assertIsNone(after['left']['certificate'])
        self.assertTrue(after['revoke_previous'])
        self.assertIn('left', after['revoke_sides'])
        self.assertFalse(after['movement_permission'])

    def test_one_or_two_new_echoes_veto_old_static_free_locally(self):
        for echoes in (1, 2):
            spec, pose, task, obstacle, center = candidate_inputs()
            control = controlled_scene(spec, obstacle, task)
            pose['T_anchor_camera'][2][3] = -.2
            spec['scope']['far_m'] = 1.4
            sparse = synthetic_grid(False)
            occupied = np.asarray(sparse['obstacle_returns'])
            occupied[16, 27] = echoes
            sparse['obstacle_returns'] = occupied.tolist()
            candidate = ConnectedBypassCandidate()
            with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13),
                                synthetic_grid(), sparse]):
                candidate.observe_frame(spec, '.', pose, task, center,
                                        scene_control=control)
                spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
                spec['scope']['far_m'] = 5.1
                valid = candidate.update(spec, '.', pose, task, obstacle, center,
                                         scene_control=control)
                self.assertEqual(valid['left']['status'], 'certified_observed')
                spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
                spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
                spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
                spec['frame_monotonic_s'] += .03
                spec['evaluation_monotonic_s'] += .03
                spec['sdk_timestamp_ms'] += 30
                pose['rgb_timestamp_ms'] += 30
                pose['valid_until_ms'] += 30
                result = candidate.update(spec, '.', pose, task, obstacle, center,
                                          scene_control=control)
            self.assertTrue(candidate.current_suspect_cells)
            affected = [key for key in candidate.current_suspect_cells
                        if key in candidate.cells and
                        candidate.cells[key]['support_kind'] == 'current_sparse_obstacle_returns']
            self.assertTrue(affected)
            self.assertIsNone(result['left']['certificate'])
            self.assertTrue(result['revoke_previous'])
            self.assertFalse(candidate.control_broken)

    def test_axis_search_keeps_original_returned_paths(self):
        outcomes = []
        for engine in (SpatialEngine(), ConnectedBypassCandidate().engine):
            spec, pose, task, obstacle, center = candidate_inputs()
            pose['T_anchor_camera'][2][3] = -.2
            candidate = ConnectedBypassCandidate()
            candidate.engine = engine
            with mocked_frames([synthetic_grid(False), synthetic_grid()]):
                candidate.update(spec, '.', pose, task, obstacle, center)
                spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
                result = candidate.update(spec, '.', pose, task, obstacle, center)
            outcomes.append({side: result[side]['path_center_xz_m'] for side in ('left', 'right')})
        self.assertEqual(outcomes[0], outcomes[1])

    def test_collinear_merge_preserves_exact_swept_cells(self):
        grid = {'x_min_m': -2., 'x_max_m': 2., 'z_min_m': 0.,
                'z_max_m': 5., 'cell_m': .1}
        states = np.full((50, 40), '已观测', dtype='<U3')
        edges = [((.75, .95), (.75, 1.05)),
                 ((.75, 1.05), (.75, 1.15)),
                 ((.75, 1.15), (.75, 1.25)),
                 ((.75, 1.25), (.85, 1.25)),
                 ((.85, 1.25), (.95, 1.25))]
        engine = SpatialEngine()
        original, reduced = set(), set()
        for a, b in edges:
            self.assertEqual(engine.sweep(a, b, states, grid, .414758611,
                                          .414758611, original)[0], '已观测')
        for a, b in _merge_collinear_edges(edges):
            self.assertEqual(engine.sweep(a, b, states, grid, .414758611,
                                          .414758611, reduced)[0], '已观测')
        self.assertEqual(original, reduced)
        self.assertEqual(len(_merge_collinear_edges(edges)), 2)

    def test_single_goal_tree_matches_each_original_search(self):
        grid = {'x_min_m': -2., 'x_max_m': 2., 'z_min_m': 0.,
                'z_max_m': 5., 'cell_m': .1}
        states = np.full((50, 40), '已观测', dtype='<U3')
        states[15:21, 17:23] = '受阻'
        states[31:34, 32:35] = '未知'
        candidate = ConnectedBypassCandidate()
        start = (0., .6)
        radius = .414758611
        for side, xvalues in (('left', (.85, .95, 1.05, 1.15)),
                              ('right', (-.85, -.95, -1.05, -1.15))):
            goals = [(x, 3.5) for x in xvalues]
            paths = candidate._goal_paths(states, grid, start, goals, radius, side)
            search_start = (start[0] + (1e-8 if side == 'right' else -1e-8), start[1])
            for goal in goals:
                self.assertEqual(paths.get(goal), candidate.engine.search(
                    states, grid, search_start, goal, radius, radius, side))

    def test_live_global_time_requires_matched_same_boot_bridge(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        spec['evaluation_mode'] = pose['evidence_mode'] = 'live'
        spec['age_origin'] = 'host_monotonic'
        spec['camera_to_world']['source_kind'] = 'wearable_calibrated'
        spec['camera_to_world']['ground_validity'] = {
            'source': 'synthetic test bound', 'x_min_m': -2, 'x_max_m': 2,
            'z_near_m': .1, 'z_far_m': 5.1}
        spec['depth']['serial'] = 'synthetic-serial-for-source-gate-test'
        spec['color_intrinsics'] = copy.deepcopy(spec['intrinsics'])
        center['depth_intrinsics_sha256'] = intrinsics_fingerprint(spec['intrinsics'])
        center['color_intrinsics_sha256'] = intrinsics_fingerprint(spec['color_intrinsics'])
        spec['rgb_from_depth'].update(source_kind='sdk_current_profile',
                                      device_serial=spec['depth']['serial'],
                                      session_id=spec['session_id'],
                                      depth_intrinsics_sha256=intrinsics_fingerprint(spec['intrinsics']),
                                      color_intrinsics_sha256=intrinsics_fingerprint(spec['color_intrinsics']))
        spec['camera_to_world'].update(
            verification_status='verified', verification_method='synthetic source-gate test',
            session_id=spec['session_id'], source_epoch=1,
            reference_epoch=pose['reference_epoch'], boot_id=spec['boot_id'],
            device_serial=spec['depth']['serial'], depth_sha256='0' * 64,
            depth_intrinsics_sha256=intrinsics_fingerprint(spec['intrinsics']),
            color_intrinsics_sha256=intrinsics_fingerprint(spec['color_intrinsics']))
        spec['camera_to_world']['anchor_ground_matrix'] = (
            np.asarray(pose['T_anchor_camera']) @
            np.linalg.inv(np.asarray(spec['camera_to_world']['matrix']))).tolist()
        spec['camera_to_world']['anchor_ground_source'] = 'synthetic locked anchor'
        center['source_kind'] = 'wearable_measured_bound'
        center['valid_scope'] = 'full_wearable_head_motion'
        center.update(status='verified', device_serial='synthetic-serial-for-source-gate-test',
                      boot_id=spec['boot_id'], session_id=spec['session_id'],
                      source_epoch=1, reference_epoch=pose['reference_epoch'])
        obstacle['source_kind'] = 'depth_observed_complete_extent'
        task['static_floor_scope'] = 'controlled_single_chair'
        spec['global_time_bridge'] = {
            'sdk_clock_domain': 'timestamp_domain.global_time',
            'boot_id': spec['boot_id'], 'session_id': spec['session_id'],
            'source_epoch': 1, 'source_frame_id': 'f1',
            'rgb_sdk_timestamp_ms': pose['rgb_timestamp_ms'],
            'depth_sdk_timestamp_ms': spec['sdk_timestamp_ms'],
            'host_wall_at_receive_ms': 1060., 'host_mono_at_receive_ns': 10_025_000_000,
            'wall_mono_sample_skew_ns': 1000,
            'source': 'sdk_global_os_system_to_same_boot_host_wall'}
        with mocked_frames([synthetic_grid(False)]):
            accepted = ConnectedBypassCandidate(monotonic_clock=lambda: spec['evaluation_monotonic_s'],
                                                current_boot_id=spec['boot_id']).update(
                spec, '.', pose, task, obstacle, center)
        self.assertEqual(accepted['sdk_clock_domain'], 'timestamp_domain.global_time')
        self.assertEqual(accepted['deadline_clock_domain'], 'host_monotonic_same_boot')
        self.assertNotIn('输入或几何依据无效', accepted.get('reason', ''))
        wrong_boot = ConnectedBypassCandidate(monotonic_clock=lambda: spec['evaluation_monotonic_s'],
                                               current_boot_id='other-boot').update(
            spec, '.', pose, task, obstacle, center)
        self.assertIn('current_os_boot_id_mismatch',
                      {item['reason'] for item in wrong_boot['left']['missing']})
        cross_epoch_floor = copy.deepcopy(spec)
        cross_epoch_floor['camera_to_world']['source_epoch'] = 2
        denied_floor = ConnectedBypassCandidate(
            monotonic_clock=lambda: spec['evaluation_monotonic_s'],
            current_boot_id=spec['boot_id']).update(
                cross_epoch_floor, '.', pose, task, obstacle, center)
        self.assertIn('wearable_ground_source_binding_missing',
                      {item['reason'] for item in denied_floor['left']['missing']})
        older_center = copy.deepcopy(center)
        older_center['source_epoch'] = 0
        self.assertFalse(_center_bound_binding_valid(older_center, spec, pose))
        older_center['mount_id'] = 'physical-mount-a'
        older_center['wearing_fit_id'] = 'fitted-position-a'
        scoped = dict(spec, wearing_mount_id='physical-mount-a',
                      wearing_fit_id='fitted-position-a')
        self.assertTrue(_center_bound_binding_valid(older_center, scoped, pose))
        clock_times = iter((spec['evaluation_monotonic_s'], spec['frame_monotonic_s'] + .6))
        with mocked_frames([synthetic_grid(False)]):
            late = ConnectedBypassCandidate(monotonic_clock=lambda: next(clock_times),
                                            current_boot_id=spec['boot_id']).update(
                spec, '.', pose, task, obstacle, center)
        self.assertIn('计算完成时原帧', late['reason'])
        self.assertFalse(late['movement_permission'])
        crossing = copy.deepcopy(spec)
        crossing['global_time_bridge']['host_wall_at_receive_ms'] = 1700.
        wall_times = iter((spec['evaluation_monotonic_s'], spec['evaluation_monotonic_s'] + .04))
        with mocked_frames([synthetic_grid(False)]):
            wall_expired = ConnectedBypassCandidate(
                monotonic_clock=lambda: next(wall_times),
                current_boot_id=spec['boot_id']).update(
                    crossing, '.', pose, task, obstacle, center)
        self.assertIn('700ms', wall_expired['reason'])
        stale = copy.deepcopy(spec)
        stale['global_time_bridge']['host_wall_at_receive_ms'] = 1740.
        rejected = ConnectedBypassCandidate(monotonic_clock=lambda: spec['evaluation_monotonic_s'],
                                            current_boot_id=spec['boot_id']).update(
            stale, '.', pose, task, obstacle, center)
        self.assertIn('700ms', rejected['reason'])
        mismatch = copy.deepcopy(spec)
        mismatch['global_time_bridge']['source_epoch'] = 2
        rejected = ConnectedBypassCandidate(monotonic_clock=lambda: spec['evaluation_monotonic_s'],
                                            current_boot_id=spec['boot_id']).update(
            mismatch, '.', pose, task, obstacle, center)
        self.assertIn('global_time桥来源', rejected['reason'])

    def test_checked_frame_reuses_only_exact_raw_and_spec(self):
        spec, *_ = candidate_inputs()
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            Image.fromarray(scene(())).save(base / 'depth.png')
            candidate = ConnectedBypassCandidate()
            checked = candidate.check(spec, base)
            channels = _checked_result(spec, base, checked)
            self.assertEqual(channels['schema'], 'spatial-check-channels.v1')
            original = full_inspect(spec, base)
            for key in ('grid', 'floor_returns_per_third', 'obstacle_returns', 'ray_counts'):
                np.testing.assert_array_equal(channels[key], original[key],
                                              err_msg=key)
            self.assertTrue(np.asarray(channels['ground_qualified_cells']).all())
            changed = copy.deepcopy(spec)
            changed['frame_number'] += 1
            with self.assertRaisesRegex(ValueError, '不匹配'):
                _checked_result(changed, base, checked)
            forged = copy.deepcopy(checked)
            forged['result']['sdk_timestamp_ms'] += 1
            with self.assertRaisesRegex(ValueError, '来源或原时刻'):
                _checked_result(spec, base, forged)
            changed_grid = copy.deepcopy(checked)
            changed_grid['result']['ray_counts'][0][0][0][0] += 1
            with self.assertRaisesRegex(ValueError, '网格或射线内容'):
                _checked_result(spec, base, changed_grid)
            Image.fromarray(np.zeros((480, 640), dtype=np.uint16)).save(base / 'depth.png')
            with self.assertRaisesRegex(ValueError, '不匹配'):
                _checked_result(spec, base, checked)

    def test_observe_without_obstacle_arms_actual_same_anchor_cells(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        with mocked_frames([synthetic_grid(False), synthetic_grid()]):
            observed = candidate.observe_frame(spec, '.', pose, task, center)
            self.assertEqual(observed['status'], 'observed_only', observed['reason'])
            self.assertGreater(observed['observed_cells'], 0)
            self.assertIsNone(candidate.obstacle_record)
            self.assertEqual(candidate.locked_paths, {})
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            routed = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(routed['left']['status'], 'certified_observed', routed['left']['missing'])
        self.assertEqual(routed['right']['status'], 'certified_observed', routed['right']['missing'])
        self.assertFalse(routed['movement_permission'])

    def test_observe_reports_full_start_circle_only_after_real_cells(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        with mocked_frames([synthetic_grid(False), synthetic_grid()]):
            early = candidate.observe_frame(spec, '.', pose, task, center)
            self.assertEqual(early['start_circle']['status'], '未知')
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            armed = candidate.observe_frame(spec, '.', pose, task, center)
        self.assertEqual(armed['status'], 'observed_only')
        self.assertEqual(armed['start_circle']['status'], '已观测')
        self.assertTrue(armed['start_circle']['source_frame_ids'])
        self.assertFalse(armed['movement_permission'])

    def test_controlled_static_full_height_memory_keeps_original_deadline(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        scene_control = controlled_scene(spec, obstacle, task)
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        candidate = ConnectedBypassCandidate()
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13),
                            synthetic_grid(), clipped_grid(synthetic_grid(False), 0, 26)]):
            armed = candidate.observe_frame(spec, '.', pose, task, center,
                                            scene_control=scene_control)
            self.assertEqual(armed['status'], 'observed_only', armed['reason'])
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['scope']['far_m'] = 5.1
            current = candidate.update(spec, '.', pose, task, obstacle, center,
                                       scene_control=scene_control)
            self.assertEqual(current['left']['status'], 'certified_observed', current['left']['missing'])
            expired_audio = candidate.invalidate(current['valid_until_monotonic_s'],
                                                 boot_id=spec['boot_id'],
                                                 session_id=spec['session_id'], source_epoch=1)
            self.assertEqual(expired_audio['status'], 'unknown')
            self.assertTrue(expired_audio['static_memory_retained_without_permission'])
            self.assertTrue(candidate.static_free_cells)
            spec, pose = copy.deepcopy(spec), copy.deepcopy(pose)
            spec['source_frame_id'] = pose['frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] = 11.
            spec['evaluation_monotonic_s'] = 11.01
            spec['sdk_timestamp_ms'] = 2000
            pose['rgb_timestamp_ms'] = 2000
            pose['valid_until_ms'] = 2200
            spec['scope'].update(near_m=2.5, far_m=5.1)
            center['valid_until_s'] = 14.
            historical = candidate.update(spec, '.', pose, task, None, center,
                                          scene_control=scene_control)
        self.assertEqual(historical['obstacle_support']['mode'],
                         'controlled_static_obstacle_memory')
        self.assertEqual(historical['left']['status'], 'certified_observed',
                         historical['left']['missing'])
        cert = historical['left']['certificate']
        self.assertTrue(cert['conditional_on_controlled_static_scene'])
        self.assertTrue(cert['static_capture_pose_records'])
        self.assertIn('f2', cert['static_capture_pose_records'])
        self.assertTrue(any(cell['support_kind'] == 'controlled_static_free_memory'
                            and cell['static_free_original_dynamic_deadline_s'] < 11.
                            for cell in cert['swept_cells']))
        self.assertLessEqual(cert['earliest_expiry_s'], 11.2)
        self.assertFalse(historical['movement_permission'])
        unverified = dict(scene_control, no_other_movers_verified=False)
        revoked = candidate.update(spec, '.', pose, task, None, center,
                                   scene_control=unverified)
        self.assertEqual(revoked['status'], 'unknown')
        self.assertTrue(revoked['revoke_previous'])

    def test_new_block_inside_controlled_static_free_revokes_whole_scene(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        new_block = synthetic_grid(False)
        occupied = np.asarray(new_block['obstacle_returns'])
        occupied[15:18, 27:30] = 3
        new_block['obstacle_returns'] = occupied.tolist()
        candidate = ConnectedBypassCandidate()
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13),
                            synthetic_grid(), new_block]):
            candidate.observe_frame(spec, '.', pose, task, center, scene_control=control)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['scope']['far_m'] = 5.1
            valid = candidate.update(spec, '.', pose, task, obstacle, center,
                                     scene_control=control)
            self.assertEqual(valid['left']['status'], 'certified_observed')
            spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] += .03
            spec['evaluation_monotonic_s'] += .03
            spec['sdk_timestamp_ms'] += 30
            pose['rgb_timestamp_ms'] += 30
            pose['valid_until_ms'] += 30
            denied = candidate.update(spec, '.', pose, task, obstacle, center,
                                      scene_control=control)
        self.assertIn('出现新阻挡', denied['reason'])
        self.assertEqual(denied['status'], 'unknown')
        self.assertTrue(denied['revoke_previous'])

    def test_chair_edge_projection_jitter_blocks_local_cell_without_global_reset(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        edge = synthetic_grid()
        occupied = np.asarray(edge['obstacle_returns'])
        occupied[6, 23] = 3  # 投影到已知椅前/左侧两格量化带。
        edge['obstacle_returns'] = occupied.tolist()
        candidate = ConnectedBypassCandidate()
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13),
                            synthetic_grid(), edge]):
            candidate.observe_frame(spec, '.', pose, task, center, scene_control=control)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['scope']['far_m'] = 5.1
            first = candidate.update(spec, '.', pose, task, obstacle, center,
                                     scene_control=control)
            self.assertEqual(first['status'], 'candidate')
            spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] += .03
            spec['evaluation_monotonic_s'] += .03
            spec['sdk_timestamp_ms'] += 30
            pose['rgb_timestamp_ms'] += 30
            pose['valid_until_ms'] += 30
            after = candidate.update(spec, '.', pose, task, obstacle, center,
                                     scene_control=control)
        self.assertFalse(candidate.control_broken)
        near_blocked = [key for key, item in candidate.cells.items()
                        if 10 <= key[0] <= 14 and 21 <= key[1] <= 25 and item['state'] == '受阻']
        self.assertTrue(near_blocked, list(candidate.cells)[:20])
        self.assertNotIn('静态空闲区出现新阻挡', after.get('reason', ''))

    def test_no_controlled_scene_does_not_reuse_expired_full_height_air(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        candidate = ConnectedBypassCandidate()
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13),
                            synthetic_grid(), clipped_grid(synthetic_grid(False), 0, 26)]):
            candidate.observe_frame(spec, '.', pose, task, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['scope']['far_m'] = 5.1
            current = candidate.update(spec, '.', pose, task, obstacle, center)
            self.assertEqual(current['left']['status'], 'certified_observed')
            spec, pose, obstacle = copy.deepcopy(spec), copy.deepcopy(pose), dict(obstacle)
            spec['source_frame_id'] = pose['frame_id'] = obstacle['source_frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] = 11.
            spec['evaluation_monotonic_s'] = 11.01
            spec['sdk_timestamp_ms'] = pose['rgb_timestamp_ms'] = 2000
            pose['valid_until_ms'] = 2200
            spec['scope'].update(near_m=2.5, far_m=5.1)
            obstacle['valid_until_s'] = center['valid_until_s'] = 11.5
            denied = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(denied['left']['status'], 'unknown')
        self.assertIsNone(denied['left']['certificate'])
        self.assertFalse(denied['movement_permission'])

    def test_static_ttl_has_no_unmeasured_five_second_cap_but_scene_caps_it(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        task['static_floor_ttl_s'] = 12.
        task['static_free_ttl_s'] = 12.
        task['static_structure_ttl_s'] = 12.
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13)]):
            candidate = ConnectedBypassCandidate()
            observed = candidate.observe_frame(spec, '.', pose, task, center,
                                               scene_control=control)
        self.assertEqual(observed['status'], 'observed_only', observed['reason'])
        self.assertTrue(candidate.static_free_cells)
        self.assertTrue(all(item['static_expires_at_s'] <= control['valid_until_s']
                            for item in candidate.static_free_cells.values()))
        self.assertTrue(all(item['expires_at_s'] <= control['valid_until_s']
                            for item in candidate.floor_cells.values()))

    def test_known_chair_occlusion_preserves_only_previously_seen_full_height_cell(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        occluded = synthetic_grid(False)
        floor = np.asarray(occluded['floor_returns_per_third'])
        rays = np.asarray(occluded['ray_counts'])
        floor[18:23, 19:22] = 0
        rays[:, 18:23, 19:22] = 0
        occluded['floor_returns_per_third'] = floor.tolist()
        occluded['ray_counts'] = rays.tolist()
        candidate = ConnectedBypassCandidate()
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13),
                            synthetic_grid(), occluded]):
            candidate.observe_frame(spec, '.', pose, task, center, scene_control=control)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['scope']['far_m'] = 5.1
            candidate.update(spec, '.', pose, task, obstacle, center,
                             scene_control=control)
            spec, pose = copy.deepcopy(spec), copy.deepcopy(pose)
            spec['source_frame_id'] = pose['frame_id'] = 'f3'
            spec['frame_number'] = pose['depth_frame_id'] = pose['rgb_frame_id'] = 3
            spec['frame_monotonic_s'] = 11.
            spec['evaluation_monotonic_s'] = 11.01
            spec['sdk_timestamp_ms'] = pose['rgb_timestamp_ms'] = 2000
            pose['valid_until_ms'] = 2200
            center['valid_until_s'] = 14.
            candidate.update(spec, '.', pose, task, None, center,
                             scene_control=control)
        stored = candidate.cells.get((25, 20))
        self.assertIsNotNone(stored)
        self.assertEqual(stored['support_kind'], 'controlled_static_free_memory')
        self.assertTrue(stored['current_known_chair_occlusion'])

    def test_tracking_loss_clears_controlled_static_memory(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        control = controlled_scene(spec, obstacle, task)
        pose['T_anchor_camera'][2][3] = -.2
        spec['scope']['far_m'] = 1.4
        candidate = ConnectedBypassCandidate()
        with mocked_frames([clipped_grid(synthetic_grid(False), 0, 13)]):
            candidate.observe_frame(spec, '.', pose, task, center,
                                    scene_control=control)
        self.assertTrue(candidate.static_free_cells)
        lost = dict(pose, tracking='lost', T_anchor_camera=None)
        result = candidate.observe_frame(spec, '.', lost, task, center,
                                         scene_control=control)
        self.assertEqual(result['status'], 'unknown')
        self.assertTrue(result['revoke_previous'])
        self.assertEqual(candidate.static_free_cells, {})

    def test_moving_camera_ground_matrix_and_goal_change_keep_preobserved_map(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        anchor = np.asarray(pose['T_anchor_camera']) @ np.linalg.inv(
            np.asarray(spec['camera_to_world']['matrix']))
        spec['camera_to_world']['source_kind'] = 'wearable_calibrated'
        spec['camera_to_world']['anchor_ground_matrix'] = anchor.tolist()
        spec['camera_to_world']['anchor_ground_source'] = 'synthetic locked anchor'
        first_key = ConnectedBypassCandidate._map_identity(spec, pose, task, center, None)
        new_pose = copy.deepcopy(pose)
        new_pose['T_anchor_camera'][2][3] += .15
        moved = copy.deepcopy(spec)
        moved['camera_to_world']['matrix'] = (
            np.linalg.inv(anchor) @ np.asarray(new_pose['T_anchor_camera']) @
            np.asarray(moved['rgb_from_depth']['matrix'])).tolist()
        moved_task = dict(task, goal_center_xz_m=[0, 2.8])
        second_key = ConnectedBypassCandidate._map_identity(moved, new_pose, moved_task, center, None)
        self.assertEqual(first_key, second_key)
        ConnectedBypassCandidate._axes(moved, new_pose, moved_task)
        moved['camera_to_world']['matrix'][0][3] += .02
        with self.assertRaisesRegex(ValueError, '锁定地面锚不一致'):
            ConnectedBypassCandidate._axes(moved, new_pose, moved_task)

    def test_controlled_relative_relocalization_keeps_old_floor_source_only_with_budget(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        spec['depth']['serial'] = 'synthetic-serial'
        spec['color_intrinsics'] = copy.deepcopy(spec['intrinsics'])
        spec['source_epoch'] = 2
        pose['source_epoch'] = task['reference_epoch'] = pose['reference_epoch'] = 2
        spec['source_frame_id'] = pose['frame_id'] = f"{spec['session_id']}:epoch2:3"
        scene = controlled_scene(spec, obstacle, task)
        scene['source_epoch'] = 2
        ground = spec['camera_to_world']
        old_anchor = np.asarray(pose['T_anchor_camera']) @ np.linalg.inv(
            np.asarray(ground['matrix']))
        old_from_new = np.eye(4)
        old_from_new[0, 3] = .1
        ground.update(source_kind='wearable_calibrated', source='synthetic old measured floor',
                      verification_status='verified', verification_method='synthetic two-view test',
                      session_id=spec['session_id'], source_epoch=1, reference_epoch=1,
                      boot_id=spec['boot_id'], device_serial=spec['depth']['serial'],
                      depth_sha256='a' * 64,
                      depth_intrinsics_sha256=intrinsics_fingerprint(spec['intrinsics']),
                      color_intrinsics_sha256=intrinsics_fingerprint(spec['color_intrinsics']),
                      source_anchor_ground_matrix=old_anchor.tolist(),
                      source_anchor_source_epoch=1, source_anchor_reference_epoch=1,
                      anchor_ground_matrix=(np.linalg.inv(old_from_new) @ old_anchor).tolist(),
                      anchor_ground_source='old measured floor plus VisualMap')
        quality = {'reason': 'ok', 'inliers': 50, 'inlier_ratio': .7,
                   'reprojection_median_px': .5, 'depth_residual_median_m': .02,
                   'translation_m': .3, 'rotation_deg': 5,
                   'inlier_span_px': [200, 150]}
        ground['relocalization'] = {
            'old_source_epoch': 1, 'old_reference_epoch': 1,
            'new_source_epoch': 2, 'new_reference_epoch': 2,
            'old_keyframe_frame_id': f"{spec['session_id']}:epoch1:100",
            'first_new_frame_id': f"{spec['session_id']}:epoch2:1",
            'second_new_frame_id': f"{spec['session_id']}:epoch2:2",
            'new_source_frame_id': spec['source_frame_id'],
            'method': 'VisualMap', 'status': 'verified',
            'source': 'synthetic two-view relative registration',
            'T_old_anchor_new_anchor': old_from_new.tolist(),
            'old_task_forward_anchor': [0, 0, 1],
            'quality': {'direct_pnp': quality, 'second_view_independent': quality,
                        'consistency_disagreement': {'translation_m': .01,
                                                     'rotation_deg': .1}},
            'field_error_budget_m': .05,
            'field_error_budget_source': 'synthetic trial epsilon allocation'}
        center['geometry_error_m'] = .1
        self.assertTrue(_wearable_ground_binding_valid(ground, spec, pose, task, center, scene))
        self.assertFalse(_wearable_ground_binding_valid(ground, spec, pose, task, center, None))
        bad = copy.deepcopy(ground)
        bad['relocalization']['quality']['consistency_disagreement']['translation_m'] = .2
        self.assertFalse(_wearable_ground_binding_valid(bad, spec, pose, task, center, scene))
        bad = copy.deepcopy(ground)
        bad['relocalization']['old_task_forward_anchor'] = [1, 0, 0]
        self.assertFalse(_wearable_ground_binding_valid(bad, spec, pose, task, center, scene))

    def test_partial_observed_blocking_segment_only_gives_parallel_advice(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        spec['depth']['serial'] = 'synthetic-serial-for-partial-gate-test'
        spec['color_intrinsics'] = copy.deepcopy(spec['intrinsics'])
        ground = spec['camera_to_world']
        ground.update(source_kind='wearable_calibrated', source='synthetic bound floor',
                      verification_status='verified', verification_method='synthetic test',
                      session_id=spec['session_id'], source_epoch=1, reference_epoch=1,
                      boot_id=spec['boot_id'], device_serial=spec['depth']['serial'],
                      depth_sha256='b' * 64,
                      depth_intrinsics_sha256=intrinsics_fingerprint(spec['intrinsics']),
                      color_intrinsics_sha256=intrinsics_fingerprint(spec['color_intrinsics']),
                      ground_validity={'source': 'synthetic floor scope', 'x_min_m': -2,
                                       'x_max_m': 2, 'z_near_m': .1, 'z_far_m': 5.1})
        pose['T_anchor_camera'][2][3] = -.2
        anchor = np.asarray(pose['T_anchor_camera']) @ np.linalg.inv(
            np.asarray(ground['matrix']))
        ground['anchor_ground_matrix'] = anchor.tolist()
        ground['anchor_ground_source'] = 'synthetic floor anchor'
        spec['rgb_from_depth'].update(source_kind='sdk_current_profile',
                                      source='synthetic current profile',
                                      device_serial=spec['depth']['serial'],
                                      session_id=spec['session_id'],
                                      depth_intrinsics_sha256=intrinsics_fingerprint(spec['intrinsics']),
                                      color_intrinsics_sha256=intrinsics_fingerprint(spec['color_intrinsics']))
        center.update(source_kind='wearable_measured_bound', status='verified',
                      valid_scope='full_wearable_head_motion',
                      device_serial=spec['depth']['serial'], boot_id=spec['boot_id'],
                      session_id=spec['session_id'], source_epoch=1, reference_epoch=1,
                      depth_intrinsics_sha256=intrinsics_fingerprint(spec['intrinsics']),
                      color_intrinsics_sha256=intrinsics_fingerprint(spec['color_intrinsics']))
        task.update(forward_continuation_m=.2,
                    forward_continuation_source='synthetic stop margin')
        candidate = ConnectedBypassCandidate()
        measured_block = synthetic_grid(False)
        occupied = np.asarray(measured_block['obstacle_returns'])
        occupied[16:20, 18:22] = 3
        measured_block['obstacle_returns'] = occupied.tolist()
        with mocked_frames([synthetic_grid(False), measured_block]):
            candidate.observe_frame(spec, '.', pose, task, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            spec['camera_to_world']['matrix'] = (
                np.linalg.inv(anchor) @ np.asarray(pose['T_anchor_camera']) @
                np.asarray(spec['rgb_from_depth']['matrix'])).tolist()
            obstacle.update(source_kind='observed_depth_partial_extent',
                            extent_complete=False)
            result = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(result['status'], 'advice_candidate',
                         result.get('reason') or result['left']['missing'])
        self.assertEqual(result['obstacle_support']['mode'],
                         'current_partial_observed_blocking_segment')
        self.assertFalse(result['obstacle_support']['full_rear_known'])
        self.assertEqual(result['left']['status'], 'certified_observed', result['left']['missing'])
        self.assertEqual(result['right']['status'], 'certified_observed', result['right']['missing'])
        self.assertGreater(result['left']['target_center_xz_m'][0], 0)
        self.assertLess(result['right']['target_center_xz_m'][0], 0)
        for side in ('left', 'right'):
            self.assertTrue(result[side]['certificate']['advice_only'])
            self.assertFalse(result[side]['certificate']['completion_eligible'])
            self.assertFalse(result[side]['certificate']['obstacle_rear_cleared_geom_only'])
        self.assertFalse(result['movement_permission'])
        too_short = dict(task, forward_continuation_m=2.)
        denied = ConnectedBypassCandidate().update(spec, '.', pose, too_short,
                                                   obstacle, center)
        self.assertIn('出口', denied['reason'])
        wrong_label = dict(obstacle, source_kind='depth_observed_complete_extent')
        denied = ConnectedBypassCandidate().update(spec, '.', pose, task,
                                                   wrong_label, center)
        self.assertEqual(denied['status'], 'unknown')

    def test_synthetic_partial_fixture_keeps_explicit_fixture_identity(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        pose['T_anchor_camera'][2][3] = -.2
        task.update(forward_continuation_m=.2,
                    forward_continuation_source='synthetic stop margin')
        candidate = ConnectedBypassCandidate()
        with mocked_frames([synthetic_grid(False), synthetic_grid()]):
            candidate.observe_frame(spec, '.', pose, task, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            obstacle['extent_complete'] = False
            result = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(result['status'], 'advice_candidate',
                         result.get('reason') or result['left']['missing'])
        self.assertEqual(result['evidence_type'], 'synthetic_fixture')
        self.assertEqual(result['obstacle_support']['mode'],
                         'synthetic_partial_observed_segment')
        self.assertTrue(result['left']['certificate']['advice_only'])
        self.assertFalse(result['movement_permission'])


if __name__ == '__main__':
    unittest.main()

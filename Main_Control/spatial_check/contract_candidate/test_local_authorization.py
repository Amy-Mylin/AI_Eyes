"""正常主控本地批准只接受空间真签证；测试对象为合同形状，不代表现场通过。"""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classroom_guidance_provider import certify_bypass


class LocalAuthorizationTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.spec = {'evaluation_mode': 'live', 'boot_id': 'boot-a',
            'session_id': 'session-a', 'source_epoch': 1,
            'source_frame_id': 'rgb-10', 'frame_number': 10,
            'depth': {'serial': 'd435i-a'},
            'camera_to_world': {'source_kind': 'wearable_calibrated',
                'verification_status': 'verified',
                'ground_validity': {'source': '现场地面'},
                'anchor_ground_source': '现场地面',
                'anchor_ground_matrix': [[1,0,0,0],[0,1,0,0],
                                         [0,0,1,0],[0,0,0,1]],
                'depth_intrinsics_sha256': 'depth-sha',
                'color_intrinsics_sha256': 'color-sha',
                'source': '现场地面+同锚位姿'},
            'sdk_timestamp_domain': 'timestamp_domain.global_time',
            'frame_monotonic_s': 99.8}
        self.pose = {'tracking': 'tracking', 'reference_epoch': 1}
        self.task = {'task_axis_locked': True, 'task_forward_source': '起步核定轴'}
        self.config = {'floor_reference': {'status': 'verified',
            'camera_to_world': {'source_kind': 'wearable_calibrated'},
            'ground_validity': {'source': '现场地面'},
            'session_id': 'session-a', 'source_epoch': 1,
            'reference_epoch': 1, 'boot_id': 'boot-a',
            'device_serial': 'd435i-a',
            'depth_intrinsics_sha256': 'depth-sha',
            'color_intrinsics_sha256': 'color-sha'},
            'task_axis': {'status': 'confirmed_startup_alignment',
                'session_id': 'session-a', 'source_epoch': 1,
                'reference_epoch': 1},
            'center_bound': {'status': 'verified', 'max_offset_m': .08,
                'geometry_error_m': .04, 'valid_until_s': 110.,
                'source_kind': 'wearable_measured_bound',
                'session_id': 'session-a', 'source_epoch': 1,
                'boot_id': 'boot-a', 'device_serial': 'd435i-a',
                'source': '本轮实测偏移界', 'valid_scope': {'session_id': 'session-a'}}}
        cell = {'row': 1, 'col': 2, 'floor_source_frame_id': 'rgb-10',
            'dynamic_source_frame_id': 'rgb-10', 'support_kind': 'current_dynamic',
            'expires_at_s': 100.2}
        segments = {name: {'status': '已观测', 'earliest_expiry_s': 100.2,
            'covered_cells': 1, 'missing': []}
            for name in ('approach', 'alongside', 'turn', 'exit')}
        side = {'status': 'certified_observed', 'missing': [],
            'segments': segments,
            'certificate': {'swept_cells': [cell],
                'source_frame_ids': ['rgb-10'], 'earliest_expiry_s': 100.2,
                'turn_envelope': 'axis_aligned_square_enclosing_body_circumcircle',
                'effective_radius_m': .46475,
                'conditional_on_controlled_static_scene': False}}
        self.bypass = {'schema': 'local-bypass-evidence.v1', 'status': 'candidate',
            'evidence_type': 'saved_or_live_depth', 'revoke_previous': False,
            'movement_permission': False, 'boot_id': 'boot-a',
            'session_id': 'session-a', 'source_epoch': 1,
            'source_frame_id': 'rgb-10', 'sequence': 10,
            'reference_epoch': 1,
            'sdk_clock_domain': 'timestamp_domain.global_time',
            'deadline_clock_domain': 'host_monotonic_same_boot',
            'coordinate_frame': 'task_ground_x_left_z_forward',
            'observed_at_monotonic_s': 99.8,
            'source_valid_until_monotonic_s': 100.3,
            'valid_until_monotonic_s': 100.2,
            'obstacle_id': 'chair-1', 'ground_source': '现场地面+同锚位姿',
            'task_forward_source': '起步核定轴',
            'obstacle_support': {'mode': 'current_depth_extent',
                                 'source_frame_id': 'rgb-10'},
            'envelope': {'body_radius_m': .34475,
                'camera_foot_to_body_center_bound_m': .08,
                'geometry_error_bound_m': .04,
                'effective_radius_m': .46475,
                'offset_bound_source': '本轮实测偏移界',
                'valid_scope': {'session_id': 'session-a'}},
            'right': side, 'left': {'status': 'unknown'}}

    def approve(self, *, armed=True):
        return certify_bypass(self.bypass, self.spec, self.pose, self.task,
            self.config, armed=armed, now_s=self.now)

    def test_normal_local_authorization_selects_one_current_side_without_input_approval(self):
        result = self.approve()
        self.assertTrue(result['approved'])
        self.assertTrue(result['movement_permission'])
        self.assertEqual(result['side'], 'right')
        self.assertEqual(result['obstacle_id'], 'chair-1')
        self.assertLessEqual(result['valid_until_mono_ms'], 100200)

    def test_both_real_certified_sides_are_exposed_with_shared_earliest_deadline(self):
        self.bypass['left'] = copy.deepcopy(self.bypass['right'])
        self.bypass['left']['certificate']['earliest_expiry_s'] = 100.15
        result = self.approve()
        self.assertTrue(result['approved'])
        self.assertEqual(result['sides'], ['right', 'left'])
        self.assertEqual(result['valid_until_mono_ms'], 100150)

    def test_partial_observed_blocking_segment_grants_advice_only_side(self):
        self.bypass['status'] = 'advice_candidate'
        self.bypass['obstacle_support']['mode'] = 'current_partial_observed_blocking_segment'
        self.bypass['right']['certificate']['advice_only'] = True
        self.assertTrue(self.approve()['approved'])
        self.bypass['right']['certificate']['advice_only'] = False
        self.assertFalse(self.approve()['approved'])

    def test_missing_or_stale_fact_never_grants_movement(self):
        for change in ('unarmed','old_frame','bad_boot','bad_offset','static_memory',
                       'missing_exit','expired','revoked','lost_pose','unmeasured_floor'):
            bypass, spec, pose, config = (copy.deepcopy(self.bypass),
                copy.deepcopy(self.spec), copy.deepcopy(self.pose),
                copy.deepcopy(self.config))
            armed = True
            if change == 'unarmed': armed = False
            if change == 'old_frame': bypass['source_frame_id'] = 'rgb-9'
            if change == 'bad_boot': bypass['boot_id'] = 'old-boot'
            if change == 'bad_offset': bypass['envelope']['camera_foot_to_body_center_bound_m'] = 0.
            if change == 'static_memory':
                bypass['right']['certificate']['conditional_on_controlled_static_scene'] = True
            if change == 'missing_exit':
                bypass['right']['segments']['exit']['status'] = '未知'
            if change == 'expired': bypass['valid_until_monotonic_s'] = 99.9
            if change == 'revoked': bypass['revoke_previous'] = True
            if change == 'lost_pose': pose['tracking'] = 'lost'
            if change == 'unmeasured_floor': config['floor_reference']['status'] = 'pending_site_measurement'
            with self.subTest(change=change):
                result = certify_bypass(bypass, spec, pose, self.task, config,
                    armed=armed, now_s=self.now)
                self.assertFalse(result['approved'])
                self.assertFalse(result['movement_permission'])


if __name__ == '__main__':
    unittest.main()

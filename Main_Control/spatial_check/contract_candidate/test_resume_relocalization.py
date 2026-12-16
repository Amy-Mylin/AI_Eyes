"""暂停后仅双视图PnP一致且落在开发ε内才继承旧视觉锚。"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classroom_guidance_runtime import ClassroomGuidanceRuntime
from classroom_guidance_provider import ClassroomGuidanceProvider
from producer import ObstacleContractPlayer


class ResumeRelocalizationTest(unittest.TestCase):
    def test_original_measurement_identity_is_retained_only_with_current_registration(self):
        profile = {'device_serial': 'serial', 'depth_intrinsics_sha256': 'd',
            'color_intrinsics_sha256': 'c',
            'wearing_continuity': {'status': 'same_worn_session',
                'source': 'retained_live_capture', 'wearing_change_observed': False,
                'session_id': 'walk', 'boot_id': 'boot',
                'source_capture': 'd435i:serial', 'device_serial': 'serial',
                'from_source_epoch': 1, 'to_source_epoch': 2}}
        frame = SimpleNamespace(session_id='walk', source_capture='d435i:serial',
            frame_id='walk:epoch2:10', calibration=profile)
        source = {'status': 'verified', 'session_id': 'walk',
            'source_epoch': 1, 'reference_epoch': 1, 'boot_id': 'boot',
            'device_serial': 'serial', 'depth_intrinsics_sha256': 'd',
            'color_intrinsics_sha256': 'c'}
        config = {'floor_reference': dict(source),
            'center_bound': dict(source),
            'task_axis': {**source, 'status': 'confirmed_startup_alignment'}}
        pose = {'reference_epoch': 1, 'relocalization': {
            'status': 'verified', 'method': 'VisualMap',
            'old_source_epoch': 1, 'old_reference_epoch': 1,
            'new_source_epoch': 2, 'new_reference_epoch': 1,
            'new_source_frame_id': 'walk:epoch2:10'}}
        self.assertIsNone(ClassroomGuidanceProvider._binding_error(
            config, frame, 2, pose, 'boot'))
        frame.calibration = {key: value for key, value in profile.items()
                             if key != 'wearing_continuity'}
        self.assertEqual(ClassroomGuidanceProvider._binding_error(
            config, frame, 2, pose, 'boot'), 'center_bound_source_mismatch')
        frame.calibration = profile
        pose['relocalization']['new_source_frame_id'] = 'walk:epoch2:9'
        self.assertEqual(ClassroomGuidanceProvider._binding_error(
            config, frame, 2, pose, 'boot'), 'floor_reference_source_mismatch')

    def test_second_independent_view_verifies_old_anchor_without_copying_old_epoch(self):
        async def run():
            class Capture:
                session = 'walk'
                epoch = 2
                capture_boot_id = 'boot'
                guidance_config_path = None
            capture = Capture()
            source = ObstacleContractPlayer(session='walk', producer_id='main',
                clock_id='clock', evidence_mode='live')
            old = {'session_id': 'walk', 'source_epoch': 1,
                'reference_epoch': 1, 'anchor_source_epoch': 1,
                'anchor_reference_epoch': 1, 'boot_id': 'boot',
                'source_capture': 'd435i:serial', 'device_serial': 'serial',
                'depth_intrinsics_sha256': 'd', 'color_intrinsics_sha256': 'c',
                'T_old_anchor_reference': np.eye(4).tolist(),
                'features': {'des': np.ones((80, 32), dtype=np.uint8)},
                'source_frame_id': 'old-frame'}
            runtime = ClassroomGuidanceRuntime(capture, source,
                config={'obstacle_detection': {'min_blocked_cells': 3,
                    'stable_overlap_iou': .25},
                    'scope': {'left_m': -1.625, 'right_m': 1.625, 'far_m': 4.35},
                    'center_bound': {'geometry_error_m': .05,
                                     'source': '本轮保守开发ε'},
                    'task_axis': {'task_forward_anchor': [0, 0, 1]}},
                loop=asyncio.get_running_loop(), resume_reference=old)
            runtime.fast_tracker.previous = old['features']
            quality = {'reason': 'ok', 'inliers': 80, 'inlier_ratio': .7,
                'reprojection_median_px': .5, 'inlier_span_px': [200, 150],
                'depth_residual_median_m': .04}
            direct = [np.eye(4), np.eye(4)]
            direct[1][2, 3] = -.01
            runtime.fast_tracker.visual.estimate = lambda *args: (
                direct.pop(0), quality)
            calibration = {'device_serial': 'serial',
                'depth_intrinsics_sha256': 'd', 'color_intrinsics_sha256': 'c'}
            first_frame = SimpleNamespace(session_id='walk', source_capture='d435i:serial',
                frame_id='new-1', calibration=calibration)
            second_frame = SimpleNamespace(session_id='walk', source_capture='d435i:serial',
                frame_id='new-2', calibration=calibration)
            first = runtime._relocalize(first_frame,
                {'tracking': 'initializing', 'reference_epoch': 1,
                 'T_anchor_camera': np.eye(4).tolist()})
            self.assertEqual(first['relocalization']['status'], 'provisional_visual_match')
            local_second = np.eye(4)
            local_second[2, 3] = .01
            second = runtime._relocalize(second_frame,
                {'tracking': 'tracking', 'reference_epoch': 1,
                 'T_anchor_camera': local_second.tolist()})
            relation = second['relocalization']
            self.assertEqual(relation['status'], 'verified')
            self.assertEqual(relation['old_source_epoch'], 1)
            self.assertEqual(relation['new_source_epoch'], 2)
            self.assertEqual(relation['new_source_frame_id'], 'new-2')
            self.assertLess(relation['quality']['consistency_disagreement']['translation_m'], .001)
            runtime.close()
        asyncio.run(run())


if __name__ == '__main__':
    unittest.main()

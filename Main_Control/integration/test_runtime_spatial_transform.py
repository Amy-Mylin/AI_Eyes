"""仅合成已核外参夹具核RGB→原深度位姿变换方向；不充实景标定。"""

import copy
import itertools
from pathlib import Path
import unittest

import numpy as np

from runtime import IntegrationRuntime, frame_from_packet
from input import SceneCaptureReplay
from task_direction import IDENTITY


CAPTURE = Path(__file__).resolve().parents[2] / 'Scene_Capture/captures/20261109_165408'


class TransformTests(unittest.TestCase):
    def test_rgb_pose_composes_verified_depth_to_rgb_only(self):
        source = SceneCaptureReplay(CAPTURE)
        first, second = [packet for _, packet in zip(range(2), source)]
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     verify_task_event=lambda event: True,
                                     verify_space_context=lambda packet, context: True)
        initial = runtime.handle_packet(first)['pose']
        vector = [0, 0, 1]
        declaration = {'event_type': 'task_reference_declared',
                       'vector_source': 'explicit_initial_task_reference',
                       'source_category': 'existing_task_initialization_reference',
                       'is_explicit': True, 'evidence_mode': 'upstream_task_event',
                       'event_id': 'test-task-ref', 'source_evidence_id': 'synthetic-test-only',
                       'vector_anchor': vector,
                       'valid_until_ms': second.meta['timestamps']['rgb_ms'] + 200,
                       **{key: initial[key] for key in IDENTITY}}
        self.assertTrue(runtime.declare_task_reference(vector, declaration)['accepted'])
        frame = frame_from_packet(second, CAPTURE.name, 'd435i-rgbd')
        pose = runtime.pipeline.local.update(frame)
        task_status = runtime.task_direction.observe(pose)
        self.assertEqual(task_status['task_status'], 'confirmed_by_upstream_event')
        packet = copy.deepcopy(second)
        extr = packet.meta['calibration']['depth_to_color_device_report']
        rotation = np.asarray(extr['rotation']).reshape(3, 3, order='F')
        cross = {'status': 'verified', 'batch_id': packet.meta['session_id'],
                 'rotation_row_major': rotation.reshape(-1).tolist(),
                 'translation_m': extr['translation']}
        packet.meta['calibration']['cross_pixel'] = cross
        packet.meta['validity']['cross_pixel'] = True
        body = {'source': 'synthetic_test_profile', 'width_m': .4, 'height_m': 1.6,
                'depth_m': .3, 'clearance_m': .05}
        ground = {'matrix': [[-1, 0, 0, 0], [0, -1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
                  'source': 'synthetic_test_ground_only'}
        spec = {'session_id': packet.meta['session_id'], 'source_frame_id': frame.frame_id,
                'frame_number': frame.depth_frame_id, 'sdk_timestamp_ms': frame.depth_timestamp_ms,
                'sdk_timestamp_domain': frame.depth_clock,
                'frame_monotonic_s': 10.0, 'evaluation_monotonic_s': 10.01,
                'max_age_s': .5, 'evaluation_mode': 'offline_replay',
                'age_origin': 'offline_injected',
                'calibration_version': packet.meta['calibration']['version'],
                'body_profile_version': 'synthetic-test-profile-v1',
                'depth': {'png': f'depth/{frame.frame_id}.png',
                          'scale_m': packet.meta['calibration']['depth_scale_m']},
                'body': body, 'camera_to_world': ground}
        task = {'task_forward_anchor': vector, 'body_forward_anchor': vector,
                'task_source': task_status['direction_source'],
                'valid_until_monotonic_s': 10.4}
        context = {'schema': 'integration-spatial-context.v1', 'mode': 'production',
                   'session_id': packet.meta['session_id'], 'stream_id': 'd435i-rgbd',
                   'calibration_version': packet.meta['calibration']['version'],
                   'camera_frame': 'depth_optical', 'base_dir': str(CAPTURE),
                   'spatial_input': spec, 'task': task,
                   'ground_evidence': {'session_id': packet.meta['session_id'],
                                       'calibration_version': packet.meta['calibration']['version'],
                                       'camera_frame': 'depth_optical', 'camera_to_world': ground,
                                       'valid_until_monotonic_s': 10.4},
                   'body_profile': {'status': 'ready_for_spatial_review',
                                    'session_id': packet.meta['session_id'],
                                    'version': 'synthetic-test-profile-v1', 'body': body,
                                    'valid_until_monotonic_s': 10.4},
                   'body_direction_evidence': {'source_capture': CAPTURE.name,
                                               'run_id': frame.run_id,
                                               'session_id': packet.meta['session_id'],
                                               'stream_id': frame.stream_id,
                                               'frame_id': frame.frame_id,
                                               'clock': frame.clock,
                                               'reference_epoch': pose['reference_epoch'],
                                               'vector_anchor': vector,
                                               'valid_until_ms': frame.rgb_timestamp_ms + 100}}
        captured = []
        runtime.spatial_engine.update = lambda spec, base, depth_pose, task: captured.append(depth_pose) or {
            'schema': 'spatial-check-result.v2', 'movement_permission': False, 'verdict': '未知',
            'reason': 'synthetic transform direction test only'}
        result = runtime._production_spatial(packet, frame, pose, task_status, context,
                                             frame.depth_timestamp_ms)
        self.assertIsNotNone(result)
        self.assertEqual(len(captured), 1)
        t_rgb_depth = np.eye(4)
        t_rgb_depth[:3, :3] = rotation
        t_rgb_depth[:3, 3] = extr['translation']
        expected = np.asarray(pose['T_anchor_camera']) @ t_rgb_depth
        self.assertTrue(np.allclose(captured[0]['T_anchor_camera'], expected))
        self.assertFalse(np.allclose(captured[0]['T_anchor_camera'], pose['T_anchor_camera']))
        packet.meta['calibration']['cross_pixel']['status'] = 'unverified'
        self.assertIsNone(runtime._production_spatial(packet, frame, pose, task_status, context,
                                                      frame.depth_timestamp_ms))
        packet.meta['calibration']['cross_pixel']['status'] = 'verified'
        for field, wrong in (('frame_id', 'wrong-frame'), ('clock', 'wrong-clock'),
                             ('reference_epoch', pose['reference_epoch'] + 1),
                             ('valid_until_ms', frame.depth_timestamp_ms)):
            changed = copy.deepcopy(context)
            changed['body_direction_evidence'][field] = wrong
            with self.subTest(field=field):
                self.assertIsNone(runtime._production_spatial(
                    packet, frame, pose, task_status, changed, frame.depth_timestamp_ms))


if __name__ == '__main__':
    unittest.main()

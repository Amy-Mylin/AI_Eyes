"""合成射线验证连续局部图与全身扫掠；不代表真人行动验收。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from engine import SpatialEngine
from test_check import scene, settings


def event(frame, boxes=(), shifted=False):
    spec = settings('depth.png')
    spec['scope'].update(left_m=-0.9 if shifted else -0.8,
                         right_m=0.9 if shifted else 0.8,
                         near_m=0.2 if shifted else 1.5,
                         far_m=1.2 if shifted else 2.5)
    spec['body'].update(width_m=0.2, height_m=0.8, depth_m=0.2, clearance_m=0.05)
    spec.update(source_frame_id=f'f{frame}', frame_number=frame,
                evidence_type='synthetic_first_hit_z16', development_fixture=True,
                calibration_version='synthetic-fixed-v1', body_profile_version='synthetic-body-v1',
                sdk_timestamp_ms=1000 + frame * 30, sdk_timestamp_domain='synthetic_domain',
                frame_monotonic_s=10 + frame * .03, evaluation_monotonic_s=10 + frame * .03 + .01)
    pose = {'tracking': 'tracking', 'reference_epoch': 1, 'T_anchor_camera':
            [[1, 0, 0, -0.65 if shifted else 0],
             [0, 1, 0, 0.5 if shifted else 0],
             [0, 0, 1, 1.5 if shifted else 0], [0, 0, 0, 1]],
            'frame_id': f'f{frame}', 'session_id': spec['session_id'],
            'valid_until_ms': 1200 + frame * 30, 'clock': 'synthetic_domain',
            'rgb_timestamp_ms': 1000 + frame * 30}
    task = {'map_scope': {'x_min_m': -0.8, 'x_max_m': 0.8, 'z_min_m': 1.5, 'z_max_m': 2.5,
                          'cell_m': 0.05, 'source': 'synthetic finite map',
                          'cell_source': 'synthetic provisional'},
            'origin_anchor_m': [0, 1, 0], 'task_forward_anchor': [0, 0, 1],
            'body_forward_anchor': [0, 0, 1], 'start_anchor_m': [0, 1, 1.72],
            'goal_anchor_m': [0, 1, 2.34], 'task_source': 'synthetic',
            'task_id': 'synthetic_forward_task',
            'body_direction_source': 'synthetic', 'start_source': 'synthetic',
            'goal_source': 'synthetic', 'body_heading_tolerance_deg': 5,
            'body_heading_tolerance_source': 'synthetic provisional',
            'max_pose_step_m': 2.0, 'max_pose_turn_deg': 20,
            'pose_jump_source': 'synthetic provisional', 'map_ttl_s': 0.5,
            'map_ttl_source': 'synthetic provisional',
            'max_pose_frame_skew_ms': 35, 'pose_frame_skew_source': 'synthetic provisional'}
    if shifted:
        spec['camera_to_world']['matrix'][1][3] = 0.5
        local_boxes = [(0.65 - right, 0.65 - left, near - 1.5, far - 1.5, top)
                       for left, right, near, far, top in boxes]
        image = scene(local_boxes, camera_height_m=0.5)
    else:
        image = scene(boxes)
    return spec, pose, task, image


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.base = Path(self.folder.name)
        self.engine = SpatialEngine()

    def tearDown(self):
        self.folder.cleanup()

    def update(self, frame, boxes=(), modify=None, shifted=False):
        spec, pose, task, image = event(frame, boxes, shifted)
        if modify:
            modify(spec, pose, task)
        Image.fromarray(image).save(self.base / 'depth.png')
        return self.engine.update(spec, self.base, pose, task)

    def test_ray_occlusion_keeps_unseen_return_unknown(self):
        open_result = self.update(1)
        self.assertEqual(open_result['action_candidate'], 'STRAIGHT', open_result['reason'])
        self.assertFalse(open_result['movement_permission'])

        self.assertTrue(open_result['development_decision']['actionable_in_replay'])
        center_box = [(-0.2, 0.2, 2.0, 2.12, 0.8)]
        center_first = self.update(2, center_box)
        self.assertEqual(center_first['action_candidate'], 'OBSERVE')
        self.assertFalse(center_first['development_decision']['actionable_in_replay'])
        shifted = self.update(3, center_box, shifted=True)
        self.assertEqual(shifted['action_candidate'], 'OBSERVE')

    def test_changed_ground_validity_revokes_existing_map(self):
        first = self.update(1)
        self.assertEqual(first['action_candidate'], 'STRAIGHT')

        def limit_ground(spec, pose, task):
            spec['camera_to_world']['ground_validity'] = {
                'source': 'synthetic calibration near segment',
                'x_min_m': -0.3, 'x_max_m': 0.3, 'z_near_m': 1.5, 'z_far_m': 2.0}

        changed = self.update(2, modify=limit_ground)
        self.assertEqual(changed['action_candidate'], 'OBSERVE')
        self.assertIn('旧地图已撤销', changed['reason'])

    def test_truth_grid_detour_connection_block_and_restore(self):
        _, _, task, _ = event(1)
        grid = task['map_scope']
        states = np.full((20, 32), '已观测', dtype='<U3')
        start, goal = (0, 1.72), (0, 2.34)
        engine = self.engine
        self.assertEqual(engine.decide_grid(states, grid, start, goal, .15, .15)[0], 'STRAIGHT')
        states[9:13, 13:19] = '受阻'
        first = engine.decide_grid(states, grid, start, goal, .15, .15)
        self.assertIn(first[0], ('DETOUR_LEFT', 'DETOUR_RIGHT'))
        self.assertGreater(len(first[2]), 4)
        if first[0] == 'DETOUR_LEFT':
            states[5:17, 20:32] = '受阻'
        else:
            states[5:17, :12] = '受阻'
        second = engine.decide_grid(states, grid, start, goal, .15, .15)
        self.assertNotEqual(second[0], first[0])
        states[5:17, :] = '已观测'
        states[9:13, 13:19] = '受阻'
        self.assertEqual(engine.decide_grid(states, grid, start, goal, .15, .15)[0], first[0])
        self.assertEqual(engine.sweep((0, 1.51), (0, 1.8), states, grid, .15, .15)[0], '未知')


if __name__ == '__main__':
    unittest.main()

"""同任务位姿移动下界与站定补看只用当前有源几何。"""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from classroom_guidance_provider import ClassroomGuidanceProvider, load_candidate_config


HERE = Path(__file__).resolve().parent


class MotionContextTest(unittest.TestCase):
    def make_provider(self):
        config = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
        config['center_bound'] = {'status': 'verified', 'max_offset_m': .05,
                                  'geometry_error_m': .02}
        body = json.loads((HERE.parent / 'fixed_person_trial.json').read_text('utf-8'))
        return ClassroomGuidanceProvider(config, body_profile=body)

    def sample(self, provider, seq, z, t_s, *, turn_deg=0):
        transform = np.eye(4)
        angle = np.radians(turn_deg)
        transform[:3, :3] = [[np.cos(angle), 0, np.sin(angle)],
                              [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
        transform[2, 3] = z
        frame = SimpleNamespace(session_id='s', frame_id=f'f{seq}')
        spec = {'source_epoch': 1}
        pose = {'tracking': 'tracking', 'reference_epoch': 1,
                'T_anchor_camera': transform.tolist()}
        task = {'task_id': 'task', 'task_forward_anchor': [0, 0, 1],
                'ground_up_anchor': [0, 1, 0],
                'map_scope': {'x_min_m': -2., 'x_max_m': 2.,
                              'z_min_m': -2., 'z_max_m': 4., 'cell_m': .125,
                              'source': '显式合成有界图',
                              'cell_source': '显式合成格长'}}
        bypass = {'left': {'missing': [{'reason': 'unobserved_cells',
                   'segment': 'approach', 'xz_range_m': [-.5, .5, z+.6, z+.8]}]},
            'right': {'missing': []},
            'start_circle': {'status': '已观测',
                'earliest_expiry_s': t_s + .4, 'source_frame_ids': [f'f{seq}']}}
        return provider._motion_and_look(frame, spec, pose, task, (0, z), .4,
            bypass, {'id': 'chair'}, {'id': 'scene'},
            observed_ns=round(t_s*1e9), now_ns=round(t_s*1e9)+5_000_000)

    def test_forward_motion_exceeds_two_ends_of_body_uncertainty(self):
        provider = self.make_provider()
        states = [self.sample(provider, i, z, 1+.2*i)[0] for i, z in
                  enumerate((0, .2, .4, .6), 1)]
        self.assertEqual(states[-1]['state'], 'moving')
        self.assertTrue(states[-1]['approaching_unknown'])
        self.assertLessEqual(states[-1]['distance_to_unknown_m'], .5)

    def test_head_turn_only_is_not_forward_motion(self):
        provider = self.make_provider()
        values = [self.sample(provider, i, 0., 1+.2*i, turn_deg=turn)[0]
                  for i, turn in enumerate((0, 5, 12), 1)]
        self.assertNotEqual(values[-1]['state'], 'moving')
        self.assertTrue(values[-1]['head_turn_only'])

    def test_unknown_box_around_current_body_is_not_future_approach(self):
        provider = self.make_provider()
        for i, z in enumerate((0, .2, .4), 1):
            result, _ = provider._motion_and_look(SimpleNamespace(session_id='s',
                frame_id=f'f{i}'), {'source_epoch': 1},
                {'tracking': 'tracking', 'reference_epoch': 1,
                 'T_anchor_camera': np.eye(4).tolist()},
                {'task_id': 'task', 'task_forward_anchor': [0, 0, 1],
                 'ground_up_anchor': [0, 1, 0],
                 'map_scope': {'cell_m': .125}}, (0, z), .4,
                {'left': {'missing': [{'reason': 'unobserved_cells',
                   'segment': 'approach', 'xz_range_m': [-.5, .5, z-.5, z+.5]}]},
                 'right': {'missing': []}}, {'id': 'chair'}, {'id': 'scene'},
                observed_ns=1_000_000_000+i*200_000_000,
                now_ns=1_005_000_000+i*200_000_000)
        self.assertEqual(result['state'], 'moving')
        self.assertFalse(result.get('approaching_unknown', False))

    def test_stable_pose_only_requests_look_from_checked_start_circle(self):
        provider = self.make_provider()
        provider._initial_circle_covered = lambda *args, **kwargs: True
        provider._floor_gap_in_region = lambda *args, **kwargs: True
        outputs = [self.sample(provider, i, 0., 1+.2*i)
                   for i in range(1, 7)]
        self.assertEqual(outputs[-1][0]['state'], 'standing')
        self.assertEqual(outputs[-1][1]['action'], 'look_down')
        self.assertTrue(outputs[-1][1]['safe_from_here'])
        provider = self.make_provider()
        provider._initial_circle_covered = lambda *args, **kwargs: False
        outputs = [self.sample(provider, i, 0., 1+.2*i)
                   for i in range(1, 7)]
        self.assertIsNone(outputs[-1][1])

    def test_upper_only_unknown_does_not_become_look_down(self):
        provider = self.make_provider()
        task = {'map_scope': {'x_min_m': -1., 'x_max_m': 1.,
                              'z_min_m': 0., 'z_max_m': 2., 'cell_m': .125}}
        region = [-.25, .25, .5, 1.]
        self.assertTrue(provider._floor_gap_in_region(task, region, 2.))
        for row in range(4, 8):
            for col in range(6, 10):
                provider.bypass.cells[row, col] = {
                    'state': '未知', 'floor_source_frame_id': 'f1',
                    'floor_expires_at_s': 12.}
        self.assertFalse(provider._floor_gap_in_region(task, region, 2.))


if __name__ == '__main__':
    unittest.main()

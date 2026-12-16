"""冻结首交 Z16 经连续引擎的正常、撤销与恢复回归。"""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from engine import SpatialEngine


ROOT = Path(__file__).parent / 'results/resume-20261110'


def events():
    return [json.loads(line) for line in (ROOT / 'frozen_events.jsonl').read_text(encoding='utf-8').splitlines()]


def collision(path, boxes, config):
    """独立解析矩形膨胀后的各段碰撞，未使用引擎格网。"""
    body = config['body']
    hx = body['width_m'] / 2 + body['clearance_m']
    hz = body['depth_m'] / 2 + body['clearance_m']
    for a, b in zip(path, path[1:]):
        for name in boxes:
            box = config[name]
            for i in range(1001):
                t = i / 1000
                x = a[0] + (b[0]-a[0]) * t
                z = a[1] + (b[1]-a[1]) * t
                if (box['x_min_m']-hx <= x <= box['x_max_m']+hx
                        and box['z_min_m']-hz <= z <= box['z_max_m']+hz):
                    return True
    return False


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.sequence = events()
        self.config = json.loads((ROOT / 'frozen_scene.json').read_text(encoding='utf-8'))

    def run_event(self, engine, index, modify=None, person=None):
        event = copy.deepcopy(self.sequence[index])
        if modify:
            modify(event)
        return engine.update(event['spatial_input'], ROOT, event['pose'], event['task'], person)

    def test_frozen_physical_sequence(self):
        engine = SpatialEngine()
        expected = ['STRAIGHT', 'OBSERVE', 'DETOUR_LEFT', 'OBSERVE',
                    'OBSERVE', 'DETOUR_LEFT', 'DETOUR_LEFT']
        for index, action in enumerate(expected):
            result = self.run_event(engine, index)
            self.assertEqual(result['action_candidate'], action, f'f{index+1}: {result["reason"]}')
            self.assertFalse(result['movement_permission'])
            if result['candidate_path_xz_m']:
                self.assertFalse(collision(result['candidate_path_xz_m'],
                                           self.sequence[index]['true_boxes'], self.config))
                cells = result['path_evidence_cells']
                self.assertTrue(cells)
                self.assertTrue(all(item['expires_at_s'] > result['evaluation_monotonic_s'] for item in cells))
                self.assertAlmostEqual(result['path_evidence_valid_until_monotonic_s'],
                                       min(item['expires_at_s'] for item in cells))
                self.assertTrue(result['development_decision']['actionable_in_replay'])
            else:
                self.assertFalse(result['development_decision']['actionable_in_replay'])

    def test_replay_duplicate_future_loss_epoch_and_new_session(self):
        engine = SpatialEngine()
        first = self.run_event(engine, 0)
        duplicate = self.run_event(engine, 0)
        self.assertEqual(duplicate['action_candidate'], 'OBSERVE')
        self.assertEqual(engine.cells[(5, 17)]['frame_id'], 'f1')
        def future(event):
            event['spatial_input']['evaluation_monotonic_s'] = event['spatial_input']['frame_monotonic_s'] - .01
        self.assertEqual(self.run_event(engine, 1, future)['action_candidate'], 'OBSERVE')
        def lost(event):
            event['pose']['tracking'] = 'lost'
        self.assertEqual(self.run_event(engine, 1, lost)['map_status'], 'invalidated')
        self.assertFalse(engine.cells)
        restored = self.run_event(engine, 0, lambda e: (
            e['spatial_input'].update(session_id='new-session', frame_number=2, source_frame_id='new-f2'),
            e['pose'].update(session_id='new-session', frame_id='new-f2', reference_epoch=2)))
        self.assertEqual(restored['action_candidate'], 'STRAIGHT')
        changed = self.run_event(engine, 1, lambda e: (
            e['spatial_input'].update(session_id='new-session', body_profile_version='other-v2'),
            e['pose'].update(session_id='new-session', reference_epoch=2)))
        self.assertEqual(changed['map_status'], 'invalidated')

    def test_no_depth_nan_and_spoofed_synthetic(self):
        with tempfile.TemporaryDirectory() as folder:
            blank = Path(folder) / 'blank.png'
            Image.fromarray(np.zeros((480, 640), dtype=np.uint16)).save(blank)
            engine = SpatialEngine()
            self.run_event(engine, 0)
            no_depth = self.run_event(engine, 1, lambda e: e['spatial_input']['depth'].update(png=str(blank)))
            self.assertEqual(no_depth['action_candidate'], 'OBSERVE')
            self.assertFalse(engine.cells)
        self.assertEqual(self.run_event(SpatialEngine(), 0,
                                      lambda e: e['spatial_input']['scope'].update(left_m=float('nan')))['action_candidate'], 'OBSERVE')
        spoof = self.run_event(SpatialEngine(), 0, lambda e: e['spatial_input'].update(evidence_type='real_recorded_z16'))
        self.assertEqual(spoof['action_candidate'], 'STRAIGHT')
        self.assertFalse(spoof['development_decision']['actionable_in_replay'])

    def test_person_wait_needs_new_clearance(self):
        engine = SpatialEngine()
        first = self.sequence[0]
        def new_empty(index):
            event = copy.deepcopy(first)
            event['spatial_input'].update(source_frame_id=f'person-{index}', frame_number=index,
                                          frame_monotonic_s=10 + index*.03,
                                          evaluation_monotonic_s=10 + index*.03 + .01,
                                          sdk_timestamp_ms=1000 + index*30)
            event['pose'].update(frame_id=f'person-{index}',
                                 rgb_timestamp_ms=1000 + index*30,
                                 valid_until_ms=1500 + index*30)
            return event
        for index, conflict, wanted in ((1, True, 'WAIT'), (2, None, 'OBSERVE'),
                                        (3, False, 'STRAIGHT')):
            event = new_empty(index)
            evidence = None if conflict is None else {
                'source_frame_id': f'person-{index}', 'reference_epoch': 1,
                'coordinate_frame': 'anchor', 'session_id': 'synthetic-session',
                'evidence_type': 'observed_person_motion',
                'valid_until_monotonic_s': 11, 'conflict': conflict}
            result = engine.update(event['spatial_input'], ROOT, event['pose'], event['task'], evidence)
            self.assertEqual(result['action_candidate'], wanted)

    def test_expired_history_and_pose_or_body_change(self):
        engine = SpatialEngine()
        for index in range(3):
            self.run_event(engine, index)
        def late(event):
            event['spatial_input'].update(frame_monotonic_s=10.8, evaluation_monotonic_s=10.81,
                                          source_frame_id='late-f7', frame_number=9)
            event['pose']['frame_id'] = 'late-f7'
        self.assertEqual(self.run_event(engine, 6, late)['action_candidate'], 'OBSERVE')
        engine = SpatialEngine()
        self.run_event(engine, 0)
        changed_scope = self.run_event(engine, 1, lambda e: e['task']['map_scope'].update(source='other scope version'))
        self.assertEqual(changed_scope['map_status'], 'invalidated')
        engine = SpatialEngine()
        self.run_event(engine, 0)
        changed_ground = self.run_event(engine, 1, lambda e: e['spatial_input'].update(calibration_version='new-calibration'))
        self.assertEqual(changed_ground['map_status'], 'invalidated')
        engine = SpatialEngine()
        self.run_event(engine, 0)
        turned = self.run_event(engine, 1, lambda e: e['task'].update(body_forward_anchor=[.035, 0, .999]))
        self.assertEqual(turned['action_candidate'], 'OBSERVE')
        engine = SpatialEngine()
        self.run_event(engine, 0)
        def yaw_jump(event):
            angle = math.radians(25)
            matrix = event['pose']['T_anchor_camera']
            matrix[0][:3] = [-math.cos(angle), 0, math.sin(angle)]
            matrix[2][:3] = [math.sin(angle), 0, math.cos(angle)]
        self.assertEqual(self.run_event(engine, 1, yaw_jump)['map_status'], 'invalidated')

    def test_live_or_unmarked_fixture_is_not_actionable(self):
        def live(event):
            spec = event['spatial_input']
            spec.update(evaluation_mode='live', age_origin='host_monotonic',
                        evaluation_boot_id=spec['boot_id'],
                        evaluation_session_id=spec['session_id'])
        result = self.run_event(SpatialEngine(), 0, live)
        self.assertEqual(result['action_candidate'], 'STRAIGHT')
        self.assertFalse(result['development_decision']['actionable_in_replay'])
        unmarked = self.run_event(SpatialEngine(), 0,
                                  lambda e: e['spatial_input'].update(development_fixture=False))
        self.assertFalse(unmarked['development_decision']['actionable_in_replay'])


if __name__ == '__main__':
    unittest.main()

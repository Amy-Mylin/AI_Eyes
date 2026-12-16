"""独立合成几何真值与拒绝路径；可输出误差轨迹CSV/JSON。"""

import argparse
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from memory import ObstacleMemory


def pose(x=0., yaw_deg=0.):
    angle = np.deg2rad(yaw_deg)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.eye(4)
    matrix[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    matrix[0, 3] = x
    return matrix


def input_frame(sequence, timestamp, *, transform=None, point=None, **change):
    values = {'session_id': 'trial', 'source_epoch': 1,
        'reference_epoch': 1, 'clock_id': 'recorded-sdk-global-seconds',
        'calibration_id': 'd435i-profile-sha', 'frame_id': f'f{sequence}',
        'sequence': sequence, 'observed_s': timestamp,
        'pose_observed_s': timestamp, 'pose_valid_until_s': timestamp+.30,
        'now_s': timestamp+.01, 'T_anchor_camera': pose() if transform is None else transform,
        'point_in_camera_m': point, 'tracking': True,
        'obstacle_motion': 'unknown', 'object_id': 'chair-target',
        'point_uncertainty_m': .05, 'pose_uncertainty_m': .05}
    values.update(change)
    return values


class ObstacleMemoryTest(unittest.TestCase):
    def test_loss_watermark_and_identity_change_need_fresh_observation(self):
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 1., point=[0., 0., 2.]))
        lost = memory.update(**input_frame(2, 1.1, tracking=False))
        self.assertTrue(lost['stop_suggested'])
        self.assertEqual(memory.update(**input_frame(1, 1.15))['reason'], 'out_of_order')
        self.assertEqual(memory.update(**input_frame(3, 1.2))['state'], 'unknown')
        changed = memory.update(**input_frame(1, 1.3, reference_epoch=2))
        self.assertEqual(changed['reason'],
                         'reference_epoch_changed_requires_new_observation')
        self.assertEqual(memory.update(**input_frame(4, 1.4,
                                  point=[0., 0., 2.]))['reason'],
                         'retired_identity_requires_new_epoch')
        fresh = memory.update(**input_frame(2, 1.5, reference_epoch=2,
                                           point=[0., 0., 2.]))
        self.assertEqual(fresh['state'], 'observed')

    def test_contradiction_and_uncertain_observation_do_not_retain_old_source(self):
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        conflict = memory.update(**input_frame(2, .1, point=[.8, 0., 2.],
                                               obstacle_motion='stationary'))
        self.assertEqual(conflict['reason'], 'current_point_movement_invalidated_memory')
        self.assertIsNone(conflict['memory_source_frame_id'])
        self.assertEqual(memory.update(**input_frame(3, .2))['state'], 'unknown')
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        uncertain = memory.update(**input_frame(2, .1, point=[.16, 0., 2.],
                                                point_uncertainty_m=.26))
        self.assertEqual((uncertain['state'], uncertain['reason']),
                         ('unknown', 'current_observation_uncertainty_exceeded'))
        self.assertTrue(uncertain['stop_suggested'])
        self.assertIsNone(uncertain['camera_relative_m'])
        self.assertIsNone(uncertain['anchor_point_m'])
        self.assertIsNone(uncertain['memory_source_frame_id'])
        self.assertEqual(memory.update(**input_frame(3, .2))['state'], 'unknown')
        fresh = memory.update(**input_frame(4, .3, point=[.16, 0., 2.]))
        self.assertEqual(fresh['state'], 'observed')
        self.assertEqual(memory.update(**input_frame(5, .4))['state'], 'estimated')

    def test_nonpositive_observation_is_rejected_but_estimate_can_be_behind(self):
        memory = ObstacleMemory()
        invalid = memory.update(**input_frame(1, 0., point=[0., 0., 0.]))
        self.assertEqual((invalid['state'], invalid['reason']),
                         ('unknown', 'nonpositive_observed_depth'))
        self.assertTrue(invalid['stop_suggested'])
        memory.update(**input_frame(2, .1, point=[0., 0., 1.]))
        behind = memory.update(**input_frame(3, .2, transform=pose(0., 180.)))
        self.assertEqual(behind['reason'], 'pose_jump')
        memory = ObstacleMemory(max_pose_turn_deg=180.)
        memory.update(**input_frame(1, 0., point=[0., 0., 1.]))
        behind = memory.update(**input_frame(2, .1, transform=pose(0., 180.)))
        self.assertEqual(behind['state'], 'estimated')
        self.assertLess(behind['camera_relative_m'][2], 0)

    def test_translation_is_reprojected_with_inverse_current_pose(self):
        memory = ObstacleMemory()
        seen = memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        estimated = memory.update(**input_frame(2, .1, transform=pose(.5)))
        self.assertEqual(seen['state'], 'observed')
        self.assertEqual(estimated['state'], 'estimated')
        np.testing.assert_allclose(estimated['camera_relative_m'], [-.5, 0, 2], atol=1e-9)
        self.assertIsNone(estimated['body_relative_m'])
        self.assertIsNone(estimated['body_relative'])
        self.assertFalse(estimated['movement_permission'])

    def test_head_turn_does_not_become_body_rotation(self):
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        result = memory.update(**input_frame(2, .1, transform=pose(0., 90.)))
        np.testing.assert_allclose(result['camera_relative_m'], [-2, 0, 0], atol=1e-9)
        self.assertEqual(result['state'], 'estimated')
        self.assertIsNone(result['body_relative_m'])

    def test_tracking_loss_and_epoch_reset_do_not_revive_old_point(self):
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        lost = memory.update(**input_frame(2, .1, tracking=False))
        self.assertEqual((lost['state'], lost['reason']), ('unknown', 'tracking_lost'))
        self.assertEqual(memory.update(**input_frame(3, .2))['state'], 'unknown')
        memory.update(**input_frame(4, .3, point=[0., 0., 2.]))
        new_epoch = memory.update(**input_frame(1, .4, reference_epoch=2))
        self.assertEqual(new_epoch['state'], 'unknown')
        self.assertIsNone(new_epoch['camera_relative_m'])

    def test_expiry_gap_order_and_source_identity(self):
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        self.assertEqual(memory.update(**input_frame(1, .1))['reason'], 'out_of_order')
        self.assertEqual(memory.update(**input_frame(2, .2))['state'], 'estimated')
        self.assertEqual(memory.update(**input_frame(6, .3))['reason'], 'frame_gap')
        self.assertEqual(memory.update(**input_frame(7, .4))['state'], 'unknown')
        memory.update(**input_frame(8, .5, point=[0., 0., 2.]))
        self.assertEqual(memory.update(**input_frame(1, .6, clock_id='other-sdk'))['state'],
                         'unknown')
        memory.update(**input_frame(2, .7, clock_id='other-sdk', point=[0., 0., 2.]))
        self.assertEqual(memory.update(**input_frame(3, .8, clock_id='other-sdk',
                                                    calibration_id='changed'))['state'], 'unknown')
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        for sequence in range(2, 16):
            memory.update(**input_frame(sequence, (sequence-1)*.1))
        expired = memory.update(**input_frame(16, 1.5))
        self.assertEqual((expired['state'], expired['reason']), ('unknown', 'memory_expired'))

    def test_known_movement_and_geometric_contradiction_invalidate_memory(self):
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        moving = memory.update(**input_frame(2, .1, obstacle_motion='moving'))
        self.assertEqual(moving['reason'], 'known_or_contradicted_motion')
        self.assertEqual(memory.update(**input_frame(3, .2))['state'], 'unknown')
        current = memory.update(**input_frame(4, .3, point=[0., 0., 1.]))
        self.assertEqual(current['state'], 'observed')
        self.assertEqual(current['reason'], 'current_point_movement_invalidated_memory')
        self.assertEqual(memory.update(**input_frame(5, .4))['state'], 'unknown')
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        contradiction = memory.update(**input_frame(2, .1, point=[1., 0., 2.]))
        self.assertEqual(contradiction['reason'],
                         'current_point_movement_invalidated_memory')
        self.assertEqual(memory.update(**input_frame(3, .2))['state'], 'unknown')

    def test_uncertainty_pose_age_pairing_and_jump_gates(self):
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        uncertain = memory.update(**input_frame(2, .1, pose_uncertainty_m=.28))
        self.assertEqual(uncertain['reason'], 'uncertainty_exceeded')
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        stale = memory.update(**input_frame(2, .1, now_s=.4))
        self.assertEqual(stale['reason'], 'source_or_pose_expired_or_unpaired')
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        skew = memory.update(**input_frame(2, .1, pose_observed_s=.2))
        self.assertEqual(skew['reason'], 'source_or_pose_expired_or_unpaired')
        memory = ObstacleMemory()
        memory.update(**input_frame(1, 0., point=[0., 0., 2.]))
        jumped = memory.update(**input_frame(2, .1, transform=pose(2.)))
        self.assertEqual(jumped['reason'], 'pose_jump')


def simulation_rows():
    memory = ObstacleMemory()
    anchor = np.array([.3, 0., 2.])
    rows = []
    for sequence in range(1, 24):
        t = (sequence-1)*.1
        transform = pose(x=min(.6, t*.4), yaw_deg=0. if sequence < 8 else 75.)
        true_camera = transform[:3, :3].T @ (anchor-transform[:3, 3])
        visible = sequence in (1, 2, 3, 22, 23)
        result = memory.update(**input_frame(sequence, t, transform=transform,
            point=true_camera if visible else None))
        predicted = result['camera_relative_m']
        error = (float(np.linalg.norm(np.asarray(predicted)-true_camera))
                 if predicted is not None else None)
        rows.append({'sequence': sequence, 'sdk_time_s': round(t, 3),
            'target_visible': visible, 'camera_x_m': round(transform[0, 3], 4),
            'camera_yaw_deg': 0. if sequence < 8 else 75.,
            'state': result['state'], 'reason': result['reason'],
            'truth_camera_x_m': float(true_camera[0]),
            'truth_camera_y_m': float(true_camera[1]),
            'truth_camera_z_m': float(true_camera[2]),
            'estimated_camera_x_m': predicted[0] if predicted else None,
            'estimated_camera_y_m': predicted[1] if predicted else None,
            'estimated_camera_z_m': predicted[2] if predicted else None,
            'position_error_m': error,
            'estimated_uncertainty_m': result['estimated_uncertainty_m'],
            'stop_suggested': result['stop_suggested'],
            'body_relative_is_null': result['body_relative_m'] is None})
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error('输出目录已存在，请指定新目录，保留已有结果')
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ObstacleMemoryTest)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows = simulation_rows()
    with (args.out_dir / 'trajectory.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    errors = [row['position_error_m'] for row in rows
              if row['position_error_m'] is not None]
    summary = {'schema': 'obstacle-memory-simulation.v1',
        'tests_run': outcome.testsRun, 'simulation_rows': len(rows),
        'max_position_error_m': max(errors),
        'states': {state: sum(row['state'] == state for row in rows)
                   for state in ('observed', 'estimated', 'unknown')},
        'limit': '显式合成静止点和真位姿；误差为数学自洽检查，非真实跟踪/深度精度',
        'threshold_basis': 'development_choice_unverified'}
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False,
        indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))

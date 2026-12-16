"""快未知前缘只给停步证，守同源原期限与同风险身份。"""
import itertools
from types import SimpleNamespace
import unittest

import numpy as np

from fast_unknown_frontier import check
from producer import ObstacleContractPlayer


def snapshot(*, clear=False):
    grid = {'x_min_m': -2., 'x_max_m': 2., 'z_min_m': -1.,
            'z_max_m': 4., 'cell_m': .125,
            'source': '显式合成有限图', 'cell_source': '显式合成格长'}
    cells = ([[row, col, '已观测', 10., 'old-f1']
              for row, col in itertools.product(range(40), range(32))]
             if clear else [])
    return {'session_id': 's', 'source_epoch': 1, 'reference_epoch': 1,
        'boot_id': 'boot', 'device_serial': 'device',
        'depth_intrinsics_sha256': 'depth', 'color_intrinsics_sha256': 'color',
        'source_frame_id': 'old-f1', 'observed_ns': 1_000_000_000,
        'scene_id': 'scene', 'scene_valid_until_s': 10.,
        'map_scope': grid, 'origin_anchor_m': [0, 0, 0],
        'task_forward_anchor': [0, 0, 1], 'ground_up_anchor': [0, 1, 0],
        'body_radius_m': .4, 'body_center_uncertainty_m': .07,
        'ground_contradiction_bound_m': .08,
        'depth_scale_m': .001,
        'depth_to_color_matrix': np.eye(4).tolist(), 'cells': cells}


def frame(seq, z):
    transform = np.eye(4)
    transform[2, 3] = z
    value = SimpleNamespace(session_id='s', stream_id='rgbd',
        depth_frame_id=300+seq, rgb_frame_id=302+seq,
        clock='timestamp_domain.global_time',
        frame_id=f's:epoch1:{seq}', depth=np.full((80, 80), 500, np.uint16),
        calibration={'depth_to_color_matrix': np.eye(4).tolist(),
            'device_serial': 'device', 'depth_intrinsics_sha256': 'depth',
            'color_intrinsics_sha256': 'color', 'depth_scale_m': .001,
            'depth': {'cx': 40., 'cy': 40., 'fx': 100., 'fy': 1_000_000.}})
    pose = {'tracking': 'tracking', 'reference_epoch': 1,
            'frame_id': value.frame_id, 'session_id': value.session_id,
            'stream_id': value.stream_id, 'source_epoch': 1,
            'depth_frame_id': value.depth_frame_id,
            'rgb_frame_id': value.rgb_frame_id, 'clock': value.clock,
            'T_anchor_camera': transform.tolist()}
    return value, pose


class FastUnknownFrontierTest(unittest.TestCase):
    def test_new_unknown_from_current_pose_and_old_map(self):
        current, pose = frame(3, .4)
        history = [(1_000_000_000, np.array([0., 0., 0.])),
                   (1_200_000_000, np.array([0., 0., .2])),
                   (1_400_000_000, np.array([0., 0., .4]))]
        fact = check(snapshot(), current, pose, epoch=1, boot_id='boot', capture_seq=3,
            observed_ns=1_400_000_000, now_ns=1_405_000_000,
            pose_valid_until_ns=1_850_000_000, history=history)
        self.assertEqual(fact['status'], 'approaching_unknown')
        self.assertEqual(fact['risk_kind'], 'unknown_frontier')
        self.assertEqual((fact['seq'], fact['sdkDepthFrameNumber']), (3, 303))
        self.assertLessEqual(fact['deadlineNs'], 1_850_000_000)
        self.assertFalse(fact['movementPermission'])
        clear = check(snapshot(clear=True), current, pose, epoch=1, capture_seq=3,
            boot_id='boot', observed_ns=1_400_000_000,
            now_ns=1_405_000_000, pose_valid_until_ns=1_850_000_000,
            history=history)
        self.assertEqual(clear['status'], 'frontier_clear')
        self.assertEqual(clear['clear_basis'], 'retained_map_and_current_pose')
        bounded = snapshot(clear=True)
        bounded['map_scope'] = {**bounded['map_scope'], 'z_max_m': 1.0}
        outside = check(bounded, current, pose, epoch=1, capture_seq=3,
            boot_id='boot', observed_ns=1_400_000_000,
            now_ns=1_405_000_000, pose_valid_until_ns=1_850_000_000,
            history=history)
        self.assertEqual(outside['status'], 'approaching_unknown')
        self.assertIsNone(check(snapshot(), current, pose, epoch=1, capture_seq=3,
            boot_id='wrong', observed_ns=1_400_000_000,
            now_ns=1_405_000_000, pose_valid_until_ns=1_850_000_000,
            history=history))
        self.assertIsNone(check(snapshot(), current,
            {**pose, 'depth_frame_id': 3}, epoch=1, boot_id='boot',
            capture_seq=3, observed_ns=1_400_000_000,
            now_ns=1_405_000_000, pose_valid_until_ns=1_850_000_000,
            history=history))
        current.depth[:] = 0
        self.assertIsNone(check(snapshot(), current, pose, epoch=1,
            boot_id='boot', capture_seq=3, observed_ns=1_400_000_000,
            now_ns=1_405_000_000, pose_valid_until_ns=1_850_000_000,
            history=history))
        self.assertIsNone(check(snapshot(clear=True), current, pose, epoch=1,
            boot_id='boot', capture_seq=3, observed_ns=1_400_000_000,
            now_ns=1_405_000_000, pose_valid_until_ns=1_850_000_000,
            history=history))

    def test_same_risk_uses_same_independent_event_until_clear(self):
        stamp = [1_405_000_000]
        source = ObstacleContractPlayer(session='s', producer_id='test',
            clock_id='clock', evidence_mode='synthetic', clock=lambda: stamp[0])
        fact = {'schema': 'unknown-frontier-fast.v1',
            'status': 'approaching_unknown', 'risk_kind': 'unknown_frontier',
            'session': 's', 'sourceEpoch': 1, 'sourceRef': 's:epoch1:3',
            'sourceFrameId': 's:epoch1:3', 'seq': 3,
            'observedNs': 1_400_000_000, 'deadlineNs': 1_850_000_000,
            'movementPermission': False}
        source.bind_frame({'unknown_frontier': fact}, 1, 3, fact['observedNs'])
        self.assertTrue(source.request('unknown_frontier', 1, 3,
            fact['deadlineNs'], observed_ns=fact['observedNs']))
        first = source.queue.get_nowait()['data']['risk_segment_id']
        source.clear_frame()
        stamp[0] = 1_605_000_000
        next_fact = {**fact, 'sourceRef': 's:epoch1:4',
            'sourceFrameId': 's:epoch1:4', 'seq': 4,
            'observedNs': 1_600_000_000, 'deadlineNs': 2_050_000_000}
        source.bind_frame({'unknown_frontier': next_fact}, 1, 4,
                          next_fact['observedNs'])
        self.assertTrue(source.request('unknown_frontier', 1, 4,
            next_fact['deadlineNs'], observed_ns=next_fact['observedNs']))
        self.assertEqual(source.queue.get_nowait()['data']['risk_segment_id'], first)
        source.completed_independent['unknown_frontier'] = first
        source.cancel('当前前缘清楚')
        stamp[0] = 2_205_000_000
        third = {**next_fact, 'sourceRef': 's:epoch1:5',
            'sourceFrameId': 's:epoch1:5', 'seq': 5,
            'observedNs': 2_200_000_000, 'deadlineNs': 2_650_000_000}
        source.bind_frame({'unknown_frontier': third}, 1, 5, third['observedNs'])
        self.assertFalse(source.request('unknown_frontier', 1, 5,
            third['deadlineNs'], observed_ns=third['observedNs']))
        source.completed_independent.pop('unknown_frontier', None)
        self.assertTrue(source.request('unknown_frontier', 1, 5,
            third['deadlineNs'], observed_ns=third['observedNs']))
        self.assertNotEqual(source.queue.get_nowait()['data']['risk_segment_id'], first)
        source.close()
        self.assertFalse(source.request('unknown_frontier', 1, 5,
            2_500_000_000, observed_ns=2_000_000_000))


if __name__ == '__main__':
    unittest.main()

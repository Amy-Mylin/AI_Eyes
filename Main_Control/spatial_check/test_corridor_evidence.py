"""候选空间摘要的来源、缺口和失效边界。"""

import copy
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import corridor_evidence
from corridor_evidence import observe_corridor


HERE = Path(__file__).resolve().parent
CAPTURE = HERE / 'results' / 'depth_quality_20261113T040510256095Z'


def fixture():
    capture = json.loads((CAPTURE / 'result.json').read_text('utf8'))
    checks = json.loads((CAPTURE / 'review' / 'corridor_checks.json').read_text('utf8'))
    profile = {
        'id': 'painted_wall_0835_offline_candidate',
        'camera_to_world': checks['pose'], 'scope': checks['scope'],
    }
    frame = capture['phases'][0]['frames'][0]
    context = {
        'evaluation_mode': 'offline_replay',
        'observed_ns': frame['observedNs'],
        'evaluation_ns': frame['observedNs'],
        'boot_id': 'unrecorded_offline_capture',
        'session_id': CAPTURE.name,
    }
    return capture, checks, profile, frame, context


class CorridorEvidenceTests(unittest.TestCase):
    def test_no_profile(self):
        self.assertIsNone(observe_corridor(None, None, None, 'frame:0'))

    def test_real_depth_frame_keeps_all_gaps_and_obstacles(self):
        capture, checks, profile, frame, context = fixture()
        result = observe_corridor(
            None, capture['scale_m'], capture['intrinsics'],
            f"{CAPTURE.name}:{frame['sdkFrame']}", profile,
            frame_context=context, depth_path=CAPTURE / frame['file'])
        expected = checks['frames'][0]
        self.assertEqual(result['sourceRef'], f"{CAPTURE.name}:{frame['sdkFrame']}")
        self.assertEqual(result['scope'], [-0.9, 0.9, 1.5, 2.5])
        self.assertEqual(result['totalCells'], expected['gridTotal'])
        self.assertEqual(result['observedCells'], expected['observedCells'])
        self.assertEqual(result['floorCells'], expected['floorCells'])
        self.assertEqual(result['completeHeightCells'], expected['completeHeightCells'])
        self.assertEqual(result['missingFloorCells'], result['totalCells'] - result['floorCells'])
        self.assertEqual(result['missingHeightCells'], result['totalCells'] - result['completeHeightCells'])
        self.assertEqual(result['measuredEdgeSeparationM'], expected['edgeClearanceM'])
        self.assertEqual(len(result['grid']), 10)
        self.assertEqual(len(result['grid'][0]), 18)
        center = result['centerLine']
        self.assertEqual(center['totalSegments'], len(expected['segments']))
        self.assertEqual(center['observedSegments'], sum(
            row['body_corridor'] == '已观测' for row in expected['segments']))
        self.assertEqual(center['blockedSegments'], sum(
            row['body_corridor'] == '受阻' for row in expected['segments']))
        self.assertEqual(center['unknownSegments'], sum(
            row['body_corridor'] == '未知' for row in expected['segments']))
        self.assertEqual(len(center['issues']), center['blockedSegments'] + center['unknownSegments'])
        self.assertEqual(result['status'], 'unknown')
        self.assertIs(result['movementPermission'], False)

    def test_all_15_captured_frames_match_existing_review(self):
        capture, checks, profile, _, context = fixture()
        for frame, expected in zip(capture['phases'][0]['frames'], checks['frames'], strict=True):
            with self.subTest(frame=frame['sdkFrame']):
                context['observed_ns'] = frame['observedNs']
                context['evaluation_ns'] = frame['observedNs']
                result = observe_corridor(
                    None, capture['scale_m'], capture['intrinsics'],
                    f"{CAPTURE.name}:{frame['sdkFrame']}", profile,
                    frame_context=context, depth_path=CAPTURE / frame['file'])
                self.assertEqual(result['observedCells'], expected['observedCells'])
                self.assertEqual(result['floorCells'], expected['floorCells'])
                self.assertEqual(result['completeHeightCells'], expected['completeHeightCells'])
                self.assertEqual(result['measuredEdgeSeparationM'], expected['edgeClearanceM'])
                self.assertEqual(result['status'], 'unknown')
                self.assertIs(result['movementPermission'], False)

    def test_invalid_profile_and_depth_fail_closed(self):
        capture, _, profile, frame, context = fixture()
        bad_profile = copy.deepcopy(profile)
        bad_profile['camera_to_world']['matrix'][0][0] = 3.0
        for bad, path in ((bad_profile, CAPTURE / frame['file']),
                          (profile, CAPTURE / 'missing.png')):
            result = observe_corridor(None, capture['scale_m'], capture['intrinsics'],
                                      'frame:bad', bad, frame_context=context, depth_path=path)
            self.assertEqual(result['status'], 'unknown')
            self.assertIs(result['movementPermission'], False)
            self.assertIsNone(result['measuredEdgeSeparationM'])
            self.assertIsNone(result['observedCells'])

    def test_expired_replay_does_not_reuse_observation(self):
        capture, _, profile, frame, context = fixture()
        context['evaluation_ns'] += 600_000_000
        result = observe_corridor(None, capture['scale_m'], capture['intrinsics'],
                                  'frame:old', profile, frame_context=context,
                                  depth_path=CAPTURE / frame['file'])
        self.assertEqual(result['status'], 'unknown')
        self.assertIsNone(result['observedCells'])
        self.assertIsNone(result['measuredEdgeSeparationM'])
        self.assertIsNone(result['grid'])

    def test_live_requires_current_host_clock(self):
        capture, _, profile, frame, context = fixture()
        context.update(evaluation_mode='live', observed_ns=time.monotonic_ns() - 600_000_000)
        context.pop('evaluation_ns')
        result = observe_corridor(None, capture['scale_m'], capture['intrinsics'],
                                  'frame:old-live', profile, frame_context=context,
                                  depth_path=CAPTURE / frame['file'])
        self.assertEqual(result['status'], 'unknown')
        self.assertIsNone(result['observedCells'])
        self.assertIs(result['movementPermission'], False)

    def test_live_result_expires_during_calculation(self):
        capture, _, profile, frame, context = fixture()
        context.update(evaluation_mode='live', observed_ns=time.monotonic_ns())
        context.pop('evaluation_ns')
        original_inspect = corridor_evidence.inspect

        def delayed_inspect(spec, base):
            result = original_inspect(spec, base)
            time.sleep(0.51)
            return result

        with patch.object(corridor_evidence, 'inspect', side_effect=delayed_inspect):
            result = observe_corridor(None, capture['scale_m'], capture['intrinsics'],
                                      'frame:expired-while-computing', profile,
                                      frame_context=context, depth_path=CAPTURE / frame['file'])
        self.assertEqual(result['status'], 'unknown')
        self.assertIsNone(result['centerLine'])
        self.assertIsNone(result['observedCells'])
        self.assertIsNone(result['measuredEdgeSeparationM'])


if __name__ == '__main__':
    unittest.main()

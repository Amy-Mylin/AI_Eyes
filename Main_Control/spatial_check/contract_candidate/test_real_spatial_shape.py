"""直接消费空间候选对象验证局部旁路合同状态，仍仅合成网格。"""

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / 'guidance_control'))
from connected_bypass_candidate import ConnectedBypassCandidate
from test_connected_bypass_candidate import (candidate_inputs,
    synthetic_grid, mocked_frames, make_second_frame)
from policy import GuidancePolicy
from test_policy import fact


class RealSpatialShapeTest(unittest.TestCase):
    def test_partial_observed_segment_is_advice_only_not_completion(self):
        spec, pose, task, obstacle, center = candidate_inputs()
        obstacle['source_kind'] = 'synthetic_fixture'
        obstacle['extent_complete'] = False
        task['forward_continuation_m'] = .2
        task['forward_continuation_source'] = '本测试出口后段'
        task['goal_center_xz_m'] = [0., 3.5]
        pose['T_anchor_camera'][2][3] = -.2
        candidate = ConnectedBypassCandidate()
        with mocked_frames([synthetic_grid(False), synthetic_grid()]):
            candidate.observe_frame(spec, '.', pose, task, center)
            spec, pose, obstacle = make_second_frame(spec, pose, obstacle)
            result = candidate.update(spec, '.', pose, task, obstacle, center)
        self.assertEqual(result['status'], 'advice_candidate',
            (result.get('reason'), result['left']['missing'][:3],
             result['right']['missing'][:3]))
        self.assertEqual(result['obstacle_support']['mode'],
                         'synthetic_partial_observed_segment')
        self.assertEqual(result['evidence_type'], 'synthetic_fixture')
        self.assertTrue(any(result[side]['status'] == 'certified_observed' for side in
                            ('left', 'right')))
        for side in ('left', 'right'):
            if result[side]['status'] == 'certified_observed':
                self.assertIs(result[side]['certificate']['advice_only'], True)
                self.assertIs(result[side]['certificate']['obstacle_rear_cleared_geom_only'], False)
        chosen = 'right' if result['right']['status'] == 'certified_observed' else 'left'
        observed_ms = round(result['observed_at_monotonic_s'] * 1000)
        deadline_ms = int(result['valid_until_monotonic_s'] * 1000)
        policy_input = fact(seq=result['sequence'], now=observed_ms)
        policy_input.update(session_id=result['session_id'],
            source_epoch=result['source_epoch'],
            pose_reference_epoch=result['reference_epoch'],
            source_frame_id=result['source_frame_id'],
            observed_mono_ms=observed_ms,
            valid_until_mono_ms=deadline_ms,
            boot_id=result['boot_id'],
            sdk_clock_domain=result['sdk_clock_domain'],
            deadline_clock_domain=result['deadline_clock_domain'],
            bypass=result, forward_blocked=True)
        policy_input['authorization'].update(approved=True,
            movement_permission=True, obstacle_id=result['obstacle_id'],
            source_frame_id=result['source_frame_id'], side=chosen,
            valid_until_mono_ms=deadline_ms)
        decision = GuidancePolicy().observe(policy_input, observed_ms + 1, fixture=True)
        self.assertEqual(decision['kind'], 'advice')
        self.assertIn('建议从', decision['text'])


if __name__ == '__main__':
    unittest.main()

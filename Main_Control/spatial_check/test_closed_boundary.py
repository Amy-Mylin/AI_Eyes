"""冻结Z16经真实update的闭边来源、撤销与数值扰动回归。"""

import copy
from fractions import Fraction
import json
from pathlib import Path
import unittest

from engine import SpatialEngine, segment_hits_rect


DATA = Path(__file__).parent / 'results/resume-20261110'
EVENTS = [json.loads(line) for line in (DATA / 'frozen_events.jsonl').read_text(encoding='utf-8').splitlines()]


def update(engine, event):
    return engine.update(event['spatial_input'], DATA, event['pose'], event['task'])


def exact_overlap(a, b, rect):
    """整数毫米+有理参数独立核闭矩形交，不调用引擎的浮点算法。"""
    lower, upper = Fraction(0), Fraction(1)
    for origin, end, minimum, maximum in ((a[0], b[0], rect[0], rect[1]),
                                           (a[1], b[1], rect[2], rect[3])):
        delta = end - origin
        if delta == 0:
            if not minimum <= origin <= maximum:
                return False
            continue
        first = Fraction(minimum - origin, delta)
        second = Fraction(maximum - origin, delta)
        lower = max(lower, min(first, second))
        upper = min(upper, max(first, second))
        if lower > upper:
            return False
    return True


def oracle_cells(path):
    segments = [[(round(x*1000), round(z*1000)) for x, z in path[i:i+2]]
                for i in range(len(path)-1)]
    result = set()
    for row in range(41):
        z0 = 1500 + row*50
        for col in range(34):
            x0 = -850 + col*50
            rect = (x0-150, x0+200, z0-150, z0+200)
            if any(exact_overlap(a, b, rect) for a, b in segments):
                result.add((row, col))
    return result


class ClosedBoundaryTests(unittest.TestCase):
    def test_real_update_path_cells_equal_exact_oracle(self):
        engine = SpatialEngine()
        expected = {0: 312, 2: 387, 5: 387, 6: 387}
        for index, event in enumerate(EVENTS):
            result = update(engine, event)
            if index not in expected:
                continue
            self.assertIsNotNone(result['candidate_path_xz_m'])
            from_engine = {(item['row'], item['col']) for item in result['path_evidence_cells']}
            independent = oracle_cells(result['candidate_path_xz_m'])
            self.assertEqual(len(independent), expected[index])
            self.assertEqual(from_engine, independent, f'f{index+1} 漏/多格')
            self.assertEqual(result['path_evidence_valid_until_monotonic_s'],
                             min(item['expires_at_s'] for item in result['path_evidence_cells']))
            self.assertFalse(result['movement_permission'])

    def test_each_missing_cell_rejects_expired_blocked_and_unknown_source(self):
        prepared = SpatialEngine()
        for event in EVENTS[:5]:
            update(prepared, event)
        normal = update(copy.deepcopy(prepared), EVENTS[5])
        self.assertEqual(normal['action_candidate'], 'DETOUR_LEFT')
        for col in range(13, 21):
            for state, expiry in (('已观测', 10.17), ('受阻', 10.65), ('未知', 10.65)):
                with self.subTest(col=col, state=state):
                    engine = copy.deepcopy(prepared)
                    engine.cells[(39, col)] = {'state': state, 'time_s': 10.05,
                                               'expires_at_s': expiry,
                                               'frame_id': f'injected-{state}-{col}'}
                    result = update(engine, EVENTS[5])
                    self.assertEqual(result['action_candidate'], 'OBSERVE', result['reason'])
                    self.assertIsNone(result['candidate_path_xz_m'])
                    self.assertFalse(result['development_decision']['actionable_in_replay'])
                    self.assertFalse(result['movement_permission'])
                    self.assertNotEqual(engine.cells[(39, col)]['state'], '已观测')
                    changed = {(row, column)
                               for row, (old_line, new_line) in enumerate(zip(normal['map_grid'], result['map_grid']))
                               for column, (old, new) in enumerate(zip(old_line, new_line)) if old != new}
                    self.assertEqual(changed, {(39, col)}, '故障注入只应改变目标格')

    def test_each_closed_edge_cell_keeps_valid_earlier_original_deadline(self):
        prepared = SpatialEngine()
        for event in EVENTS[:5]:
            update(prepared, event)
        for col in range(13, 21):
            with self.subTest(col=col):
                active = copy.deepcopy(prepared)
                active.cells[(39, col)] = {'state': '已观测', 'time_s': 10.05,
                                           'expires_at_s': 10.20,
                                           'frame_id': f'injected-early-{col}'}
                result = update(active, EVENTS[5])
                self.assertEqual(result['action_candidate'], 'DETOUR_LEFT', result['reason'])
                self.assertEqual(result['path_evidence_valid_until_monotonic_s'], 10.20)
                self.assertEqual(result['development_decision']['valid_until_monotonic_s'], 10.20)
                self.assertTrue(result['development_decision']['actionable_in_replay'])
                evidence = next(row for row in result['path_evidence_cells']
                                if row['row'] == 39 and row['col'] == col)
                self.assertEqual(evidence['source_frame_id'], f'injected-early-{col}')
                self.assertEqual(evidence['expires_at_s'], 10.20)
                self.assertEqual(active.cells[(39, col)]['frame_id'], f'injected-early-{col}')
                expired = copy.deepcopy(prepared)
                expired.cells[(39, col)] = {'state': '已观测', 'time_s': 10.05,
                                            'expires_at_s': 10.19,
                                            'frame_id': f'injected-at-boundary-{col}'}
                revoked = update(expired, EVENTS[5])
                self.assertEqual(revoked['action_candidate'], 'OBSERVE')
                self.assertFalse(revoked['development_decision']['actionable_in_replay'])

    def test_reverse_negative_and_small_rotation_through_update(self):
        for x in (-.25, .25):
            event = copy.deepcopy(EVENTS[0])
            event['task']['start_anchor_m'] = [x, 0, 1.75]
            event['task']['goal_anchor_m'] = [x, 0, 3.30]
            result = update(SpatialEngine(), event)
            self.assertEqual(result['action_candidate'], 'STRAIGHT')
            self.assertEqual({(i['row'], i['col']) for i in result['path_evidence_cells']},
                             oracle_cells(result['candidate_path_xz_m']))
        reverse = copy.deepcopy(EVENTS[0])
        reverse['task'].update(origin_anchor_m=[0, 0, 5.05],
                               task_forward_anchor=[0, 0, -1], body_forward_anchor=[0, 0, -1],
                               start_anchor_m=[0, 0, 3.30], goal_anchor_m=[0, 0, 1.75])
        back = update(SpatialEngine(), reverse)
        self.assertEqual(back['action_candidate'], 'STRAIGHT', back['reason'])
        rotated = copy.deepcopy(EVENTS[0])
        rotated['task'].update(task_forward_anchor=[.001, 0, 1],
                                body_forward_anchor=[.001, 0, 1])
        turned = update(SpatialEngine(), rotated)
        self.assertIn(turned['action_candidate'], ('STRAIGHT', 'OBSERVE'))
        if turned['candidate_path_xz_m']:
            self.assertTrue(turned['path_evidence_cells'])

    def test_closed_endpoint_tiny_inside_and_outside(self):
        # 这些数值运算独立于上面的实际update失效反例。
        a, b = (0.0, 3.0), (0.0, 3.3)
        near = 3.45 - .15
        self.assertTrue(segment_hits_rect(a, b, -.15, .15, near, 3.8))
        self.assertTrue(segment_hits_rect(b, a, -.15, .15, near, 3.8))
        self.assertTrue(segment_hits_rect(a, (0.0, 3.3 + 1e-12), -.15, .15, near, 3.8))
        self.assertFalse(segment_hits_rect(a, (0.0, 3.3 - 1e-10), -.15, .15, near, 3.8))
        # 有限很小的斜率在两个方向应得同一结论；明确间隙保持不相交。
        tiny = 1e-14
        self.assertTrue(segment_hits_rect((-.2, 3.3), (.2, 3.3 + tiny), -.15, .15, near, 3.8))
        self.assertTrue(segment_hits_rect((.2, 3.3 + tiny), (-.2, 3.3), -.15, .15, near, 3.8))
        self.assertFalse(segment_hits_rect((-.2, 3.3 - 1e-10), (.2, 3.3 - 1e-10 + tiny),
                                           -.15, .15, near, 3.8))
        self.assertFalse(segment_hits_rect((.2, 3.3 - 1e-10 + tiny), (-.2, 3.3 - 1e-10),
                                           -.15, .15, near, 3.8))


if __name__ == '__main__':
    unittest.main()

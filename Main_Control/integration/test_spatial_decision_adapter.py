"""只核已保存历史结果的合同篡改拒绝；不把旧绕行算新物理验收。"""

import copy
import json
from pathlib import Path
import unittest

from probe_depth_decision_guidance import validate_pair
from verify_spatial_guidance import validate_display_clock


BASE = Path(__file__).resolve().parents[2] / 'Main_Control/spatial_check/results/closed-boundary-20261110/round5-full-regression'
OLD = Path(__file__).resolve().parents[2] / 'Main_Control/spatial_check/results/resume-20261110/round5-final'
AUTHORITY = Path(__file__).resolve().parents[2] / 'Main_Control/spatial_check/results/closed-boundary-20261110/round3-audit/oracle_cells_and_sources.json'
CURRENT = Path(__file__).resolve().parent / 'results/spatial_closed_boundary_final_20261110'


class DecisionAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = [json.loads(line) for line in (BASE / 'frozen_events.jsonl').read_text(encoding='utf-8').splitlines()]
        cls.results = [json.loads(line) for line in (BASE / 'spatial_results.jsonl').read_text(encoding='utf-8').splitlines()]
        cls.known = {item['spatial_input']['source_frame_id']: item for item in cls.events[:3]}
        cls.authority = {row['frame']: row for row in json.loads(AUTHORITY.read_text(encoding='utf-8'))}

    def validate(self, source=None, result=None):
        return validate_pair(source or self.events[2], result or self.results[2], BASE,
                             allowed_actions=('advance', 'detour_left', 'detour_right'),
                             require_path_evidence=True, known_source_frames=self.known,
                             allow_earlier_deadline=True,
                             authoritative_path_cells=self.authority)

    def test_detour_public_shape_only(self):
        decision, _ = self.validate()
        self.assertEqual(decision['action'], 'detour_left')
        self.assertGreater(len(self.results[2]['path_evidence_cells']), 0)

    def test_path_cell_deadline_cannot_be_renewed(self):
        result = copy.deepcopy(self.results[2])
        result['path_evidence_cells'][0]['expires_at_s'] += .2
        with self.assertRaisesRegex(ValueError, '截止时间'):
            self.validate(result=result)

    def test_path_decision_deadline_must_match_source_cells(self):
        result = copy.deepcopy(self.results[2])
        result['development_decision']['valid_until_monotonic_s'] += .01
        with self.assertRaisesRegex(ValueError, '最早截止时间'):
            self.validate(result=result)

    def test_changed_depth_source_rejected(self):
        source = copy.deepcopy(self.events[2])
        source['spatial_input']['session_id'] = 'other-session'
        with self.assertRaisesRegex(ValueError, '归属'):
            self.validate(source=source)

    def test_deleting_closed_endpoint_cells_rejected(self):
        result = copy.deepcopy(self.results[2])
        result['path_evidence_cells'] = [cell for cell in result['path_evidence_cells']
                                         if not (cell['row'] == 39 and 13 <= cell['col'] <= 20)]
        with self.assertRaisesRegex(ValueError, '权威集合'):
            self.validate(result=result)

    def test_old_missing_eight_cells_rejected(self):
        old = json.loads((OLD / 'results.jsonl').read_text(encoding='utf-8').splitlines()[2])
        with self.assertRaisesRegex(ValueError, '权威集合'):
            self.validate(result=old)

    def test_deleting_old_source_and_renewing_deadline_rejected(self):
        result = copy.deepcopy(self.results[2])
        result['path_evidence_cells'] = [cell for cell in result['path_evidence_cells']
                                         if cell['source_frame_id'] != 'f2']
        result['path_evidence_valid_until_monotonic_s'] = 10.59
        result['development_decision']['valid_until_monotonic_s'] = 10.59
        with self.assertRaisesRegex(ValueError, '权威集合|最早期限'):
            self.validate(result=result)

    @staticmethod
    def display():
        result = json.loads((CURRENT / 'result.json').read_text(encoding='utf-8'))
        rows = [json.loads(line) for line in (CURRENT / 'dashboard.jsonl').read_text(encoding='utf-8').splitlines()]
        return result, rows

    def test_sdk_domain_cannot_use_host_seconds(self):
        result, rows = self.display()
        frame = next(row for row in rows if row['kind'] == 'frame' and row['source_frame_id'] == 'f1')
        frame['data']['sourcePtsS'] = frame['original_frame_s']
        with self.assertRaisesRegex(ValueError, 'SDK时间域'):
            validate_display_clock(result, rows)

    def test_resume_cannot_publish_before_buffered_frame_consumption(self):
        result, rows = self.display()
        frame = next(row for row in rows if row['kind'] == 'frame' and row['source_frame_id'] == 'f7')
        frame['replay_offset_ms'] = frame['source_replay_offset_ms']
        frame['publish_replay_offset_ms'] = frame['source_replay_offset_ms']
        with self.assertRaisesRegex(ValueError, '提前发布|须先'):
            validate_display_clock(result, rows)

    def test_buffered_spatial_cannot_renew_deadline(self):
        result, rows = self.display()
        spatial = next(row for row in rows if row.get('type') == 'spatial' and row.get('source_frame_id') == 'f7')
        spatial['data']['sourceRemainingMs'] += 3
        with self.assertRaisesRegex(ValueError, '续期'):
            validate_display_clock(result, rows)


if __name__ == '__main__':
    unittest.main()

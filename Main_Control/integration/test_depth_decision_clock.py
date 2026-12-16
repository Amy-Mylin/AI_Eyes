"""回放适配的过期边界和同帧来源；不重算深度场景。"""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from probe_depth_decision_guidance import GuidanceControl, run, validate_pair, replay_times


BASE = Path(__file__).parent / 'results/synthetic_space_sequence'
EVENTS = BASE / 'events.jsonl'
RESULTS = BASE / 'spatial_results.jsonl'


class DecisionClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = [json.loads(line) for line in EVENTS.read_text(encoding='utf-8').splitlines()]
        cls.results = [json.loads(line) for line in RESULTS.read_text(encoding='utf-8').splitlines()]

    def test_original_deadline_not_reissued_from_evaluation(self):
        trace = run(EVENTS, RESULTS)['trace']
        first = trace[0]
        mapped = first['source_and_replay_time']
        self.assertEqual(mapped['replay_frame_ms'], 100000)
        self.assertEqual(mapped['replay_evaluation_ms'], 100010)
        self.assertEqual(mapped['replay_deadline_ms'], 100500)
        self.assertEqual(first['input']['data']['valid_until_mono_ms'], 100500)
        started = next(item for item in trace[1]['outputs'] if item['type'] == 'guidance.event')
        self.assertEqual(started['data']['valid_until_mono_ms'], 100500)

    def test_late_equal_deadline_and_future_frame_rejected(self):
        for offset in (2.0, 0.5, -0.01):
            source = copy.deepcopy(self.sources[0])
            source['spatial_input']['evaluation_monotonic_s'] = source['spatial_input']['frame_monotonic_s'] + offset
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, '未来|到期'):
                validate_pair(source, self.results[0], BASE)

    def test_replay_mapping_never_extends_boundary(self):
        spec = copy.deepcopy(self.sources[0]['spatial_input'])
        spec['evaluation_monotonic_s'] = spec['frame_monotonic_s'] + spec['max_age_s']
        with self.assertRaisesRegex(ValueError, '到期'):
            replay_times(spec, spec['frame_monotonic_s'])

    def test_out_of_order_and_same_frame_replay_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent / 'results') as temporary:
            folder = Path(temporary)
            for image in ('depth_f1.png', 'depth_f2.png'):
                shutil.copyfile(BASE / image, folder / image)
            first = copy.deepcopy(self.sources[0])
            second = copy.deepcopy(self.sources[1])
            first_result = copy.deepcopy(self.results[0])
            second_result = copy.deepcopy(self.results[1])
            (folder / 'events.jsonl').write_text('\n'.join(json.dumps(x) for x in (first, first)), encoding='utf-8')
            (folder / 'results.jsonl').write_text('\n'.join(json.dumps(x) for x in (first_result, first_result)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '同帧重读'):
                run(folder / 'events.jsonl', folder / 'results.jsonl')
            second['spatial_input']['frame_monotonic_s'] = first['spatial_input']['frame_monotonic_s'] - .01
            second['spatial_input']['evaluation_monotonic_s'] = first['spatial_input']['evaluation_monotonic_s'] - .01
            second_result['frame_monotonic_s'] = second['spatial_input']['frame_monotonic_s']
            second_result['evaluation_monotonic_s'] = second['spatial_input']['evaluation_monotonic_s']
            (folder / 'events.jsonl').write_text('\n'.join(json.dumps(x) for x in (first, second)), encoding='utf-8')
            (folder / 'results.jsonl').write_text('\n'.join(json.dumps(x) for x in (first_result, second_result)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '倒退'):
                run(folder / 'events.jsonl', folder / 'results.jsonl')

    def test_production_controller_rejects_fixture_source(self):
        fixture = run(EVENTS, RESULTS)['trace'][0]['input']
        production = GuidanceControl(instance_id='production', fixture_mode=False)
        with self.assertRaises(ValueError):
            production.handle(fixture)


if __name__ == '__main__':
    unittest.main()

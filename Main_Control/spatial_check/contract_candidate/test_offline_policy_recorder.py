"""记录器须经正常合成开始意图与主控唯一队列输出完整消息。"""

import asyncio
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'guidance_control'))
from offline_policy_recorder import OfflinePolicyRecorder
from test_policy import fact


class OfflinePolicyRecorderTest(unittest.TestCase):
    def test_start_and_full_event_contract_from_provider_shaped_fact(self):
        async def run():
            recorder = OfflinePolicyRecorder(session_id='walk-one',
                clock_id='clock-one')
            await recorder.start(before_first_observed_ms=900)
            current = fact(seq=1, now=1000)
            current['deadline_clock_domain'] = 'recorded_monotonic_context'
            current['bypass']['deadline_clock_domain'] = 'recorded_monotonic_context'
            result = {'schema': 'classroom-guidance-provider.v1',
                'session_id': 'walk-one', 'source_frame_id': 'f1',
                'policy_fact': current, 'bypass': current['bypass'],
                'missing': []}
            messages = await recorder.accept_provider_result(result)
            events = [row for row in messages if row['type'] == 'guidance.event']
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual(event['schema_version'], 'interaction.v0.1')
            self.assertEqual(event['evidence_mode'], 'synthetic')
            self.assertEqual(event['data']['text'], '前方有障碍，建议从右侧绕。')
            self.assertEqual(event['data']['valid_until_mono_ms'],
                             current['valid_until_mono_ms'])
            self.assertEqual(recorder.records[0]['kind'], 'control_start')
        asyncio.run(run())


if __name__ == '__main__':
    unittest.main()

"""把空间源码实际生成的合成 v2 结果送入引导控制，验证不得越级授权。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control' / 'guidance_control'))
from control import GuidanceControl  # noqa: E402


def probe(result_path):
    data = Path(result_path).read_bytes()
    space = json.loads(data)
    if space.get('schema') != 'spatial-check-result.v2' or space.get('synthetic') is not True:
        raise ValueError('需要空间源码实际输出的合成 v2 结果')
    controller = GuidanceControl(instance_id='integration-synthetic', fixture_mode=True)
    now = 10100
    evidence = {'type': 'guidance.evidence', 'timestamp_mono_ms': now,
                'clock_id': 'synthetic-replay-clock',
                'producer': {'role': 'test_fixture', 'instance_id': 'synthetic-spatial-source'},
                'evidence_mode': 'synthetic',
                'data': {'clock_id': 'synthetic-replay-clock', 'sequence': 1,
                         'observed_mono_ms': now, 'valid_until_mono_ms': now + 500,
                         'space': space}}
    controller.handle(evidence)
    intent = {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
              'message_id': 'fixture-start', 'request_id': 'fixture-start', 'session_id': 'synthetic-session',
              'timestamp_mono_ms': now + 1, 'deadline_mono_ms': now + 100,
              'clock_id': 'synthetic-replay-clock',
              'evidence_mode': 'synthetic',
              'producer': {'role': 'test_fixture', 'instance_id': 'synthetic-control'},
              'data': {'action': 'start_guidance', 'utterance_id': 'fixture-utterance',
                       'final_transcript': '开始引导', 'asr_stage': 'final',
                       'source_kind': 'synthetic_fixture', 'user_confirmed': True,
                       'target_ref': {'kind': 'local'}}}
    out = controller.handle(intent)
    return {'schema': 'integration-guidance-probe.v1', 'evidence': 'synthetic',
            'space_result_sha256': hashlib.sha256(data).hexdigest(),
            'space_verdict': space['verdict'], 'space_movement_permission': space['movement_permission'],
            'control_result': next(item['data'] for item in out if item['type'] == 'control.result'),
            'guidance_event_count': sum(item['type'] == 'guidance.event' for item in out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('space_result', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.space_result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(result['control_result']['reason_code'], result['guidance_event_count'])


if __name__ == '__main__':
    main()

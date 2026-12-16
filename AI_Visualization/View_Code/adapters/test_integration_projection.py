"""只读使用各模块已存结果验证适配字段与拒绝分支。"""

import json
from pathlib import Path
import unittest

from integration_projection import (
    body_from_export, enrich_perception, guidance_from_message,
    navigation_from_route, spatial_from_v2, spatial_development_from_v2,
)


ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


class ProjectionTests(unittest.TestCase):
    def test_development_detour_and_sparse_unknown(self):
        path = ROOT / 'Main_Control/spatial_check/results/resume-20261110/round4-versioned-input/results.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        detour = next(row for row in rows
                      if row['development_decision']['action'] == 'detour_left')
        value = spatial_development_from_v2(detour, 't1', '可信上游合成结果',
                                            evidence_mode='synthetic', remaining_ms=300)
        self.assertEqual(value['verdict'], '绕行候选')
        self.assertEqual(value['developmentDecision']['action'], 'detour_left')
        self.assertEqual(value['developmentDecision']['candidatePathXZ'],
                         detour['development_decision']['candidate_path_xz_m'])
        self.assertFalse(value['developmentDecision']['movementPermission'])
        with self.assertRaisesRegex(ValueError, '不能升为实时'):
            spatial_development_from_v2(detour, 't1', '错误live',
                                        evidence_mode='live', remaining_ms=300)
        broken = json.loads(json.dumps(detour))
        broken['development_decision']['spatial_source_frame_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, '来源帧|顶层空间帧'):
            spatial_development_from_v2(broken, 't1', '错帧',
                                        evidence_mode='synthetic', remaining_ms=300)
        no_top_pose = json.loads(json.dumps(detour))
        del no_top_pose['pose_source_frame_id']
        with self.assertRaisesRegex(ValueError, '顶层空间帧'):
            spatial_development_from_v2(no_top_pose, 't1', '缺顶层位姿',
                                        evidence_mode='synthetic', remaining_ms=300)
        unknown = next(row for row in rows
                       if row['development_decision']['action'] == 'observe')
        cleared = spatial_development_from_v2(unknown, 't1', '未知撤销',
                                              evidence_mode='synthetic')
        self.assertEqual(cleared['verdict'], '未知')
        self.assertNotIn('developmentDecision', cleared)
        sparse = {
            'schema': 'spatial-check-result.v2', 'movement_permission': False,
            'verdict': '未知', 'reason': '位姿丢失或尚未跟踪',
            'source_frame_id': 'f8', 'session_id': 'synthetic-session',
            'development_decision': {
                'schema': 'spatial-development-decision.v1', 'synthetic': False,
                'action': 'observe', 'candidate_path_xz_m': None,
                'actionable_in_replay': False, 'reason': '位姿丢失或尚未跟踪',
                'spatial_source_frame_id': 'f8', 'session_id': 'synthetic-session',
                'reference_epoch': None, 'valid_until_monotonic_s': None,
            },
        }
        sparse_output = spatial_development_from_v2(
            sparse, 't1', '稀疏未知', evidence_mode='synthetic')
        self.assertEqual(sparse_output['sourceFrameId'], 'f8')
        self.assertNotIn('developmentDecision', sparse_output)
        # 合同边界夹具：仅证明录制候选可供观察，不声称有真实场景正例。
        recorded = json.loads(json.dumps(detour))
        recorded['synthetic'] = False
        recorded['evidence'] = 'depth-derived'
        recorded['development_decision']['synthetic'] = False
        recorded['development_decision']['actionable_in_replay'] = False
        recorded['development_decision']['valid_until_monotonic_s'] = None
        historical = spatial_development_from_v2(
            recorded, 't1', '合同边界夹具', evidence_mode='recorded',
            remaining_ms=300)
        self.assertFalse(historical['developmentDecision']['actionableInReplay'])
        self.assertIsNone(historical['developmentDecision']['validUntilMonotonicS'])
        self.assertEqual(historical['verdict'], '绕行候选')
        recorded['path_evidence_valid_until_monotonic_s'] = None
        with self.assertRaisesRegex(ValueError, '来源观测期限'):
            spatial_development_from_v2(
                recorded, 't1', '缺期限夹具', evidence_mode='recorded',
                remaining_ms=300)

    def test_full_perception_and_source_match(self):
        base = 'Moxing/perception_lab/results/perception_v1_transport/'
        display = read(base + 'display_v1_payloads.json')
        verification = read(base + 'display_v1_verification.json')
        path = ROOT / 'Moxing/perception_lab/results/object_feed_video_v1/observations.jsonl'
        observation = next(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                           if json.loads(line)['tick'] == 34)
        event = enrich_perception(display, observation, verification, 190)
        self.assertEqual(sum(len(ring) for obj in event['data']['objects']
                             for ring in obj['contoursPixels']), 332)
        self.assertEqual(event['data']['sourceSchema'], 'object-observations.v1')
        bad = dict(observation, source_frame=204)
        with self.assertRaisesRegex(ValueError, '帧号'):
            enrich_perception(display, bad, verification, 190)

    def test_spatial_synthetic_never_promoted_to_live(self):
        result = read('Main_Control/spatial_check/example_synthetic/result.json')
        data = spatial_from_v2(result, 't1', '合成源', evidence_mode='synthetic')
        self.assertEqual(data['evidenceMode'], 'synthetic')
        with self.assertRaisesRegex(ValueError, '不能升为实时'):
            spatial_from_v2(result, 't1', '合成源', evidence_mode='live',
                            remaining_ms=400, source_frame_id='f1')

    def test_body_earliest_deadline_uses_timezones(self):
        profile = {
            'schemaVersion': 'body-profile/1',
            'exportedAt': '2026-11-09T00:00:00Z',
            'records': [
                {'id': 'w', 'validUntil': '2027-01-01T08:00:00+08:00'},
                {'id': 'd', 'validUntil': '2027-01-01T03:00:00Z'},
            ],
            'spatialInput': {
                'status': 'ready_for_spatial_review', 'widthCm': 52,
                'depthCm': 30, 'safetyMarginCm': None, 'conditionId': 'winter',
                'reasons': [], 'recordIds': ['w', 'd'],
            },
        }
        data = body_from_export(profile, 't1', '测试档案')
        self.assertEqual(data['validUntil'], '2027-01-01T08:00:00+08:00')
        profile['records'][0]['validUntil'] = None
        self.assertEqual(body_from_export(profile, 't1', '测试档案')['status'], 'unavailable')

    def test_route_and_guidance_actual_fields(self):
        route = read('Main_Control/route_navigation/evidence/development_route.json')
        query = read('Main_Control/route_navigation/evidence/replay_result.json')['route_queries'][0]
        nav = navigation_from_route(route, query, 't1', '开发路线')
        self.assertEqual(nav['status'], 'locating')
        self.assertEqual(nav['referenceEpoch'], query['navigation']['reference_epoch'])
        playback = {
            'schema_version': 'interaction.v0.1', 'type': 'playback.status',
            'message_id': 'p1', 'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture'},
            'data': {'source_event_id': 'e1', 'utterance_id': 'u1',
                     'segment_index': 0, 'occurred_mono_ms': 100,
                     'state': 'completed'},
        }
        value = guidance_from_message(playback, 't1', '夹具')
        self.assertEqual((value['eventId'], value['segmentIndex']), ('e1', 0))
        cancel = {
            'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
            'message_id': 'c2', 'request_id': 'r1', 'status': 'ok',
            'evidence_mode': 'synthetic', 'producer': {'role': 'test_fixture'},
            'data': {'target_event_id': 'e1', 'device_stopped': False,
                     'queue_cleared': True},
        }
        self.assertEqual(guidance_from_message(cancel, 't1', '夹具')['state'],
                         'cancel_unknown')
        cancel['data']['device_stopped'] = True
        self.assertEqual(guidance_from_message(cancel, 't1', '夹具')['state'],
                         'cancelled')


if __name__ == '__main__':
    unittest.main()

"""同批真实短帧上的身体/空间回执绑定；缺近段时路线保持非行动。"""

import itertools
from pathlib import Path
import unittest

from runtime import IntegrationRuntime
from input import SceneCaptureReplay
from navigation import load_route


ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / 'Scene_Capture/captures/20261109_165408'
ROUTE = ROOT / 'Main_Control/route_navigation/evidence/development_route.json'


class RouteContextTests(unittest.TestCase):
    def test_same_frame_refusal_and_bad_body_receipts(self):
        source = SceneCaptureReplay(CAPTURE)
        route = load_route(ROUTE)
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     route=route, fixture_mode=True,
                                     expected_session_id=source.session_id)
        rows = []
        for index, packet in enumerate(itertools.islice(source, 76, 81)):
            rgb_time = packet.meta['timestamps']['rgb_ms']
            evidence = {'source_capture': CAPTURE.name, 'run_id': packet.meta['run_id'],
                        'session_id': packet.meta['session_id'], 'stream_id': 'd435i-rgbd',
                        'frame_id': packet.meta['source']['sample_id'],
                        'clock': packet.meta['timestamps']['rgb_clock'],
                        'local_reference_epoch': 1,
                        'evidence_mode': 'synthetic', 'source': 'synthetic_body_direction_overlay_only',
                        'vector_anchor': [0, 0, 1], 'valid_until_ms': rgb_time + 100}
            if index == 2:
                evidence['frame_id'] = 'wrong-frame'
            if index == 3:
                evidence['local_reference_epoch'] = 2
            if index == 4:
                evidence['valid_until_ms'] = rgb_time
            rows.append(runtime.handle_packet(packet, navigation_context={
                'schema': 'integration-route-context.v1', 'body_direction_evidence': evidence}))
        self.assertEqual(len(rows), 5)
        good = rows[1]
        self.assertEqual(good['pose']['tracking'], 'tracking')
        self.assertEqual(good['route_location']['route_status'], 'localized')
        self.assertIsNotNone(good['route_input_evidence']['body_forward_route'])
        refusal = good['route_input_evidence']['spatial_receipt']
        self.assertEqual(refusal['frame_id'], good['frame_id'])
        self.assertFalse(refusal['connected_passage_valid'])
        self.assertFalse(refusal['movement_permission'])
        self.assertEqual(refusal['reason'], 'near_connection_unverified')
        for row in rows:
            self.assertFalse(row['navigation']['actionable'])
            self.assertIn('near_connection_unverified', row['missing_dependencies'])
        for row in rows[2:]:
            self.assertIsNone(row['route_input_evidence']['body_forward_route'])
            self.assertIsNone(row['route_input_evidence']['spatial_receipt'])
        self.assertEqual(rows[-1]['pose']['tracking'], 'tracking')


if __name__ == '__main__':
    unittest.main()

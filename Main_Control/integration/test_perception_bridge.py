"""ObjectFeed同帧空候选、过期和EOF；测试夹具不代替模型推理。"""

import copy
import hashlib
from pathlib import Path
import unittest

from runtime import IntegrationRuntime
from input import FramePacket, SceneCaptureReplay
from perception_bridge import PerceptionBridge


CAPTURE = Path(__file__).resolve().parents[2] / 'Scene_Capture/captures/20261109_165408'


def mapped(packet, observed_ms=10_000):
    meta = copy.deepcopy(packet.meta)
    meta['replay_clock'] = {'epoch': 'test-replay-epoch', 'observed_ms': observed_ms,
                            'evaluation_ms': observed_ms, 'source_basis': 'depth_source'}
    return FramePacket(meta, packet.rgb_bgr, packet.depth_z16)


class PerceptionBridgeTests(unittest.TestCase):
    def test_same_packet_empty_is_valid_then_stale_and_eof(self):
        now = [10_000_000_000]
        bridge = PerceptionBridge(lambda image: [object()], lambda result, hw: [],
                                  clock_ns=lambda: now[0])
        packet = mapped(next(iter(SceneCaptureReplay(CAPTURE))))
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     perception_bridge=bridge)
        row = runtime.handle_packet(packet)
        self.assertEqual(row['kind'], 'frame')
        self.assertTrue(row['perception_status']['available'])
        self.assertEqual(row['perception_status']['candidate_count'], 0)
        event = next(item['data'] for item in row['dashboard_events'] if item['type'] == 'perception')
        self.assertEqual(event['frameId'], row['frame_id'])
        self.assertEqual(event['sourceFrameNumber'], packet.meta['source']['rgb_frame'])
        self.assertEqual(event['sourceHash'], hashlib.sha256(
            Path(packet.meta['source']['rgb_path']).read_bytes()).hexdigest())
        self.assertEqual(event['sourcePtsS'], 0)
        self.assertEqual(event['objects'], [])
        self.assertNotIn('distanceMeters', event)
        now[0] += 301_000_000
        self.assertFalse(bridge.feed.read().available)
        self.assertEqual(bridge.feed.read().reason, 'age_exceeded_at_read')
        runtime.handle_source_status({'state': 'eof'})
        self.assertFalse(bridge.feed.read().available)
        self.assertEqual(bridge.feed.read().state, 'stopped')

    def test_wrong_source_clears_only_objects_after_source_rejection(self):
        now = [10_000_000_000]
        bridge = PerceptionBridge(lambda image: [object()], lambda result, hw: [],
                                  clock_ns=lambda: now[0])
        packet = mapped(next(iter(SceneCaptureReplay(CAPTURE))))
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     perception_bridge=bridge)
        runtime.handle_packet(packet)
        packet.meta['session_id'] = 'wrong-session'
        revoked = runtime.handle_packet(packet)
        self.assertEqual(revoked['kind'], 'revocation')
        self.assertFalse(bridge.feed.read().available)

    def test_synthetic_chair_candidate_keeps_original_box_and_contour(self):
        now = [10_000_000_000]
        contour = [[10, 20], [100, 20], [100, 120], [10, 120]]
        candidate = {'class_id': 821, 'name': 'chair', 'confidence': .8,
                     'xyxy': [10, 20, 100, 120], 'contours': [contour]}
        bridge = PerceptionBridge(lambda image: [object()],
                                  lambda result, hw: [candidate], clock_ns=lambda: now[0])
        packet = mapped(next(iter(SceneCaptureReplay(CAPTURE))))
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     perception_bridge=bridge)
        row = runtime.handle_packet(packet)
        event = next(item['data'] for item in row['dashboard_events'] if item['type'] == 'perception')
        self.assertEqual(event['frameId'], row['frame_id'])
        self.assertEqual(event['sourceFrameNumber'], packet.meta['source']['rgb_frame'])
        self.assertEqual(row['perception_status']['candidate_count'], 1)
        item = event['objects'][0]
        self.assertEqual(item['classId'], 821)
        self.assertEqual(item['boxPixels'], [10.0, 20.0, 100.0, 120.0])
        self.assertEqual(item['contoursPixels'], [contour])
        self.assertEqual(item['observations'], 1)
        self.assertEqual(item['trackStatus'], 'tentative')
        self.assertNotIn('distanceMeters', item)
        now[0] += 301_000_000
        self.assertFalse(bridge.feed.read().available)
        runtime.handle_source_status({'state': 'eof'})
        self.assertIsNone(bridge.feed.read().frame)

    def test_live_original_arrival_310ms_never_renews(self):
        now = [10_000_000_000]
        calls = [0]
        def predictor(image):
            calls[0] += 1
            return [object()]
        bridge = PerceptionBridge(predictor, lambda result, hw: [], clock_ns=lambda: now[0],
                                  live_timebase_id='trusted-live-clock')
        original = next(iter(SceneCaptureReplay(CAPTURE)))
        meta = copy.deepcopy(original.meta)
        meta['source']['kind'] = 'realsense_live'
        meta['source']['receive_timebase_id'] = 'trusted-live-clock'
        meta['received_monotonic_ns'] = now[0] - 310_000_000
        packet = FramePacket(meta, original.rgb_bgr, original.depth_z16)
        report, event = bridge.process(packet, 'f00000', 'task')
        self.assertEqual(report['state'], 'stale')
        self.assertIsNone(event)
        self.assertEqual(calls[0], 0)
        meta['received_monotonic_ns'] = now[0] - 300_000_000
        report, _ = bridge.process(FramePacket(meta, original.rgb_bgr, original.depth_z16), 'f00000', 'task')
        self.assertEqual(report['state'], 'stale')
        meta['source']['receive_timebase_id'] = 'wrong-clock'
        report, _ = bridge.process(FramePacket(meta, original.rgb_bgr, original.depth_z16), 'f00000', 'task')
        self.assertEqual(report['reason'], 'live_rgb_timebase_unverified')

    def test_processing_crosses_original_deadline(self):
        now = [10_000_000_000]
        original = next(iter(SceneCaptureReplay(CAPTURE)))
        meta = copy.deepcopy(original.meta)
        meta['source']['kind'] = 'realsense_live'
        meta['source']['receive_timebase_id'] = 'trusted-live-clock'
        meta['received_monotonic_ns'] = now[0] - 250_000_000
        packet = FramePacket(meta, original.rgb_bgr, original.depth_z16)
        def predictor(image):
            now[0] += 60_000_000
            return [object()]
        bridge = PerceptionBridge(predictor, lambda result, hw: [], clock_ns=lambda: now[0],
                                  live_timebase_id='trusted-live-clock')
        report, event = bridge.process(packet, 'f00000', 'task')
        self.assertFalse(report['available'])
        self.assertEqual(report['state'], 'stale')
        self.assertIsNone(event)

    def test_rgb_only_keeps_2d_and_revokes_depth_state(self):
        now = [10_000_000_000]
        first, second = [packet for _, packet in zip(range(2), SceneCaptureReplay(CAPTURE))]
        first = mapped(first)
        second = mapped(second, observed_ms=10_534)
        bridge = PerceptionBridge(lambda image: [object()], lambda result, hw: [],
                                  clock_ns=lambda: now[0])
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     perception_bridge=bridge)
        runtime.handle_packet(first)
        now[0] += 534_000_000
        meta = copy.deepcopy(second.meta)
        meta['validity']['temporal'] = False
        meta['validity']['depth'] = False
        meta['validity']['depth_geometry'] = False
        meta['timestamps']['depth_ms'] = None
        meta['timestamps']['depth_clock'] = None
        meta['replay_clock'] = {'epoch': 'test-replay-epoch', 'observed_ms': 10_534,
                                'source_basis': 'rgb_source', 'source_frame_id': 'f00001',
                                'original_rgb_timestamp_ms': meta['timestamps']['rgb_ms'],
                                'source_clock': meta['timestamps']['rgb_clock']}
        rgb_only = FramePacket(meta, second.rgb_bgr, None)
        row = runtime.handle_packet(rgb_only)
        self.assertEqual(row['kind'], 'frame')
        self.assertTrue(row['rgb_only'])
        self.assertFalse(row['pose_valid'])
        self.assertEqual(row['pose']['tracking'], 'lost')
        self.assertEqual(row['spatial_status'], 'unknown')
        self.assertTrue(row['perception_status']['available'])
        self.assertEqual(row['perception_status']['candidate_count'], 0)
        self.assertTrue(any(item['type'] == 'perception' and item['data']['frameId'] == 'f00001'
                            for item in row['dashboard_events']))
        self.assertTrue(any(item['type'] == 'pose' and item['data']['tracking'] == 'lost'
                            for item in row['dashboard_events']))

    def test_rgb_only_without_independent_clock_revokes_source(self):
        original = next(iter(SceneCaptureReplay(CAPTURE)))
        meta = copy.deepcopy(original.meta)
        meta['validity']['temporal'] = False
        meta['validity']['depth_geometry'] = False
        meta['timestamps']['depth_ms'] = None
        meta['timestamps']['depth_clock'] = None
        bridge = PerceptionBridge(lambda image: [object()], lambda result, hw: [])
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     perception_bridge=bridge)
        result = runtime.handle_packet(FramePacket(meta, original.rgb_bgr, None))
        self.assertEqual(result['kind'], 'revocation')
        self.assertIn('RGB时基', result['reason'])

    def test_same_track_keeps_display_id_across_frames_and_changes_run(self):
        now = [10_000_000_000]
        candidate = {'class_id': 821, 'name': 'chair', 'confidence': .8,
                     'xyxy': [10, 20, 100, 120],
                     'contours': [[[10, 20], [100, 20], [100, 120], [10, 120]]]}
        bridge = PerceptionBridge(lambda image: [object()], lambda result, hw: [candidate],
                                  clock_ns=lambda: now[0])
        original = next(iter(SceneCaptureReplay(CAPTURE)))
        first = mapped(original)
        _, first_event = bridge.process(first, 'f00000', 'task')
        second_meta = copy.deepcopy(first.meta)
        second_meta['source']['rgb_frame'] = original.meta['source']['rgb_frame'] + 1
        second_meta['timestamps']['rgb_ms'] += 100
        second_meta['timestamps']['depth_ms'] += 100
        second_meta['replay_clock']['observed_ms'] += 100
        now[0] += 100_000_000
        _, second_event = bridge.process(FramePacket(second_meta, original.rgb_bgr, original.depth_z16),
                                         'fixture-second', 'task')
        self.assertEqual(first_event['objects'][0]['id'], second_event['objects'][0]['id'])
        self.assertEqual(first_event['objects'][0]['observations'], 1)
        self.assertEqual(second_event['objects'][0]['observations'], 2)
        bridge.status('source_eof')
        third_meta = copy.deepcopy(second_meta)
        third_meta['run_id'] = 'other-run'
        third_meta['session_id'] = 'other-session'
        third_meta['source']['rgb_frame'] = 1
        third_meta['timestamps']['rgb_ms'] += 100
        third_meta['timestamps']['depth_ms'] += 100
        third_meta['replay_clock']['observed_ms'] += 100
        third_meta['replay_clock']['epoch'] = 'other-epoch'
        now[0] += 100_000_000
        _, third_event = bridge.process(FramePacket(third_meta, original.rgb_bgr, original.depth_z16),
                                        'other-frame', 'task')
        self.assertNotEqual(first_event['objects'][0]['id'], third_event['objects'][0]['id'])


if __name__ == '__main__':
    unittest.main()

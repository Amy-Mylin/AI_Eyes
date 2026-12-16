"""公共入口的旧帧、断流时钟与 fixture 隔离边界。"""

import copy
import unittest
from pathlib import Path

from runtime import IntegrationRuntime, frame_from_packet
from replay_synthetic_control import synthetic_evidence, control_intent
from input import FramePacket, SceneCaptureReplay
from producer import from_scene_capture
from task_direction import IDENTITY


CAPTURE = Path(__file__).resolve().parents[2] / 'Scene_Capture/captures/20261109_165408'


class RuntimeTests(unittest.TestCase):
    def packets(self, count):
        source = SceneCaptureReplay(CAPTURE)
        return [packet for _, packet in zip(range(count), source)]

    def test_tick_revokes_and_late_frame_rejected(self):
        first, second, third = self.packets(3)
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd')
        runtime.handle_packet(first)
        at = first.meta['timestamps']['depth_ms'] + 701
        expired = runtime.tick(at)
        self.assertFalse(expired['pose_valid'])
        self.assertEqual(expired['pose_event']['reason'], 'pose_expired_no_new_frame')
        late = runtime.handle_packet(second)
        self.assertEqual(late['kind'], 'revocation')
        self.assertIn('迟到帧', late['reason'])
        recovered = runtime.handle_packet(third)
        self.assertEqual(recovered['kind'], 'frame')
        self.assertEqual(recovered['pose']['tracking'], 'initializing')

    def test_duplicate_and_pause_need_new_packet(self):
        first, second = self.packets(2)
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd')
        runtime.handle_packet(first)
        duplicate = runtime.handle_packet(first)
        self.assertEqual(duplicate['kind'], 'revocation')
        self.assertIn('旧帧', duplicate['reason'])
        runtime.pause_source()
        with self.assertRaisesRegex(ValueError, '暂停'):
            runtime.handle_packet(first)
        runtime.resume_source()
        restored = runtime.handle_packet(second)
        self.assertEqual(restored['pose']['tracking'], 'initializing')

    def test_old_capture_cannot_arrive_with_new_evaluation(self):
        first, second = self.packets(2)
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd')
        runtime.handle_packet(first, evaluation_source_ms=first.meta['timestamps']['depth_ms'] + 600)
        late = runtime.handle_packet(second, evaluation_source_ms=second.meta['timestamps']['depth_ms'] + 100)
        self.assertEqual(late['kind'], 'revocation')
        self.assertIn('迟到帧', late['reason'])

    def test_real_runtime_rejects_fixture_approval(self):
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd')
        fixture = synthetic_evidence(('STRAIGHT', '通过候选', [[0, 0], [0, 1]], 'synthetic', None, None), 1, 100)
        fixture.pop('_fixture_decision', None)
        with self.assertRaises(ValueError):
            runtime.handle_control(fixture)

    def test_capture_identity_must_match_packet(self):
        first = self.packets(1)[0]
        runtime = IntegrationRuntime(source_capture='other-capture', stream_id='d435i-rgbd')
        output = runtime.handle_packet(first)
        self.assertEqual(output['kind'], 'revocation')
        self.assertIn('采集', output['reason'])

    def test_missing_spatial_context_keeps_pose_tracking(self):
        first, second, third = self.packets(3)
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd')
        runtime.handle_packet(first)
        middle = runtime.handle_packet(second, spatial_context={
            'schema': 'integration-spatial-context.v1', 'mode': 'production'})
        last = runtime.handle_packet(third)
        self.assertEqual(middle['kind'], 'frame')
        self.assertEqual(middle['spatial_status'], 'unknown')
        self.assertEqual(middle['pose']['tracking'], 'tracking')
        self.assertEqual(last['pose']['tracking'], 'tracking')

    def test_live_metadata_requires_evaluation_clock(self):
        recorded = self.packets(1)[0]
        meta = copy.deepcopy(recorded.meta)
        meta['source']['kind'] = 'realsense_live'
        meta['source'].pop('sample_id', None)
        packet = FramePacket(meta, recorded.rgb_bgr, recorded.depth_z16)
        frame = frame_from_packet(packet, CAPTURE.name, 'd435i-rgbd')
        self.assertEqual(frame.frame_id, f"d{meta['source']['depth_frame']}-r{meta['source']['rgb_frame']}")
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd', mode='live')
        result = runtime.handle_packet(packet)
        self.assertEqual(result['kind'], 'revocation')
        self.assertIn('时钟映射', result['reason'])

    def test_live_pose_rechecked_after_processing(self):
        first, second = self.packets(2)
        packets = []
        for original in (first, second):
            meta = copy.deepcopy(original.meta)
            meta['source']['kind'] = 'realsense_live'
            packets.append(FramePacket(meta, original.rgb_bgr, original.depth_z16))
        now = [packets[0].meta['timestamps']['depth_ms']]
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     mode='live', verify_live_clock=lambda packet, value: True,
                                     live_now_source_ms=lambda: now[0])
        runtime.handle_packet(packets[0], evaluation_source_ms=now[0])
        now[0] = packets[1].meta['timestamps']['depth_ms']
        original_process = runtime.pipeline.locate_frame
        def delayed_process(*args, **kwargs):
            result = original_process(*args, **kwargs)
            now[0] = packets[1].meta['timestamps']['rgb_ms'] + 701
            return result
        runtime.pipeline.locate_frame = delayed_process
        row = runtime.handle_packet(packets[1], evaluation_source_ms=packets[1].meta['timestamps']['depth_ms'])
        self.assertEqual(row['pose']['tracking'], 'lost')
        self.assertFalse(row['pose_valid'])
        self.assertFalse(any(item['type'] == 'navigation' for item in row['dashboard_events']))

    def test_live_space_deadline_rechecked_independently(self):
        first, second = self.packets(2)
        packets = []
        for original in (first, second):
            meta = copy.deepcopy(original.meta)
            meta['source']['kind'] = 'realsense_live'
            packets.append(FramePacket(meta, original.rgb_bgr, original.depth_z16))
        now = [packets[0].meta['timestamps']['depth_ms']]
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     mode='live', verify_live_clock=lambda packet, value: True,
                                     live_now_source_ms=lambda: now[0])
        runtime.handle_packet(packets[0], evaluation_source_ms=now[0])
        now[0] = packets[1].meta['timestamps']['depth_ms']
        runtime._production_spatial = lambda *args: {
            'schema': 'spatial-check-result.v2', 'verdict': '通过候选',
            'reason': 'synthetic_expiry_test', 'movement_permission': False,
            'evaluation_monotonic_s': 10.0,
            'path_evidence_valid_until_monotonic_s': 10.5}
        row = runtime.handle_packet(packets[1], evaluation_source_ms=now[0],
                                    spatial_context={'current_monotonic_s': lambda: 10.5})
        self.assertEqual(row['pose']['tracking'], 'tracking')
        self.assertTrue(row['pose_valid'])
        self.assertIsNone(row['spatial_result'])
        self.assertFalse(any(item['type'] == 'spatial' for item in row['dashboard_events']))

    def test_owner_file_producer_and_wrong_capture(self):
        first, second = [packet for _, packet in zip(range(2), from_scene_capture(CAPTURE))]
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd')
        self.assertEqual(runtime.handle_packet(first)['pose']['tracking'], 'initializing')
        self.assertEqual(runtime.handle_packet(second)['kind'], 'frame')
        wrong = IntegrationRuntime(source_capture='other-capture', stream_id='d435i-rgbd')
        self.assertIn('采集', wrong.handle_packet(first)['reason'])
        wrong_session = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                           expected_session_id='other-session')
        self.assertIn('session', wrong_session.handle_packet(first)['reason'])

    def test_task_deadline_expires_before_pose(self):
        first, second = self.packets(2)
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd', fixture_mode=True)
        pose = runtime.handle_packet(first)['pose']
        deadline = second.meta['timestamps']['depth_ms'] + 150
        vector = [1, 0, 0]
        event = {'event_type': 'task_reference_declared', 'vector_source': 'explicit_initial_task_reference',
                 'source_category': 'existing_task_initialization_reference', 'is_explicit': True,
                 'evidence_mode': 'synthetic_state', 'event_id': 'deadline-fixture',
                 'source_evidence_id': 'test-only', 'vector_anchor': vector,
                 'valid_until_ms': deadline, **{key: pose[key] for key in IDENTITY}}
        self.assertTrue(runtime.declare_task_reference(vector, event)['accepted'])
        current = runtime.handle_packet(second)
        self.assertEqual(current['task_direction']['task_status'], 'development_declared')
        self.assertIsNone(current['task_direction']['body_forward_anchor'])
        before = runtime.tick(deadline - 1)
        self.assertTrue(before['pose_valid'])
        self.assertEqual(runtime.last_task['task_status'], 'development_declared')
        exactly = runtime.tick(deadline)
        self.assertTrue(exactly['pose_valid'])
        self.assertEqual(exactly['task_direction']['task_status'], 'unknown')
        self.assertIsNone(exactly['task_direction']['task_direction'])
        self.assertEqual(exactly['task_direction']['reason'], 'task_reference_expired_no_new_frame')
        self.assertTrue(any(event['type'] == 'task' and 'unknown' in event['data']['title']
                            for event in exactly['dashboard_events']))
        after = runtime.tick(deadline + 1)
        self.assertTrue(after['pose_valid'])
        self.assertEqual(runtime.last_task['task_status'], 'unknown')

    def test_user_pause_and_end_do_not_reactivate_old_task(self):
        first, second, third = self.packets(3)
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     fixture_mode=True)
        runtime.handle_packet(first)
        evidence = synthetic_evidence(('STRAIGHT', '通过候选', [[0, 0], [0, 1]],
                                       'fixture', None, None), 1, 100)
        evidence.pop('_fixture_decision', None)
        runtime.handle_control(evidence)
        runtime.handle_control(control_intent('start_guidance', 110, 'task-start'))
        runtime.handle_control(control_intent('pause_guidance', 120, 'task-pause'))
        replayed_start_paused = runtime.handle_control(control_intent('start_guidance', 110, 'task-start'))
        self.assertTrue(any(item['type'] == 'control.result' and item['data']['accepted']
                            for item in replayed_start_paused['responses']))
        self.assertEqual(replayed_start_paused['dashboard_events'], [])
        paused_frame = runtime.handle_packet(second)
        self.assertEqual(runtime.user_task_state, 'paused')
        self.assertEqual(paused_frame['dashboard_events'], [])
        self.assertFalse(paused_frame['pose_valid'])
        self.assertEqual(runtime.tick(second.meta['timestamps']['depth_ms'] + 1)['dashboard_events'], [])
        runtime.handle_control(control_intent('end_guidance', 130, 'task-end'))
        replayed_start_ended = runtime.handle_control(control_intent('start_guidance', 110, 'task-start'))
        self.assertTrue(any(item['type'] == 'control.result' and item['data']['accepted']
                            for item in replayed_start_ended['responses']))
        self.assertEqual(replayed_start_ended['dashboard_events'], [])
        ended_frame = runtime.handle_packet(third)
        self.assertEqual(runtime.user_task_state, 'completed')
        self.assertEqual(ended_frame['kind'], 'ignored_task_completed')
        self.assertEqual(ended_frame['dashboard_events'], [])

    def test_playback_projection_requires_controller_acceptance(self):
        runtime = IntegrationRuntime(source_capture='synthetic-grid', stream_id='synthetic-grid',
                                     fixture_mode=True)
        evidence = synthetic_evidence(('STRAIGHT', '通过候选', [[0, 0], [0, 1]],
                                       'synthetic', None, None), 1, 100)
        evidence.pop('_fixture_decision', None)
        runtime.handle_control(evidence)
        started_output = runtime.handle_control(control_intent('start_guidance', 102, 'playback-start'))
        event = next(item for item in started_output['responses'] if item['type'] == 'guidance.event')
        event_id = event['data']['event_id']

        def playback(state, now, *, producer='test_fixture'):
            return {'schema_version': 'interaction.v0.1', 'type': 'playback.status',
                    'timestamp_mono_ms': now, 'clock_id': 'synthetic-grid-clock',
                    'evidence_mode': 'synthetic',
                    'producer': {'role': producer, 'instance_id': 'fixture-output'},
                    'data': {'source_event_id': event_id, 'source_request_id': None,
                             'utterance_id': 'fixture-u1', 'segment_index': 0,
                             'generation': None, 'priority': 'navigation', 'state': state,
                             'occurred_mono_ms': now,
                             'start_basis': 'device_write' if state == 'started' else None,
                             'reason_code': None}}

        start = runtime.handle_control(playback('started', 103))
        self.assertEqual(start['dashboard_events'][0]['data']['state'], 'started')
        self.assertEqual(start['dashboard_events'][0]['data']['evidenceMode'], 'synthetic')
        complete = runtime.handle_control(playback('completed', 104))
        self.assertEqual(complete['dashboard_events'][0]['data']['state'], 'completed')
        self.assertEqual(runtime.handle_control(playback('completed', 105))['dashboard_events'], [])
        with self.assertRaises(ValueError):
            runtime.handle_control(playback('started', 106, producer='other'))
        pause = runtime.handle_control(control_intent('pause_guidance', 110, 'playback-pause'))
        cancel = next(item for item in pause['responses'] if item['type'] == 'output.cancel')
        self.assertTrue(any(item['data']['state'] == 'cancel_requested'
                            for item in pause['dashboard_events']))
        ack = {'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
               'timestamp_mono_ms': 111, 'clock_id': 'synthetic-grid-clock',
               'evidence_mode': 'synthetic', 'status': 'ok',
               'request_id': cancel['request_id'], 'reply_to': cancel['message_id'],
               'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
               'data': {'target_event_id': event_id, 'device_stopped': True,
                        'queue_cleared': True, 'background_compute_exited': False}}
        accepted = runtime.handle_control(ack)
        self.assertTrue(any(item['data']['state'] == 'cancelled' for item in accepted['dashboard_events']))
        self.assertEqual(runtime.handle_control(ack)['dashboard_events'], [])
        self.assertEqual(runtime.handle_control(playback('started', 112))['dashboard_events'], [])


if __name__ == '__main__':
    unittest.main()

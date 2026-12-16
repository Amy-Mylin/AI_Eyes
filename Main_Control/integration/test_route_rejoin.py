"""保留原任务的绕障回接边界；所有几何/方向/许可明确为合成控制。"""

import copy
import unittest

from route_rejoin import RouteTask
from replay_route_rejoin import synthetic_location, synthetic_receipts, synthetic_route, synthetic_sequence


class RouteRejoinTests(unittest.TestCase):
    def task(self):
        task = RouteTask(synthetic_route(), task_id='original-task', destination='原目的地')
        loc = synthetic_location(task, 0, z=.02)
        task.consume_location(loc, **synthetic_receipts(task, loc))
        loc = synthetic_location(task, 1)
        task.consume_location(loc, **synthetic_receipts(task, loc))
        return task

    def test_complete_state_sequence_preserves_destination_and_segment(self):
        rows = synthetic_sequence()['rows']
        self.assertEqual(rows[2]['task']['phase'], 'blocked')
        self.assertTrue(rows[3]['task']['actionable'])
        self.assertEqual(rows[9]['task']['phase'], 'on_route')
        self.assertFalse(rows[-1]['accepted'])

    def test_each_body_and_space_binding_rejects_old_or_foreign_evidence(self):
        bad = {'frame_id': 'old', 'session_id': 'other', 'stream_id': 'other', 'run_id': 'other',
               'source_capture': 'other', 'clock': 'other', 'route_reference_epoch': 999,
               'route_id': 'other', 'route_revision': 'other', 'route_anchor_id': 'other',
               'route_coordinate_frame': 'other', 'valid_until_ms': 1200}
        for kind in ('body_evidence', 'spatial'):
            for field, value in bad.items():
                with self.subTest(kind=kind, field=field):
                    task = self.task()
                    loc = synthetic_location(task, 2, x=.6)
                    receipts = synthetic_receipts(task, loc, reconnect=True)
                    receipts[kind][field] = value
                    result = task.consume_location(loc, **receipts)
                    self.assertFalse(result['task']['actionable'])
                    self.assertEqual(result['task']['current_segment_index'], 1)

    def test_reconnect_requires_current_request_and_exact_straight_geometry(self):
        bad = {'reconnect_request_id': 'previous-request', 'target_segment_index': 3,
               'target_route_position': [.001, 0, 1.25], 'from_route_position': [.601, 0, 1.25],
               'connection_direction_route': [-1, 0, .001], 'reconnect_path_valid': False,
               'connected_passage_valid': False, 'movement_permission': False}
        for field, value in bad.items():
            with self.subTest(field=field):
                task = self.task()
                loc = synthetic_location(task, 2, x=.6)
                receipts = synthetic_receipts(task, loc, reconnect=True)
                receipts['spatial'][field] = value
                self.assertFalse(task.consume_location(loc, **receipts)['task']['actionable'])

    def test_same_frame_preview_does_not_consume_location(self):
        task = self.task()
        loc = synthetic_location(task, 2, x=.6)
        before = task.snapshot()
        request = task.pipeline.route.reconnect_request(loc)
        self.assertEqual(before, task.snapshot())
        self.assertEqual(request, task.pipeline.route.reconnect_request(loc))
        receipts = synthetic_receipts(task, loc, reconnect=True)
        result = task.consume_location(loc, **receipts)
        self.assertEqual(result['task']['phase'], 'reconnecting')
        self.assertTrue(result['task']['actionable'])
        self.assertFalse(task.consume_location(loc, **receipts)['task']['actionable'])

    def test_old_request_cannot_be_relabelled_to_new_frame(self):
        task = self.task()
        old = synthetic_location(task, 2, x=.6)
        old_receipts = synthetic_receipts(task, old, reconnect=True)
        new = synthetic_location(task, 3, x=.6)
        receipts = synthetic_receipts(task, new, reconnect=True)
        receipts['spatial']['reconnect_request_id'] = old_receipts['spatial']['reconnect_request_id']
        result = task.consume_location(new, **receipts)
        self.assertFalse(result['task']['actionable'])
        self.assertEqual(result['navigation']['reason'], 'reconnect_requires_matching_path_check')

    def test_lost_pose_and_body_mismatch_revoke_reconnect(self):
        for kind in ('lost', 'expired_location', 'body_mismatch'):
            with self.subTest(kind=kind):
                task = self.task()
                loc = synthetic_location(task, 2, x=.6)
                task.consume_location(loc, **synthetic_receipts(task, loc, reconnect=True))
                loc = synthetic_location(task, 3, x=.6, lost=kind == 'lost')
                receipts = synthetic_receipts(task, loc, reconnect=True)
                if kind == 'expired_location':
                    loc['valid_until_ms'] = loc['rgb_timestamp_ms']
                if kind == 'body_mismatch':
                    receipts['body_forward_route'] = [0, 0, 1]
                result = task.consume_location(loc, **receipts)
                self.assertFalse(result['task']['actionable'])
                self.assertTrue(result['task']['revoke_previous'])

    def test_deviated_shortcut_cannot_skip_segments(self):
        task = self.task()
        loc = synthetic_location(task, 2, x=.6, z=3.5)
        self.assertIsNone(task.pipeline.route.reconnect_request(loc))
        result = task.consume_location(loc, **synthetic_receipts(task, loc, reconnect=True))
        self.assertEqual(result['navigation']['reason'], 'progress_reconfirmation_required')
        self.assertFalse(result['task']['actionable'])
        self.assertEqual(result['task']['current_segment_index'], 1)

    def test_pause_keeps_progress_but_resume_requires_post_resume_frame(self):
        task = self.task()
        self.assertTrue(task.control('pause', now_ms=1110)['accepted'])
        loc = synthetic_location(task, 2)
        self.assertEqual(task.consume_location(loc, **synthetic_receipts(task, loc))['task']['phase'], 'paused')
        self.assertTrue(task.control('resume', now_ms=1210)['accepted'])
        self.assertFalse(task.snapshot()['actionable'])
        self.assertFalse(task.consume_location(loc, **synthetic_receipts(task, loc))['task']['actionable'])
        fresh = synthetic_location(task, 3)
        self.assertTrue(task.consume_location(fresh, **synthetic_receipts(task, fresh))['task']['actionable'])
        self.assertEqual(task.snapshot()['current_segment_index'], 1)

    def test_end_is_terminal_for_frames_ticks_and_resume(self):
        task = self.task()
        self.assertTrue(task.control('end', now_ms=1110)['accepted'])
        loc = synthetic_location(task, 2, x=.6)
        self.assertFalse(task.consume_location(loc, **synthetic_receipts(task, loc, reconnect=True))['task']['actionable'])
        self.assertEqual(task.tick(1300)['phase'], 'completed')
        self.assertFalse(task.control('resume', now_ms=1300)['accepted'])
        self.assertFalse(task.control('start', now_ms=1301)['accepted'])

    def test_earliest_receipt_deadline_expires_exclusively(self):
        task = self.task()
        self.assertTrue(task.tick(1179)['actionable'])
        self.assertFalse(task.tick(1180)['actionable'])
        self.assertIsNone(task.snapshot()['pending_reconnect'])

    def test_pending_request_without_receipts_expires_with_original_location(self):
        task = self.task()
        loc = synthetic_location(task, 2, x=.6)
        result = task.consume_location(loc)
        self.assertFalse(result['task']['actionable'])
        self.assertEqual(result['task']['pending_reconnect_valid_until_ms'], 1900)
        self.assertIsNotNone(task.tick(1899)['pending_reconnect'])
        self.assertIsNone(task.tick(1900)['pending_reconnect'])
        self.assertIsNone(task.tick(100000)['pending_reconnect'])
        self.assertIsNone(task.snapshot()['pending_reconnect_valid_until_ms'])

    def test_pending_request_uses_earliest_supplied_receipt_deadline(self):
        task = self.task()
        loc = synthetic_location(task, 2, x=.6)
        receipts = synthetic_receipts(task, loc, connected=False)
        receipts['body_evidence']['valid_until_ms'] = 1210
        result = task.consume_location(loc, **receipts)
        self.assertEqual(result['task']['pending_reconnect']['valid_until_ms'], 1210)
        self.assertFalse(result['task']['actionable'])
        self.assertIsNotNone(task.tick(1209)['pending_reconnect'])
        self.assertIsNone(task.tick(1210)['pending_reconnect'])

    def test_empty_or_missing_location_identity_rejects_matching_receipts(self):
        for field in ('source_capture', 'run_id', 'session_id', 'stream_id', 'frame_id'):
            for bad in ('', ' ', None, 'missing'):
                with self.subTest(field=field, bad=bad):
                    task = self.task()
                    loc = synthetic_location(task, 2, x=.6)
                    receipts = synthetic_receipts(task, loc, reconnect=True)
                    if bad == 'missing':
                        loc.pop(field)
                    else:
                        loc[field] = bad
                    for name in ('body_evidence', 'spatial'):
                        receipts[name][field] = loc.get(field)
                    result = task.consume_location(loc, **receipts)
                    self.assertEqual(result['navigation']['reason'], 'invalid_source_identity')
                    self.assertIsNone(result['task']['pending_reconnect'])
                    self.assertFalse(result['task']['actionable'])

    def test_invalid_clock_and_vector_revoke_without_changing_task(self):
        task = self.task()
        self.assertFalse(task.tick(1150, clock='timestamp_domain.hardware_clock')['actionable'])
        loc = synthetic_location(task, 2, x=.6)
        receipts = synthetic_receipts(task, loc, reconnect=True)
        receipts['body_forward_route'] = [float('nan'), 0, 1]
        self.assertFalse(task.consume_location(loc, **receipts)['task']['actionable'])
        self.assertEqual(task.snapshot()['destination'], '原目的地')

    def test_route_and_location_cannot_change_the_destination(self):
        route = synthetic_route()
        task = RouteTask(route, task_id='t', destination='d')
        route['route_id'] = 'changed-outside'
        self.assertEqual(task.snapshot()['route_id'], 'synthetic-rejoin')
        loc = synthetic_location(task, 0, z=.02)
        loc['destination'] = 'other'
        receipts = synthetic_receipts(task, loc)
        result = task.consume_location(loc, **receipts)
        result['task']['destination'] = 'changed-copy'
        self.assertEqual(task.snapshot()['destination'], 'd')

    def test_navigator_itself_uses_body_or_spatial_earliest_deadline(self):
        for first in ('body_evidence', 'spatial'):
            with self.subTest(first=first):
                task = self.task()
                loc = synthetic_location(task, 2, x=.6)
                receipts = synthetic_receipts(task, loc, reconnect=True)
                receipts[first]['valid_until_ms'] = 1210
                result = task.consume_location(loc, **receipts)
                self.assertEqual(result['navigation']['valid_until_ms'], 1210)
                self.assertIsNone(task.pipeline.route.invalidate(1209))
                self.assertTrue(task.pipeline.route.invalidate(1210)['revoke_previous'])

    def test_file_frame_calls_receipt_provider_then_single_commit(self):
        from replay_route_rejoin import ROUTE, CAPTURE, load_route, load_capture_frame
        task = RouteTask(load_route(ROUTE), task_id='file-provider-refusal', destination='开发末端')
        frame = load_capture_frame(CAPTURE, 76)
        navigator = task.pipeline.route
        original = navigator.step
        commits, previews = [], []
        def step(*args, **kwargs):
            commits.append(args[0]['frame_id'])
            return original(*args, **kwargs)
        navigator.step = step
        def provider(located, request):
            self.assertFalse(commits)
            self.assertEqual(located['route_location']['route_status'], 'localized')
            previews.append(located['route_location']['frame_id'])
            return {'body_forward_route': None, 'body_evidence': None,
                    'spatial': {'schema': 'spatial-check-result.v2', 'movement_permission': False}}
        result = task.process_frame(frame, receipt_provider=provider)
        self.assertEqual(previews, [frame.frame_id])
        self.assertEqual(commits, [frame.frame_id])
        self.assertFalse(result['task']['actionable'])

    def test_runtime_consumes_same_destination_task_and_control_lifecycle(self):
        import itertools
        from runtime import IntegrationRuntime
        from input import SceneCaptureReplay
        from replay_synthetic_control import synthetic_evidence, control_intent
        from replay_route_rejoin import CAPTURE, ROUTE, load_route
        packets = list(itertools.islice(SceneCaptureReplay(CAPTURE), 76, 80))
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                     route=load_route(ROUTE), route_destination='保留的原终点', fixture_mode=True)
        first = runtime.handle_packet(packets[0])
        self.assertIs(runtime.pipeline.route, runtime.route_task.pipeline.route)
        self.assertEqual(runtime.route_task.last_time, first['route_location']['rgb_timestamp_ms'])
        evidence = synthetic_evidence(('STRAIGHT', '通过候选', [[0, 0], [0, 1]], 'fixture', None, None), 1, 100)
        evidence.pop('_fixture_decision', None)
        runtime.handle_control(evidence)
        runtime.handle_control(control_intent('start_guidance', 110, 'route-start'))
        paused = runtime.handle_control(control_intent('pause_guidance', 120, 'route-pause'))
        self.assertEqual(paused['route_task']['phase'], 'paused')
        self.assertFalse(runtime.handle_packet(packets[1])['route_task']['actionable'])
        fresh = synthetic_evidence(('STRAIGHT', '通过候选', [[0, 0], [0, 1]], 'fixture', None, None), 2, 140)
        fresh.pop('_fixture_decision', None)
        runtime.handle_control(fresh)
        resumed = runtime.handle_control(control_intent('resume_guidance', 150, 'route-resume'))
        self.assertEqual(resumed['route_task']['phase'], 'paused')
        cancel = next(item for item in paused['responses'] if item['type'] == 'output.cancel')
        runtime.handle_control({'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
                                'timestamp_mono_ms': 151, 'clock_id': 'synthetic-grid-clock',
                                'evidence_mode': 'synthetic', 'status': 'ok',
                                'request_id': cancel['request_id'], 'reply_to': cancel['message_id'],
                                'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
                                'data': {'target_event_id': cancel['data']['target_event_id'],
                                         'device_stopped': True, 'queue_cleared': True,
                                         'background_compute_exited': False}})
        resumed = runtime.handle_control(control_intent('resume_guidance', 152, 'route-resume-after-ack'))
        self.assertEqual(resumed['route_task']['phase'], 'awaiting_evidence')
        current = runtime.handle_packet(packets[2])
        self.assertEqual(current['route_task']['destination'], '保留的原终点')
        self.assertFalse(current['route_task']['actionable'])
        ended = runtime.handle_control(control_intent('end_guidance', 160, 'route-end'))
        self.assertEqual(ended['route_task']['phase'], 'completed')
        self.assertEqual(runtime.handle_packet(packets[3])['kind'], 'ignored_task_completed')

    def live_runtime(self, *, fixture_mode=False):
        import itertools
        from runtime import IntegrationRuntime
        from input import SceneCaptureReplay, FramePacket
        from replay_route_rejoin import CAPTURE, ROUTE, load_route
        packets = []
        for packet in itertools.islice(SceneCaptureReplay(CAPTURE), 76, 80):
            meta = copy.deepcopy(packet.meta)
            meta['source']['kind'] = 'realsense_live'
            packets.append(FramePacket(meta, packet.rgb_bgr, packet.depth_z16))
        now, trusted = [packets[0].meta['timestamps']['depth_ms']], [True]
        runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd', mode='live',
                                     route=load_route(ROUTE), fixture_mode=fixture_mode,
                                     live_now_source_ms=lambda: now[0],
                                     verify_live_clock=lambda packet, value: trusted[0])
        runtime.handle_packet(packets[0], evaluation_source_ms=now[0])
        resume_time = (max(packets[1].meta['timestamps'][key] for key in ('rgb_ms', 'depth_ms'))
                       + min(packets[2].meta['timestamps'][key] for key in ('rgb_ms', 'depth_ms'))) / 2
        return runtime, packets, now, trusted, resume_time

    def test_formal_live_resume_uses_verified_source_clock_and_refuses_queued_frame(self):
        from replay_synthetic_control import synthetic_evidence, control_intent
        runtime, packets, now, trusted, resume_time = self.live_runtime(fixture_mode=True)
        control_origin = int(now[0]) + 10000  # 独立合成控制时钟，故意与相机来源时钟错开。
        runtime.handle_control({'type': 'guidance.connection', 'timestamp_mono_ms': control_origin + 99,
                                'data': {'connected': True}})
        def evidence(sequence, at):
            item = synthetic_evidence(('STRAIGHT', '通过候选', [[0, 0], [0, 1]], 'fixture', None, None),
                                      sequence, control_origin + at)
            item.pop('_fixture_decision', None)
            runtime.handle_control(item)
        evidence(1, 100)
        runtime.handle_control(control_intent('start_guidance', control_origin + 110, 'live-route-start'))
        paused = runtime.handle_control(control_intent('pause_guidance', control_origin + 120, 'live-route-pause'))
        cancel = next(item for item in paused['responses'] if item['type'] == 'output.cancel')
        runtime.handle_control({'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
                                'timestamp_mono_ms': control_origin + 121, 'clock_id': 'synthetic-grid-clock',
                                'evidence_mode': 'synthetic', 'status': 'ok',
                                'request_id': cancel['request_id'], 'reply_to': cancel['message_id'],
                                'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
                                'data': {'target_event_id': cancel['data']['target_event_id'],
                                         'device_stopped': True, 'queue_cleared': True,
                                         'background_compute_exited': False}})
        evidence(2, 140)
        now[0] = resume_time
        resumed = runtime.handle_control(control_intent('resume_guidance', control_origin + 150, 'live-route-resume'))
        self.assertEqual(resumed['route_task']['phase'], 'awaiting_evidence')
        self.assertEqual(runtime.route_task.resume_after_ms, resume_time)
        self.assertNotEqual(runtime.route_task.resume_after_ms, control_origin + 150)
        queued = runtime.handle_packet(packets[1], evaluation_source_ms=now[0])
        self.assertEqual(queued['reason'], 'pre_resume_capture_queued')
        self.assertFalse(queued['route_task']['actionable'])
        now[0] = packets[2].meta['timestamps']['depth_ms']
        fresh = runtime.handle_packet(packets[2], evaluation_source_ms=now[0])
        self.assertEqual(fresh['kind'], 'frame')
        self.assertFalse(fresh['route_task']['actionable'])

    def test_unverified_live_resume_waits_for_reliable_boundary_then_new_capture(self):
        for failure in ('clock_verifier', 'different_domain'):
            with self.subTest(failure=failure):
                runtime, packets, now, trusted, resume_time = self.live_runtime()
                runtime.pause_source()
                now[0] = resume_time
                if failure == 'clock_verifier':
                    trusted[0] = False
                else:
                    from input import FramePacket
                    meta = copy.deepcopy(runtime.last_clock_packet.meta)
                    meta['timestamps']['depth_clock'] = 'timestamp_domain.hardware_clock'
                    runtime.last_clock_packet = FramePacket(meta, None, None)
                runtime.resume_source()
                self.assertTrue(runtime.route_resume_clock_pending)
                self.assertFalse(runtime.route_task.snapshot()['actionable'])
                trusted[0] = True
                first_reliable = runtime.handle_packet(packets[1], evaluation_source_ms=now[0])
                self.assertEqual(first_reliable['reason'], 'resume_boundary_established_requires_new_frame')
                self.assertFalse(first_reliable['route_task']['actionable'])
                self.assertEqual(runtime.route_task.resume_after_ms, resume_time)
                now[0] = packets[2].meta['timestamps']['depth_ms']
                fresh = runtime.handle_packet(packets[2], evaluation_source_ms=now[0])
                self.assertEqual(fresh['kind'], 'frame')


if __name__ == '__main__':
    unittest.main()

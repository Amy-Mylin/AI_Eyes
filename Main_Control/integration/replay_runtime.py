"""同一公共入口的真实子集、源失效与独立合成控制回放。"""

import argparse
from collections import Counter
import copy
import hashlib
import itertools
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control/sensor_input'))
from input import SceneCaptureReplay, SharedInput  # noqa: E402
from producer import from_scene_capture  # noqa: E402
from runtime import IntegrationRuntime  # noqa: E402
from replay_synthetic_control import control_intent, synthetic_evidence  # noqa: E402
from navigation import load_route  # noqa: E402
from task_direction import IDENTITY  # noqa: E402


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def source_hashes(capture, route, fixture):
    paths = {
        'runtime': Path(__file__).with_name('runtime.py'),
        'replay_runtime': Path(__file__),
        'replay_clock': Path(__file__).with_name('replay_clock.py'),
        'sensor_input': ROOT / 'Main_Control/sensor_input/input.py',
        'sensor_producer': ROOT / 'Main_Control/sensor_input/producer.py',
        'route_navigation': ROOT / 'Main_Control/route_navigation/navigation.py',
        'task_direction': ROOT / 'Main_Control/route_navigation/task_direction.py',
        'spatial_check': ROOT / 'Main_Control/spatial_check/check.py',
        'guidance_control': ROOT / 'Main_Control/guidance_control/control.py',
        'visualization_projection': ROOT / 'AI_Visualization/View_Code/adapters/integration_projection.py',
        'capture_manifest': Path(capture) / 'capture.json',
        'route_package': Path(route), 'fixture_decisions': Path(fixture),
    }
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def real_subset(capture, route, limit):
    source = SceneCaptureReplay(capture)
    available = len(source.manifest['samples'])
    if not 2 <= limit <= available:
        raise ValueError('子集长度需在原采集范围内')
    runtime = IntegrationRuntime(source_capture=source.folder.name, stream_id='d435i-rgbd',
                                 route=route, task_id='runtime-real-review',
                                 expected_session_id=source.session_id)
    rows = []
    def consume(packet):
        row = runtime.handle_packet(packet)
        if row['kind'] == 'frame':
            source_meta = packet.meta['source']
            row['dashboard_frame'] = {
                'taskId': runtime.task_id, 'frameId': row['frame_id'],
                'imagePath': source_meta.get('rgb_path'), 'sourceRunId': row['run_id'],
                'sourceSessionId': row['session_id'], 'sourceStreamId': row['stream_id'],
                'sourcePtsS': packet.meta['timestamps']['rgb_ms'] / 1000,
                'sourceClock': packet.meta['timestamps']['rgb_clock']}
        rows.append(row)
        if packet.meta['sequence'] == limit - 1:
            rows.append(runtime.tick(packet.meta['timestamps']['depth_ms'] + 701))
    def status_callback(status):
        end_state = 'eof' if limit == available else 'subset_end'
        rows.append(runtime.handle_source_status({'state': end_state, 'source_state': status['state']}))
    shared = SharedInput(itertools.islice(source, limit))
    shared.subscribe(consume)
    shared.subscribe_status(status_callback)
    shared.run()
    frames = [item for item in rows if item['kind'] == 'frame']
    tracking = Counter(item['pose']['tracking'] for item in frames)
    routes = [item for item in frames if item['route_location'] is not None]
    return rows, {'source_session': runtime.session_id, 'requested_frames': limit,
                  'processed_frames': len(frames), 'pose_states': dict(tracking),
                  'route_queries': len(routes),
                  'route_localized': sum(item['route_location']['route_status'] == 'localized' for item in routes),
                  'route_actionable': sum(bool(item['navigation']['actionable']) for item in routes),
                  'source_end': rows[-1]['reason'], 'tick_revoked': not rows[-2]['pose_valid']}


def pause_subset(capture, length=12):
    source = SceneCaptureReplay(capture)
    runtime = IntegrationRuntime(source_capture=source.folder.name, stream_id='d435i-rgbd',
                                 task_id='runtime-pause-review', expected_session_id=source.session_id)
    rows = []
    def consume(packet):
        if packet.meta['sequence'] == 4:
            rows.append(runtime.resume_source())
        rows.append(runtime.handle_packet(packet))
        if packet.meta['sequence'] == 3:
            rows.append(runtime.pause_source())
    shared = SharedInput(itertools.islice(source, length))
    shared.subscribe(consume)
    shared.subscribe_status(lambda status: rows.append(runtime.handle_source_status({'state': 'subset_end'})))
    shared.run()
    frames = [item for item in rows if item['kind'] == 'frame']
    return rows, {'frames': len(frames), 'pause_revoked': any(item['kind'] == 'revocation' and item['reason'] == 'source_paused' for item in rows),
                  'fresh_after_resume': any(item['frame_id'] == 'f00004' and item['pose']['tracking'] == 'initializing' for item in frames),
                  'ended': rows[-1]['reason'] == 'subset_end'}


def direction_fixture(capture):
    source = SceneCaptureReplay(capture)
    packets = [packet for _, packet in zip(range(2), source)]
    runtime = IntegrationRuntime(source_capture=source.folder.name, stream_id='d435i-rgbd',
                                 task_id='runtime-direction-fixture', fixture_mode=True,
                                 expected_session_id=source.session_id)
    first = runtime.handle_packet(packets[0])
    pose = first['pose']
    vector = [1, 0, 0]
    event = {'event_type': 'task_reference_declared',
             'vector_source': 'explicit_initial_task_reference',
             'source_category': 'existing_task_initialization_reference',
             'is_explicit': True, 'evidence_mode': 'synthetic_state',
             'event_id': 'fixture-task-reference-1',
             'source_evidence_id': 'fixture-integration-only',
             'vector_anchor': vector,
             'valid_until_ms': pose['rgb_timestamp_ms'] + 2000,
             **{key: pose[key] for key in IDENTITY}}
    accepted = runtime.declare_task_reference(vector, event)
    second = runtime.handle_packet(packets[1])
    same_epoch = second['task_direction']
    changed = copy.deepcopy(second['pose'])
    changed['frame_id'] = 'fixture-new-epoch'
    changed['reference_epoch'] += 1
    changed['rgb_timestamp_ms'] += 1
    changed['valid_until_ms'] += 1
    changed_epoch = runtime.task_direction.observe(changed, now_ms=changed['rgb_timestamp_ms'])
    if (not accepted['accepted'] or same_epoch['task_direction'] != vector
            or same_epoch['body_forward_anchor'] is not None
            or changed_epoch['task_direction'] is not None
            or changed_epoch['reason'] != 'source_or_epoch_changed_reference_revoked'):
        raise AssertionError('显式任务参考保留/epoch撤销失败')
    return {'schema': 'integration-direction-fixture.v1',
            'evidence': 'synthetic_initial_declaration_on_real_recorded_pose',
            'source_session': first['session_id'], 'source_frame_ids': [first['frame_id'], second['frame_id']],
            'declared': accepted, 'same_epoch': same_epoch, 'changed_epoch': changed_epoch,
            'body_direction_observed': False,
            'limits': '声明和epoch变化为夹具注入；原真实记录无用户任务确认'}


def owner_file_smoke(capture):
    source = from_scene_capture(capture)
    runtime = IntegrationRuntime(source_capture=source.run_id, stream_id='d435i-rgbd',
                                 task_id='runtime-owner-file-review',
                                 expected_session_id=source.session_id)
    rows = []
    shared = SharedInput(itertools.islice(source, 3))
    shared.subscribe(lambda packet: rows.append(runtime.handle_packet(packet)))
    shared.subscribe_status(lambda status: rows.append(runtime.handle_source_status({'state': 'subset_end'})))
    shared.run()
    frames = [row for row in rows if row['kind'] == 'frame']
    if len(frames) != 3 or frames[0]['pose']['tracking'] != 'initializing' or rows[-1]['kind'] != 'revocation':
        raise AssertionError('现役 owner_file 生产者未进入共同入口')
    return rows, {'source_kind': 'owner_file', 'frames': len(frames),
                  'pose_states': dict(Counter(row['pose']['tracking'] for row in frames)),
                  'source_session': source.session_id, 'subset_revoked': True}


def fixture_control(decisions_path):
    source = json.loads(Path(decisions_path).read_text(encoding='utf-8'))
    if source.get('evidence') != 'synthetic_grid_decision_and_scheduler_only':
        raise ValueError('仅接独立合成网格fixture')
    decisions = source['decisions']
    runtime = IntegrationRuntime(source_capture='synthetic-grid', stream_id='synthetic-grid',
                                 task_id='runtime-grid-fixture', fixture_mode=True)
    rows = []
    def send(message, stage):
        output = runtime.handle_control(message)
        rows.append({'stage': stage, **output})
        return output['responses']
    def evidence(index, now, stage):
        item = decisions[index]
        decision = (item['action'], item['verdict'], item['path'], item['reason'], None, None)
        message = synthetic_evidence(decision, index + 1, now)
        message.pop('_fixture_decision', None)
        return send(message, stage)
    def ack(cancels, now, stage):
        for cancel in cancels:
            if cancel['type'] != 'output.cancel':
                continue
            send({'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
                  'timestamp_mono_ms': now, 'request_id': cancel['request_id'],
                  'reply_to': cancel['message_id'], 'clock_id': 'synthetic-grid-clock',
                  'evidence_mode': 'synthetic', 'status': 'ok',
                  'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
                  'data': {'target_event_id': cancel['data']['target_event_id'],
                           'device_stopped': True, 'queue_cleared': True,
                           'background_compute_exited': False}}, stage)
    evidence(0, 100, 'straight')
    send(control_intent('start_guidance', 102, 'runtime-start'), 'start')
    paused = send(control_intent('pause_guidance', 110, 'runtime-pause'), 'pause')
    ack(paused, 111, 'synthetic_cancel_ack')
    send(control_intent('resume_guidance', 115, 'runtime-resume-stale'), 'resume_without_fresh')
    evidence(3, 160, 'fresh_grid')
    send(control_intent('resume_guidance', 170, 'runtime-resume-fresh'), 'resume_with_fresh')
    ended = send(control_intent('end_guidance', 180, 'runtime-end'), 'end')
    ack(ended, 181, 'synthetic_end_ack')
    stale = decisions[4]
    late_message = synthetic_evidence((stale['action'], stale['verdict'], stale['path'],
                                       stale['reason'], None, None), 5, 170)
    late_message.pop('_fixture_decision', None)
    late_message['timestamp_mono_ms'] = 190
    send(late_message, 'late_evidence_after_end')
    send({'type': 'guidance.tick', 'timestamp_mono_ms': 190}, 'late_tick')
    confirmations = [item for row in rows for item in row['responses']
                     if item['type'] == 'guidance.event' and item['data']['text'] == '已暂停']
    results = {row['stage']: [x for x in row['responses'] if x['type'] == 'control.result'] for row in rows}
    return rows, {'mode': runtime.guidance.mode, 'pause_confirmation_count': len(confirmations),
                  'stale_resume_rejected': not results['resume_without_fresh'][0]['data']['accepted'],
                  'fresh_resume_accepted': results['resume_with_fresh'][0]['data']['accepted'],
                  'late_guidance_count': sum(x['type'] == 'guidance.event'
                                             for row in rows[-2:] for x in row['responses']),
                  'evidence': 'synthetic_grid_fixture_no_real_playback'}


def retry_fixture(decisions_path):
    source = json.loads(Path(decisions_path).read_text(encoding='utf-8'))
    item = source['decisions'][0]
    decision = (item['action'], item['verdict'], item['path'], item['reason'], None, None)
    runtime = IntegrationRuntime(source_capture='synthetic-grid-retry', stream_id='synthetic-grid',
                                 task_id='runtime-grid-fixture', fixture_mode=True)
    runtime.guidance.instance_id = 'integration-runtime-retry'
    rows = []
    def send(message, stage):
        output = runtime.handle_control(message)
        rows.append({'stage': stage, **output})
        return output['responses']
    def evidence(number, now):
        message = synthetic_evidence(decision, number, now)
        message.pop('_fixture_decision', None)
        return send(message, f'fresh-{number}')
    evidence(1, 100)
    started = send(control_intent('start_guidance', 110, 'retry-start'), 'start')
    first = next(item for item in started if item['type'] == 'guidance.event')
    send({'schema_version': 'interaction.v0.1', 'type': 'playback.status',
          'timestamp_mono_ms': 120, 'clock_id': 'synthetic-grid-clock',
          'evidence_mode': 'synthetic',
          'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
          'data': {'source_event_id': first['data']['event_id'], 'source_request_id': None,
                   'utterance_id': 'retry-u1', 'segment_index': 0, 'generation': None,
                   'priority': 'navigation', 'state': 'started', 'occurred_mono_ms': 120,
                   'start_basis': 'estimated', 'reason_code': None}}, 'fixture-playback-started')
    expired = send({'type': 'guidance.tick', 'timestamp_mono_ms': 400}, 'expired')
    cancel = next(item for item in expired if item['type'] == 'output.cancel')
    send({'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
          'timestamp_mono_ms': 401, 'request_id': cancel['request_id'],
          'reply_to': cancel['message_id'], 'clock_id': 'synthetic-grid-clock',
          'evidence_mode': 'synthetic', 'status': 'ok',
          'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
          'data': {'target_event_id': cancel['data']['target_event_id'],
                   'device_stopped': True, 'queue_cleared': True,
                   'background_compute_exited': False}}, 'fixture-cancel-ack')
    before = evidence(2, 500)
    for pending in [item for item in before if item['type'] == 'output.cancel']:
        send({'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
              'timestamp_mono_ms': 501, 'request_id': pending['request_id'],
              'reply_to': pending['message_id'], 'clock_id': 'synthetic-grid-clock',
              'evidence_mode': 'synthetic', 'status': 'ok',
              'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
              'data': {'target_event_id': pending['data']['target_event_id'],
                       'device_stopped': True, 'queue_cleared': True,
                       'background_compute_exited': False}}, 'fixture-risk-cancel-ack')
    evidence(3, 600)
    retry = evidence(4, 700)
    new_events = [item for item in retry if item['type'] == 'guidance.event'
                  and item['data']['priority'] == 'navigation']
    if (len(new_events) != 1 or new_events[0]['data']['event_id'] == first['data']['event_id']
            or any(item['type'] == 'guidance.event' and item['data']['priority'] == 'navigation'
                   for item in before)):
        raise AssertionError('有界补发未等取消回执、新依据和间隔：' +
                             json.dumps({'new_events': len(new_events),
                                         'before_types': [item['type'] for item in before],
                                         'delivery': runtime.guidance._delivery(first['data']['text'])},
                                        ensure_ascii=False))
    return rows, {'initial_event_id': first['data']['event_id'],
                  'retry_event_id': new_events[0]['data']['event_id'],
                  'retry_attempts': runtime.guidance._delivery(first['data']['text'])['attempts'],
                  'cancel_ack_fixture_only': True,
                  'playback_basis': 'estimated', 'real_audio_evidence': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--route', type=Path, required=True)
    parser.add_argument('--fixture-decisions', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=82)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--fixture-only', action='store_true', help='只重验控制改动，保留真实位姿结果')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    before = source_hashes(args.capture, args.route, args.fixture_decisions)
    if args.fixture_only:
        fixture_rows, fixture = fixture_control(args.fixture_decisions)
        retry_rows, retry = retry_fixture(args.fixture_decisions)
        direction = direction_fixture(args.capture)
        if before != source_hashes(args.capture, args.route, args.fixture_decisions):
            raise RuntimeError('fixture回放期间源码或来源改变')
        write_jsonl(args.out_dir / 'synthetic_control.jsonl', fixture_rows)
        write_jsonl(args.out_dir / 'synthetic_retry.jsonl', retry_rows)
        def display_fixture(group):
            return [{'kind': 'event', 'evidence_mode': 'synthetic_fixture',
                     'stage': row['stage'], 'type': event['type'], 'data': event['data']}
                    for row in group for event in row['dashboard_events']]
        main_display, retry_display = display_fixture(fixture_rows), display_fixture(retry_rows)
        fixture_display = main_display + retry_display
        write_jsonl(args.out_dir / 'dashboard_fixture.jsonl', fixture_display)
        write_jsonl(args.out_dir / 'dashboard_fixture_main.jsonl', main_display)
        write_jsonl(args.out_dir / 'dashboard_fixture_retry.jsonl', retry_display)
        (args.out_dir / 'direction_fixture.json').write_text(
            json.dumps(direction, ensure_ascii=False, indent=2), encoding='utf-8')
        summary_path = args.out_dir / 'summary.json'
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            summary['control_fixture'] = fixture
            summary['retry_fixture'] = retry
            summary['dashboard_payloads']['fixture_rows'] = len(fixture_display)
            summary['fixture_source_sha256'] = {key: before[key] for key in
                ('runtime', 'replay_runtime', 'guidance_control', 'visualization_projection', 'fixture_decisions')}
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(fixture, ensure_ascii=False))
        return
    route = load_route(args.route)
    normal_rows, normal = real_subset(args.capture, route, args.limit)
    pause_rows, pause = pause_subset(args.capture)
    owner_rows, owner = owner_file_smoke(args.capture)
    fixture_rows, fixture = fixture_control(args.fixture_decisions)
    retry_rows, retry = retry_fixture(args.fixture_decisions)
    direction = direction_fixture(args.capture)
    if before != source_hashes(args.capture, args.route, args.fixture_decisions):
        raise RuntimeError('回放期间源码、采集清单、路线或fixture来源改变')
    write_jsonl(args.out_dir / 'real_frames.jsonl', normal_rows)
    write_jsonl(args.out_dir / 'pause_recovery.jsonl', pause_rows)
    write_jsonl(args.out_dir / 'owner_file.jsonl', owner_rows)
    write_jsonl(args.out_dir / 'synthetic_control.jsonl', fixture_rows)
    write_jsonl(args.out_dir / 'synthetic_retry.jsonl', retry_rows)
    first_time = next(item['capture_timestamp_ms'] for item in normal_rows if item['kind'] == 'frame')
    real_display = []
    for row in normal_rows:
        if row.get('dashboard_frame'):
            real_display.append({'kind': 'frame', 'evidence_mode': 'recorded',
                                 'replay_offset_ms': row['capture_timestamp_ms'] - first_time,
                                 'source_timestamp_ms': row['capture_timestamp_ms'],
                                 'source_time_domain': row['capture_time_domain'],
                                 'data': row['dashboard_frame']})
        for event in row.get('dashboard_events', []):
            real_display.append({'kind': 'event', 'evidence_mode': 'recorded',
                                 'replay_offset_ms': (row.get('capture_timestamp_ms')
                                                      or row.get('now_source_ms') or first_time) - first_time,
                                 'source_frame_id': row.get('frame_id'),
                                 'type': event['type'], 'data': event['data']})
    def display_fixture(group):
        return [{'kind': 'event', 'evidence_mode': 'synthetic_fixture',
                 'stage': row['stage'], 'type': event['type'], 'data': event['data']}
                for row in group for event in row['dashboard_events']]
    main_display, retry_display = display_fixture(fixture_rows), display_fixture(retry_rows)
    fixture_display = main_display + retry_display
    write_jsonl(args.out_dir / 'dashboard_real.jsonl', real_display)
    write_jsonl(args.out_dir / 'dashboard_fixture.jsonl', fixture_display)
    write_jsonl(args.out_dir / 'dashboard_fixture_main.jsonl', main_display)
    write_jsonl(args.out_dir / 'dashboard_fixture_retry.jsonl', retry_display)
    (args.out_dir / 'direction_fixture.json').write_text(
        json.dumps(direction, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {'schema': 'integration-common-runtime-replay.v1',
               'real': normal, 'source_pause': pause, 'owner_file': owner,
               'control_fixture': fixture,
               'retry_fixture': retry,
               'direction_fixture': {'declared': direction['declared']['accepted'],
                                     'same_epoch_task_status': direction['same_epoch']['task_status'],
                                     'new_epoch_reason': direction['changed_epoch']['reason'],
                                     'body_direction_observed': False},
               'source_sha256': before,
               'dashboard_payloads': {'real_rows': len(real_display),
                                      'fixture_rows': len(fixture_display),
                                      'contract': 'AI_Visualization integration_projection data; separate sessions'},
               'limits': '真实记录和合成控制分轮；无身体方向、地面、正式空间批准、实际声振'}
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()

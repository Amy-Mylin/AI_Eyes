"""把空间公开 update 结果接到合成引导；只用于有来源的离线真值夹具。"""

import argparse
import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from probe_depth_decision_guidance import validate_pair, replay_times, finite_number
from runtime import IntegrationRuntime


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control/spatial_check'))
sys.path.insert(0, str(ROOT / 'Main_Control/guidance_control'))
sys.path.insert(0, str(ROOT / 'AI_Visualization/View_Code/adapters'))
from input import FramePacket  # noqa: E402
from integration_projection import guidance_from_message, spatial_development_from_v2  # noqa: E402


def hash_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files(events_path, oracle_path):
    paths = {'events': Path(events_path), 'engine': ROOT / 'Main_Control/spatial_check/engine.py',
             'oracle': Path(oracle_path),
             'check': ROOT / 'Main_Control/spatial_check/check.py',
             'guidance_control': ROOT / 'Main_Control/guidance_control/control.py',
             'validator': Path(__file__).with_name('probe_depth_decision_guidance.py'),
             'clock': Path(__file__).with_name('replay_clock.py'),
             'runtime': Path(__file__).with_name('runtime.py'),
             'sensor_input': ROOT / 'Main_Control/sensor_input/input.py',
             'projection': ROOT / 'AI_Visualization/View_Code/adapters/integration_projection.py',
             'integration': Path(__file__)}
    events = [json.loads(line) for line in Path(events_path).read_text(encoding='utf-8').splitlines() if line]
    if not events:
        raise ValueError('空间源事件为空')
    base = Path(events_path).parent.resolve()
    for item in events:
        spec = item['spatial_input']
        depth = (base / spec['depth']['png']).resolve()
        if not depth.is_relative_to(base) or not depth.is_file():
            raise ValueError('原始 Z16 不在同批事件目录')
        paths[f"depth:{spec['source_frame_id']}"] = depth
    return events, paths, {key: hash_bytes(path) for key, path in paths.items()}


def fixture_intent(action, now, request_id):
    phrase = {'start_guidance': '开始引导', 'pause_guidance': '暂停',
              'resume_guidance': '继续', 'end_guidance': '结束'}[action]
    return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': request_id, 'request_id': request_id,
            'session_id': 'synthetic-spatial-sequence', 'timestamp_mono_ms': now,
            'deadline_mono_ms': now + 100, 'clock_id': 'synthetic-spatial-clock',
            'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'synthetic-user'},
            'data': {'action': action, 'utterance_id': f'utterance-{request_id}',
                     'final_transcript': phrase, 'asr_stage': 'final',
                     'source_kind': 'synthetic_fixture', 'user_confirmed': True,
                     'target_ref': {'kind': 'local'}}}


def mapped_deadline(seconds, origin_seconds):
    if not finite_number(seconds):
        raise ValueError('来源截止时间缺失')
    return 100000 + math.floor((seconds - origin_seconds) * 1000)


def run(events_path, oracle_path):
    events_path = Path(events_path).resolve()
    oracle_path = Path(oracle_path).resolve()
    events, files, before = source_files(events_path, oracle_path)
    authority_rows = json.loads(oracle_path.read_text(encoding='utf-8'))
    if (not isinstance(authority_rows, list) or len(authority_rows) != len(events)
            or len({row.get('frame') for row in authority_rows}) != len(events)):
        raise ValueError('冻结闭边权威来源不完整或重复')
    authority = {row['frame']: row for row in authority_rows}
    runtime = IntegrationRuntime(source_capture='synthetic-spatial', stream_id='synthetic-depth',
                                 task_id='spatial-depth-fixture', fixture_mode=True,
                                 expected_session_id=events[0]['spatial_input']['session_id'])
    runtime.guidance.instance_id = 'integration-spatial-fixture'
    first_spec = events[0]['spatial_input']
    origin_seconds = first_spec['frame_monotonic_s']
    identity = (first_spec['boot_id'], first_spec['session_id'], first_spec['sdk_timestamp_domain'],
                first_spec['calibration_version'], first_spec['body_profile_version'],
                events[0]['pose']['reference_epoch'], events[0]['task']['task_id'])
    known = {}
    previous_sdk = None
    previous_frame_s = None
    previous_frame_number = None
    sequence = []
    trace = []

    def send(message, stage):
        response = runtime.handle_control(message)
        trace.append({'stage': stage, 'input': message,
                      'outputs': response['responses'], 'dashboard_events': response['dashboard_events']})
        return response['responses']

    def acknowledge(messages, at, stage):
        for message in messages:
            if message['type'] != 'output.cancel':
                continue
            send({'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
                  'timestamp_mono_ms': at, 'request_id': message['request_id'],
                  'reply_to': message['message_id'], 'clock_id': 'synthetic-spatial-clock',
                  'evidence_mode': 'synthetic', 'status': 'ok',
                  'producer': {'role': 'test_fixture', 'instance_id': 'fixture-output'},
                  'data': {'target_event_id': message['data']['target_event_id'],
                           'device_stopped': True, 'queue_cleared': True,
                           'background_compute_exited': False}}, stage + ':fixture-ack')

    for index, source in enumerate(events, 1):
        spec, pose, task = (source[key] for key in ('spatial_input', 'pose', 'task'))
        current_identity = (spec['boot_id'], spec['session_id'], spec['sdk_timestamp_domain'],
                            spec['calibration_version'], spec['body_profile_version'],
                            pose['reference_epoch'], task['task_id'])
        if current_identity != identity:
            raise ValueError('本有限夹具改变会话、标定、人体、任务或参考epoch')
        if previous_sdk is not None and spec['sdk_timestamp_ms'] <= previous_sdk:
            raise ValueError('原设备时间倒退')
        if (previous_frame_s is not None and
                (spec['frame_monotonic_s'] <= previous_frame_s
                 or spec['frame_number'] <= previous_frame_number)):
            raise ValueError('原主机时间或原帧号倒退')
        previous_sdk = spec['sdk_timestamp_ms']
        previous_frame_s = spec['frame_monotonic_s']
        previous_frame_number = spec['frame_number']
        if spec['source_frame_id'] in known:
            raise ValueError('同一原始帧重复读取不得续期')
        known[spec['source_frame_id']] = source
        depth_path = events_path.parent / spec['depth']['png']
        with Image.open(depth_path) as image:
            raw = np.asarray(image).astype(np.uint16)
        packet = FramePacket({
            'schema': 'sensor-frame.v1', 'run_id': 'synthetic-spatial',
            'session_id': spec['session_id'], 'sequence': spec['frame_number'],
            'timestamps': {'depth_ms': spec['sdk_timestamp_ms'],
                           'rgb_ms': spec['sdk_timestamp_ms'],
                           'depth_clock': spec['sdk_timestamp_domain'],
                           'rgb_clock': spec['sdk_timestamp_domain']},
            'source': {'kind': 'synthetic_fixture', 'sample_id': spec['source_frame_id'],
                       'depth_path': str(depth_path.resolve())},
            'validity': {'temporal': True, 'depth_geometry': True, 'depth': True,
                         'cross_pixel': False, 'live_actionable': False},
        }, None, raw)
        handled = runtime.handle_packet(packet, spatial_context={
            'schema': 'integration-spatial-context.v1', 'mode': 'synthetic_fixture',
            'event': source, 'base_dir': str(events_path.parent),
            'authoritative_path_cells': authority})
        result = handled['spatial_result']
        decision = handled['development_decision']
        depth_hash = hash_bytes(depth_path)
        times = replay_times(spec, origin_seconds)
        now = times['replay_evaluation_ms']
        frame_deadline = times['replay_deadline_ms']
        pose_deadline_s = spec['frame_monotonic_s'] + (
            pose['valid_until_ms'] - spec['sdk_timestamp_ms']) / 1000
        candidates = [frame_deadline, mapped_deadline(pose_deadline_s, origin_seconds)]
        task_deadline = task.get('valid_until_monotonic_s')
        if task_deadline is not None:
            if not finite_number(task_deadline) or task_deadline <= spec['evaluation_monotonic_s']:
                raise ValueError('任务参考已经到期')
            candidates.append(mapped_deadline(task_deadline, origin_seconds))
        approved = decision['actionable_in_replay'] is True
        if approved:
            candidates.append(mapped_deadline(decision['valid_until_monotonic_s'], origin_seconds))
        deadline = min(candidates)
        if deadline <= now:
            raise ValueError('统一回放时钟下的动作期限已经到期')
        text = {'advance': '沿当前方向前进',
                'detour_left': '前方有障碍，准备从左侧绕行',
                'detour_right': '前方有障碍，准备从右侧绕行'}.get(decision['action'])
        if approved and (not handled['space_valid'] or not text):
            raise ValueError('公开动作未通过原期限或话术映射')
        reference = f"{spec['session_id']}:{spec['source_frame_id']}#sha256={depth_hash}"
        evidence = {'type': 'guidance.evidence', 'timestamp_mono_ms': now,
                    'clock_id': 'synthetic-spatial-clock',
                    'producer': {'role': 'test_fixture', 'instance_id': 'spatial-decision-adapter'},
                    'evidence_mode': 'synthetic',
                    'data': {'clock_id': 'synthetic-spatial-clock', 'sequence': index,
                             'observed_mono_ms': times['replay_frame_ms'],
                             'valid_until_mono_ms': deadline,
                             'space': {'schema': 'synthetic-guidance-approval.v1',
                                       'approved': approved, 'movement_permission': approved,
                                       'state_id': f"{spec['session_id']}:{spec['source_frame_id']}",
                                       'source_ref': reference, 'coordinate_frame': 'body_forward',
                                       'valid_until_mono_ms': deadline, 'text': text if approved else None}}}
        outputs = send(evidence, spec['source_frame_id'])
        acknowledge(outputs, now + 1, spec['source_frame_id'])
        if index == 1:
            start = send(fixture_intent('start_guidance', now + 2, 'spatial-start'), 'start')
            acknowledge(start, now + 3, 'start')
        sequence.append({'source_frame_id': spec['source_frame_id'],
                         'action': decision['action'], 'verdict': result['verdict'],
                         'approved_fixture_only': approved, 'depth_sha256': depth_hash,
                         'original_frame_s': spec['frame_monotonic_s'],
                         'original_evaluation_s': spec['evaluation_monotonic_s'],
                         'original_sdk_timestamp_ms': spec['sdk_timestamp_ms'],
                         'original_sdk_timestamp_domain': spec['sdk_timestamp_domain'],
                         'preview_width': spec['intrinsics']['width'],
                         'preview_height': spec['intrinsics']['height'],
                         'original_decision_deadline_s': decision['valid_until_monotonic_s'],
                         'replay_frame_ms': times['replay_frame_ms'],
                         'replay_evaluation_ms': now, 'replay_action_deadline_ms': deadline,
                         'task_deadline_source': ('explicit' if task_deadline is not None
                                                  else 'fixed_synthetic_task_no_independent_ttl'),
                         'path_evidence_cell_count': len(result.get('path_evidence_cells') or []),
                         'processing_ms': handled.get('processing_ms'),
                         'raw_result': result, 'raw_pose': pose})
        if index == len(events) - 1:
            pause = send(fixture_intent('pause_guidance', now + 3, 'spatial-pause'), 'pause')
            acknowledge(pause, now + 4, 'pause')
            stale = send(fixture_intent('resume_guidance', now + 5, 'spatial-resume-stale'),
                         'resume_without_new_frame')
            if any(item['type'] == 'control.result' and item['data']['accepted'] for item in stale):
                raise AssertionError('暂停后旧空间依据错误恢复')
        if index == len(events):
            resumed = send(fixture_intent('resume_guidance', now + 2, 'spatial-resume-fresh'),
                           'resume_with_new_frame')
            acknowledge(resumed, now + 3, 'resume')
            tick = send({'type': 'guidance.tick', 'timestamp_mono_ms': deadline}, 'source_deadline_tick')
            acknowledge(tick, deadline + 1, 'expired')
            ended = send(fixture_intent('end_guidance', deadline + 2, 'spatial-end'), 'end')
            acknowledge(ended, deadline + 3, 'end')
            send({'type': 'guidance.tick', 'timestamp_mono_ms': deadline + 4}, 'late_tick_after_end')
    source_end = runtime.handle_source_status({'state': 'eof'})
    if before != {key: hash_bytes(path) for key, path in files.items()}:
        raise RuntimeError('回放期间空间源码或原深度改变')
    return {'schema': 'integration-spatial-guidance-replay.v1',
            'evidence': 'synthetic_first_hit_depth_pose_fixture',
            'production_movement_permission': False,
            'source_sha256': before, 'sequence': sequence, 'control_trace': trace,
            'source_end': {'kind': source_end['kind'], 'reason': source_end['reason'],
                           'space_valid': runtime.clock.valid('space')},
            'fixture_scope': '固定合成任务/方向；无真实身体方向持续依据和实际声振'}


def display_rows(result, out_dir):
    """使用大屏现有投影适配；原深度和预览图区分存放。"""
    rows = []
    source = result['sequence']
    origin_ms = source[0]['replay_frame_ms']
    task_id = 'spatial-depth-fixture'
    rows.append({'kind': 'event', 'type': 'task', 'evidence_mode': 'synthetic',
                 'replay_offset_ms': 0, 'data': {'taskId': task_id, 'mode': 'navigation',
                 'status': 'active', 'executor': 'integration-spatial-fixture',
                 'title': '合成首交深度空间与引导；无现场行动许可'}})
    for item in source:
        raw = item['raw_result']
        preview = raw.get('depth_preview')
        if not isinstance(preview, str) or not preview.startswith('data:image/png;base64,'):
            raise ValueError('公开空间结果缺合成深度预览')
        file = out_dir / f"preview_{item['source_frame_id']}.png"
        file.write_bytes(base64.b64decode(preview.partition(',')[2], validate=True))
        capture_offset = item['replay_frame_ms'] - origin_ms
        rows.append({'kind': 'frame', 'evidence_mode': 'synthetic',
                     'replay_offset_ms': capture_offset,
                     'source_frame_id': item['source_frame_id'],
                     'original_frame_s': item['original_frame_s'],
                     'original_evaluation_s': item['original_evaluation_s'],
                     'original_sdk_timestamp_ms': item['original_sdk_timestamp_ms'],
                     'original_sdk_timestamp_domain': item['original_sdk_timestamp_domain'],
                     'data': {'taskId': task_id, 'frameId': item['source_frame_id'],
                              'imagePath': str(file), 'sourceRunId': 'synthetic-spatial',
                              'sourceSessionId': raw['session_id'],
                              'sourceStreamId': 'synthetic-depth',
                              'sourcePtsS': item['original_sdk_timestamp_ms'] / 1000,
                              'sourceClock': item['original_sdk_timestamp_domain'],
                              'width': item['preview_width'], 'height': item['preview_height'],
                              'sourceHash': item['depth_sha256']}})
        pose = item['raw_pose']
        pose_remaining = pose['valid_until_ms'] - item['original_sdk_timestamp_ms']
        if not 0 < pose_remaining <= 700:
            raise ValueError('合成位姿自身期限无效')
        rows.append({'kind': 'event', 'type': 'pose', 'evidence_mode': 'synthetic',
                     'replay_offset_ms': capture_offset,
                     'source_frame_id': item['source_frame_id'],
                     'original_frame_s': item['original_frame_s'],
                     'original_sdk_timestamp_ms': item['original_sdk_timestamp_ms'],
                     'original_sdk_timestamp_domain': item['original_sdk_timestamp_domain'],
                     'data': {'taskId': task_id,
                              'sourceRef': f"synthetic-pose:{item['source_frame_id']}#sha256={item['depth_sha256']}",
                              'sourceFrameId': item['source_frame_id'],
                              'tracking': pose['tracking'], 'referenceEpoch': pose['reference_epoch'],
                              'reason': 'synthetic_truth_pose',
                              'coordinateFrame': 'rgb_optical_x_right_y_down_z_forward',
                              'sourceRemainingMs': pose_remaining,
                              'transform': pose['T_anchor_camera'],
                              'sourceCapture': 'synthetic-spatial-fixture',
                              'sourceRunId': 'synthetic-spatial',
                              'sourceSessionId': raw['session_id'],
                              'sourceStreamId': 'synthetic-rgbd',
                              'captureTimestampMs': pose['rgb_timestamp_ms'],
                              'depthTimestampMs': item['original_sdk_timestamp_ms'],
                              'captureClock': item['original_sdk_timestamp_domain']}})
        remaining_ms = item['replay_action_deadline_ms'] - item['replay_evaluation_ms']
        if not 0 < remaining_ms <= 500:
            raise ValueError('展示端空间期限越界')
        data = spatial_development_from_v2(
            raw, task_id, f"{raw['session_id']}:{item['source_frame_id']}#sha256={item['depth_sha256']}",
            evidence_mode='synthetic', source_hash=item['depth_sha256'],
            remaining_ms=remaining_ms)
        rows.append({'kind': 'event', 'type': 'spatial', 'evidence_mode': 'synthetic',
                     'replay_offset_ms': item['replay_evaluation_ms'] - origin_ms,
                     'source_frame_id': item['source_frame_id'],
                     'original_frame_s': item['original_frame_s'],
                     'original_evaluation_s': item['original_evaluation_s'],
                     'original_sdk_timestamp_ms': item['original_sdk_timestamp_ms'],
                     'original_sdk_timestamp_domain': item['original_sdk_timestamp_domain'],
                     'data': data})
    for step in result['control_trace']:
        when = step['input']['timestamp_mono_ms'] - origin_ms
        stage = step['stage']
        incoming = step['input']
        if incoming['type'] == 'output.cancel.result':
            rows.append({'kind': 'event', 'type': 'guidance', 'evidence_mode': 'synthetic',
                         'replay_offset_ms': when, 'stage': stage,
                         'data': guidance_from_message(incoming, task_id, stage)})
        control_status = None
        for output in step['outputs']:
            if output['type'] in ('guidance.event', 'output.cancel'):
                rows.append({'kind': 'event', 'type': 'guidance', 'evidence_mode': 'synthetic',
                             'replay_offset_ms': when, 'stage': stage,
                             'data': guidance_from_message(output, task_id, stage)})
            if output['type'] == 'control.result' and output['data'].get('accepted'):
                mode = output['data'].get('actual_mode')
                control_status = ('paused' if mode == 'paused' else 'completed' if mode == 'idle'
                                  else 'active' if mode in ('active_local', 'active_route') else None)
        if control_status is not None:
            task_event = {'kind': 'event', 'type': 'task', 'evidence_mode': 'synthetic',
                          'replay_offset_ms': when, 'stage': stage,
                          'data': {'taskId': task_id, 'mode': 'navigation',
                                   'status': control_status, 'executor': 'integration-spatial-fixture',
                                   'title': f'合成引导{control_status}；实际声振未验'}}
            if control_status == 'active':
                # 暂停后先恢复任务状态，旧播放端才可收新的导航提示。
                first_at = next((i for i, row in enumerate(rows)
                                 if row.get('stage') == stage and row.get('type') == 'guidance'), len(rows))
                rows.insert(first_at, task_event)
            else:
                rows.append(task_event)
    # 空间/画面先于同一帧的引导，其他事件按明确回放时钟稳定排序。
    order = {'frame': 0, 'pose': 1, 'spatial': 2, 'task': 3, 'guidance': 4}
    ordered = sorted(rows, key=lambda row: (row['replay_offset_ms'],
                                            -1 if row.get('type') == 'task' and 'stage' not in row
                                            else order.get(row.get('type', row['kind']), 9)))
    # 控制器在暂停中消费新f7；大屏要先收到“继续”状态，再按原f7时刻展示该帧。
    resumed = next((i for i, row in enumerate(ordered)
                    if row.get('stage') == 'resume_with_new_frame' and row.get('type') == 'task'), None)
    if resumed is not None:
        active = ordered.pop(resumed)
        last_frame = source[-1]['source_frame_id']
        frame_index = next(i for i, row in enumerate(ordered)
                           if row.get('kind') == 'frame' and row.get('source_frame_id') == last_frame)
        ordered.insert(frame_index, active)
        resume_offset = active['replay_offset_ms']
        buffered_publish = resume_offset + 1
        guidance_publish = resume_offset + 2
        deadline_ms = source[-1]['replay_action_deadline_ms']
        for row in ordered:
            row['source_replay_offset_ms'] = row['replay_offset_ms']
            row['publish_replay_offset_ms'] = row['replay_offset_ms']
            if (row.get('source_frame_id') == last_frame and
                    (row.get('kind') == 'frame' or row.get('type') in ('pose', 'spatial'))):
                row['buffered_while_paused'] = True
                row['publish_replay_offset_ms'] = buffered_publish
                row['replay_offset_ms'] = buffered_publish
                if row.get('type') == 'spatial':
                    remaining = deadline_ms - (origin_ms + buffered_publish)
                    if not 0 < remaining <= row['data']['sourceRemainingMs']:
                        raise ValueError('暂停缓存后的空间期限不能延长')
                    row['data']['sourceRemainingMs'] = remaining
                elif row.get('type') == 'pose':
                    remaining = row['data']['sourceRemainingMs'] - (
                        buffered_publish - row['source_replay_offset_ms'])
                    if not 0 < remaining <= row['data']['sourceRemainingMs']:
                        raise ValueError('暂停缓存后的位姿期限不能延长')
                    row['data']['sourceRemainingMs'] = remaining
            elif row.get('stage') == 'resume_with_new_frame' and row.get('type') == 'guidance':
                row['publish_replay_offset_ms'] = guidance_publish
                row['replay_offset_ms'] = guidance_publish
    else:
        for row in ordered:
            row['source_replay_offset_ms'] = row['replay_offset_ms']
            row['publish_replay_offset_ms'] = row['replay_offset_ms']
    last_publish = -1
    for row in ordered:
        if row['publish_replay_offset_ms'] < last_publish:
            if row.get('stage') != 'resume:fixture-ack' or row.get('type') != 'guidance':
                raise ValueError('展示发布时钟倒退')
            row['publish_replay_offset_ms'] = last_publish + 1
            row['replay_offset_ms'] = last_publish + 1
        last_publish = row['publish_replay_offset_ms']
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('--oracle', type=Path, required=True, help='空间侧冻结独立闭边完整格集合')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.events, args.oracle)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    rows = display_rows(result, args.out_dir)
    with (args.out_dir / 'dashboard.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({'actions': [item['action'] for item in result['sequence']],
                      'guidance_types': dict(Counter(item['type'] for step in result['control_trace']
                                                     for item in step['outputs']))}, ensure_ascii=False))


if __name__ == '__main__':
    main()

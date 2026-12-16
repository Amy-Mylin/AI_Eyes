"""核空间公开 development_decision 后机械适配合成直行与撤销；不测试绕行正例。"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from replay_clock import ReplayClock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control/guidance_control'))
from control import GuidanceControl  # noqa: E402


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def replay_times(spec, origin_s):
    """原帧、评估和截止时间共用一个注入时钟；评估向上、期限向下取整。"""
    frame_s = spec['frame_monotonic_s']
    evaluation_s = spec['evaluation_monotonic_s']
    if not finite_number(spec.get('max_age_s')):
        raise ValueError('原始帧期限无效')
    deadline_s = frame_s + spec['max_age_s']
    if (not all(finite_number(v) for v in (frame_s, evaluation_s, deadline_s, origin_s))
            or not 0 < spec['max_age_s'] or evaluation_s < frame_s or evaluation_s >= deadline_s):
        raise ValueError('原帧在评估时未来、过期或恰好到期')
    base_ms = 100000
    frame_ms = base_ms + math.floor((frame_s - origin_s) * 1000)
    evaluation_ms = base_ms + math.ceil((evaluation_s - origin_s) * 1000)
    deadline_ms = base_ms + math.floor((deadline_s - origin_s) * 1000)
    if not frame_ms <= evaluation_ms < deadline_ms:
        raise ValueError('毫秒映射后来源已到期')
    return {'original_frame_s': frame_s, 'original_evaluation_s': evaluation_s,
            'original_deadline_s': deadline_s, 'original_age_origin': spec['age_origin'],
            'replay_clock_id': 'synthetic-depth-clock', 'replay_frame_ms': frame_ms,
            'replay_evaluation_ms': evaluation_ms, 'replay_deadline_ms': deadline_ms}


def input_message(action, now, req):
    return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': req, 'request_id': req, 'session_id': 'synthetic-depth-session',
            'timestamp_mono_ms': now, 'deadline_mono_ms': now + 100,
            'clock_id': 'synthetic-depth-clock', 'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'synthetic-user'},
            'data': {'action': action, 'utterance_id': f'utterance-{req}',
                     'final_transcript': {'start_guidance': '开始引导', 'end_guidance': '结束'}[action],
                     'asr_stage': 'final', 'source_kind': 'synthetic_fixture',
                     'user_confirmed': True, 'target_ref': {'kind': 'local'}}}


def validate_pair(source, result, base, *, allowed_actions=('advance',), require_path_evidence=False,
                  known_source_frames=None, allow_earlier_deadline=False,
                  authoritative_path_cells=None):
    spec, pose, task = source['spatial_input'], source['pose'], source['task']
    decision = result.get('development_decision') or {}
    synthetic_source = (source.get('synthetic') is True or require_path_evidence
                        and spec.get('development_fixture') is True
                        and spec.get('evidence_type') == 'synthetic_first_hit_z16')
    if (not synthetic_source or result.get('synthetic') is not True
            or result.get('engine_schema') != 'spatial-local-engine.v1'
            or result.get('movement_permission') is not False
            or decision.get('schema') != 'spatial-development-decision.v1'
            or decision.get('synthetic') is not True):
        raise ValueError('需要原始合成深度生成的非现场许可 decision')
    if (spec.get('evaluation_mode') != 'offline_replay' or spec.get('age_origin') != 'offline_injected'
            or not all(finite_number(spec.get(key)) for key in
                       ('frame_monotonic_s', 'evaluation_monotonic_s', 'max_age_s', 'sdk_timestamp_ms'))
            or type(spec.get('frame_number')) is not int or spec['frame_number'] < 0
            or not isinstance(spec.get('sdk_timestamp_domain'), str)
            or not spec['sdk_timestamp_domain']
            or spec['max_age_s'] <= 0 or spec['evaluation_monotonic_s'] < spec['frame_monotonic_s']
            or spec['evaluation_monotonic_s'] >= spec['frame_monotonic_s'] + spec['max_age_s']):
        raise ValueError('原始深度帧在评估时未来或已到期')
    if (not all(finite_number(result.get(key)) for key in
                ('frame_monotonic_s', 'evaluation_monotonic_s', 'max_age_s', 'frame_age_s'))
            or not math.isclose(result['frame_monotonic_s'], spec['frame_monotonic_s'], abs_tol=1e-9)
            or not math.isclose(result['evaluation_monotonic_s'], spec['evaluation_monotonic_s'], abs_tol=1e-9)
            or not math.isclose(result['max_age_s'], spec['max_age_s'], abs_tol=1e-9)
            or not math.isclose(result['frame_age_s'],
                                spec['evaluation_monotonic_s'] - spec['frame_monotonic_s'], abs_tol=0.001)
            or result.get('age_origin') != spec['age_origin']):
        raise ValueError('空间结果与原采集/评估时钟不一致')
    if (decision.get('spatial_source_frame_id') != spec.get('source_frame_id')
            or decision.get('pose_source_frame_id') != pose.get('frame_id')
            or decision.get('session_id') != spec.get('session_id')
            or decision.get('reference_epoch') != pose.get('reference_epoch')
            or decision.get('age_origin') != spec.get('age_origin')
            or decision.get('task_source') != task.get('task_source')
            or decision.get('body_source') != spec['body'].get('source')
            or decision.get('ground_source') != spec['camera_to_world'].get('source')
            or decision.get('coordinate_frame') != 'task_ground_x_left_z_forward'):
        raise ValueError('decision 与原深度、位姿、人体或任务归属不一致')
    if (pose.get('clock') != spec['sdk_timestamp_domain']
            or pose.get('frame_id') != spec['source_frame_id']
            or not finite_number(pose.get('valid_until_ms'))
            or spec['sdk_timestamp_ms'] >= pose['valid_until_ms']):
        raise ValueError('位姿与原深度时间域或期限不一致')
    if task.get('body_forward_anchor') != task.get('task_forward_anchor') or 'synthetic' not in task.get('body_direction_source', ''):
        raise ValueError('合成身体方向未独立明确为任务方向')
    depth = base / spec['depth']['png']
    if not depth.is_file() or 'synthetic' not in spec['depth']['source'].lower():
        raise ValueError('合成原始深度不存在或来源不明')
    action = decision.get('action')
    allowed = decision.get('actionable_in_replay') is True
    action_names = {'STRAIGHT': 'advance', 'DETOUR_LEFT': 'detour_left',
                    'DETOUR_RIGHT': 'detour_right', 'OBSERVE': 'observe', 'WAIT': 'wait'}
    if (action_names.get(result.get('action_candidate')) != action
            or result.get('candidate_path_xz_m') != decision.get('candidate_path_xz_m')
            or result.get('reason') != decision.get('reason')
            or (result.get('map_reference_epoch') is not None
                and result['map_reference_epoch'] != pose.get('reference_epoch'))):
        raise ValueError('开发决策与空间公开结果的动作、路径或参考系不一致')
    if allowed != (action in allowed_actions and bool(decision.get('candidate_path_xz_m'))):
        raise ValueError('动作不在本轮允许的开发回放范围或路径缺失')
    if allowed and (not isinstance(decision.get('valid_until_monotonic_s'), (int, float))
                    or not finite_number(decision['valid_until_monotonic_s'])
                    or decision['valid_until_monotonic_s'] <= spec['evaluation_monotonic_s']):
        raise ValueError('decision 已到期或缺期限')
    if allowed and (allow_earlier_deadline
                    and decision['valid_until_monotonic_s'] > spec['frame_monotonic_s'] + spec['max_age_s'] + 1e-6
                    or not allow_earlier_deadline and not math.isclose(
                        decision['valid_until_monotonic_s'],
                        spec['frame_monotonic_s'] + spec['max_age_s'], abs_tol=1e-6)):
        raise ValueError('decision 期限与原帧不一致')
    if not allowed and decision.get('valid_until_monotonic_s') is not None:
        raise ValueError('不可行动的 decision 不应携带有效行动截止时间')
    if require_path_evidence and allowed:
        cells, grid = result.get('path_evidence_cells'), result.get('map_grid')
        deadline = result.get('path_evidence_valid_until_monotonic_s')
        if (not isinstance(cells, list) or not cells or not isinstance(grid, list)
                or not finite_number(deadline)
                or not math.isclose(deadline, decision['valid_until_monotonic_s'], abs_tol=1e-6)
                or spec.get('development_fixture') is not True
                or spec.get('evidence_type') != 'synthetic_first_hit_z16'
                or not all(isinstance(spec.get(key), str) and spec[key]
                           for key in ('calibration_version', 'body_profile_version'))):
            raise ValueError('完整路径逐格依据或最早截止时间缺失')
        expiry_candidates = [
            spec['frame_monotonic_s'] + spec['max_age_s'],
            spec['frame_monotonic_s'] + task['map_ttl_s'],
            spec['frame_monotonic_s'] + (pose['valid_until_ms'] - spec['sdk_timestamp_ms']) / 1000,
        ]
        for cell in cells:
            row, col = cell.get('row'), cell.get('col')
            source_id = cell.get('source_frame_id')
            expires = cell.get('expires_at_s')
            if (type(row) is not int or type(col) is not int
                    or not 0 <= row < len(grid) or not 0 <= col < len(grid[row])
                    or grid[row][col] != '已观测'
                    or not isinstance(source_id, str)
                    or not isinstance(known_source_frames, dict) or source_id not in known_source_frames
                    or not finite_number(expires) or expires <= spec['evaluation_monotonic_s']
                    or expires + 1e-6 < deadline):
                raise ValueError('路径格缺当前已观测来源或期限')
            earlier = known_source_frames[source_id]
            earlier_spec, earlier_pose, earlier_task = (earlier['spatial_input'], earlier['pose'], earlier['task'])
            expected = min(
                earlier_spec['frame_monotonic_s'] + earlier_spec['max_age_s'],
                earlier_spec['frame_monotonic_s'] + earlier_task['map_ttl_s'],
                earlier_spec['frame_monotonic_s'] +
                (earlier_pose['valid_until_ms'] - earlier_spec['sdk_timestamp_ms']) / 1000,
            )
            if (earlier_spec['session_id'] != spec['session_id']
                    or earlier_pose['reference_epoch'] != pose['reference_epoch']
                    or not math.isclose(expires, expected, abs_tol=1e-6)):
                raise ValueError('路径格跨会话/epoch或来源截止时间被延长')
            expiry_candidates.append(expires)
        if not math.isclose(deadline, min(expiry_candidates), abs_tol=1e-6):
            raise ValueError('路径最早期限与格/本帧/位姿依据不一致')
    if authoritative_path_cells is not None:
        reference = authoritative_path_cells.get(spec['source_frame_id'])
        if (not isinstance(reference, dict)
                or reference.get('frame') != spec['source_frame_id']
                or reference.get('action') != result.get('action_candidate')
                or reference.get('movement_permission') is not False
                or reference.get('oracle_minus_actual') != []
                or reference.get('actual_minus_oracle') != []
                or reference.get('rational_closed_oracle_count') != len(reference.get('source_cells', []))
                or result.get('path_evidence_cells') != reference.get('source_cells')
                or result.get('path_evidence_valid_until_monotonic_s') != reference.get('path_expiry_s')
                or reference.get('source_min_expiry_s') != reference.get('path_expiry_s')):
            raise ValueError('公开路径格或期限未与独立冻结闭边权威集合逐项相同')
    return decision, hashlib.sha256(depth.read_bytes()).hexdigest()


def run(events_path, results_path):
    events_path, results_path = Path(events_path).resolve(), Path(results_path).resolve()
    sources = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line]
    results = [json.loads(line) for line in results_path.read_text(encoding='utf-8').splitlines() if line]
    if len(sources) != len(results) or len(sources) < 2:
        raise ValueError('空间原输入和结果逐帧数不一致')
    controller = GuidanceControl(instance_id='integration-depth', fixture_mode=True)
    first_spec = sources[0]['spatial_input']
    origin_s = first_spec['frame_monotonic_s']
    clock = ReplayClock(first_spec['session_id'], first_spec['age_origin'])
    identity = (first_spec['boot_id'], first_spec['session_id'], first_spec['age_origin'],
                first_spec['sdk_timestamp_domain'])
    seen_frames = set()
    seen_numbers = set()
    previous_sdk_ms = None
    trace = []
    for index, (source, result) in enumerate(zip(sources[:2], results[:2]), 1):
        decision, depth_hash = validate_pair(source, result, events_path.parent)
        spec = source['spatial_input']
        if identity != (spec['boot_id'], spec['session_id'], spec['age_origin'],
                        spec['sdk_timestamp_domain']):
            raise ValueError('回放中途原始时钟或会话变化')
        if spec['source_frame_id'] in seen_frames or spec['frame_number'] in seen_numbers:
            raise ValueError('同帧重读不得续期或重新发布')
        seen_frames.add(spec['source_frame_id'])
        seen_numbers.add(spec['frame_number'])
        if previous_sdk_ms is not None and spec['sdk_timestamp_ms'] <= previous_sdk_ms:
            raise ValueError('原始 SDK 时间倒退或重复')
        previous_sdk_ms = spec['sdk_timestamp_ms']
        times = replay_times(spec, origin_s)
        times.update(original_sdk_timestamp_ms=spec['sdk_timestamp_ms'],
                     original_sdk_timestamp_domain=spec['sdk_timestamp_domain'],
                     original_frame_number=spec['frame_number'],
                     original_frame_id=spec['source_frame_id'])
        clock.publish('decision', spec['source_frame_id'], spec['frame_number'],
                      times['replay_frame_ms'], times['replay_deadline_ms'] - times['replay_frame_ms'],
                      str(decision['reference_epoch']))
        clock.advance(times['replay_evaluation_ms'])
        if not clock.valid('decision'):
            raise ValueError('回放时钟中的空间依据已到期')
        now = times['replay_evaluation_ms']
        approved = decision['actionable_in_replay']
        evidence = {'type': 'guidance.evidence', 'timestamp_mono_ms': now,
                    'clock_id': 'synthetic-depth-clock',
                    'producer': {'role': 'test_fixture', 'instance_id': 'depth-decision-adapter'},
                    'evidence_mode': 'synthetic',
                    'data': {'clock_id': 'synthetic-depth-clock', 'sequence': index,
                             'observed_mono_ms': times['replay_frame_ms'],
                             'valid_until_mono_ms': times['replay_deadline_ms'],
                             'space': {'schema': 'synthetic-guidance-approval.v1',
                                       'approved': approved, 'movement_permission': approved,
                                       'state_id': f"{spec['session_id']}:{spec['source_frame_id']}",
                                       'source_ref': f"{spec['source_frame_id']}#sha256={depth_hash}",
                                       'coordinate_frame': 'body_forward',
                                       'valid_until_mono_ms': times['replay_deadline_ms'],
                                       'text': '沿当前方向前进' if approved else None}}}
        response = controller.handle(evidence)
        trace.append({'stage': source['label'], 'decision': decision, 'depth_sha256': depth_hash,
                      'source_and_replay_time': times,
                      'input': evidence, 'outputs': response})
        if index == 1:
            start = input_message('start_guidance', now + 1, 'start-depth')
            trace.append({'stage': 'start', 'input': start, 'outputs': controller.handle(start)})
    clock.disconnect()
    generated = [item for step in trace for item in step['outputs'] if item['type'] == 'guidance.event']
    canceled = [item for step in trace for item in step['outputs'] if item['type'] == 'output.cancel']
    if (not generated or generated[0]['data']['priority'] != 'navigation'
            or not canceled or canceled[0]['data']['target_event_id'] != generated[0]['data']['event_id']):
        raise AssertionError('合成深度直行提示及下一帧撤销未形成')
    if any(item['data']['priority'] == 'navigation' for item in generated[1:]):
        raise AssertionError('未知空间再次发出行走提示')
    return {'schema': 'integration-depth-guidance.v1',
            'evidence': 'synthetic_depth_pose_direct_decision_fixture',
            'scope': 'straight_then_unknown_cancel_only; no_detour_positive',
            'playback_status': 'not_connected_no_real_audio',
            'source_events_sha256': hashlib.sha256(events_path.read_bytes()).hexdigest(),
            'source_results_sha256': hashlib.sha256(results_path.read_bytes()).hexdigest(),
            'source_code_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for name, path in {
                                       'engine': ROOT / 'Main_Control/spatial_check/engine.py',
                                       'check': ROOT / 'Main_Control/spatial_check/check.py',
                                       'control': ROOT / 'Main_Control/guidance_control/control.py',
                                       'replay_clock': Path(__file__).with_name('replay_clock.py'),
                                       'integration': Path(__file__)}.items()},
            'trace': trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.events, args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(result['scope'])


if __name__ == '__main__':
    main()

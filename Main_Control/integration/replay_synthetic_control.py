"""合成网格真值调用空间引擎，再以显式测试适配调用有限引导控制。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control' / 'spatial_check'))
sys.path.insert(0, str(ROOT / 'Main_Control' / 'guidance_control'))
from engine import SpatialEngine  # noqa: E402
from control import GuidanceControl  # noqa: E402


def control_intent(action, now, request_id):
    phrase = {'start_guidance': '开始引导', 'pause_guidance': '暂停',
              'resume_guidance': '继续', 'end_guidance': '结束'}[action]
    return {'schema_version': 'interaction.v0.1', 'type': 'control.intent',
            'message_id': request_id, 'request_id': request_id, 'session_id': 'synthetic-grid-session',
            'timestamp_mono_ms': now, 'deadline_mono_ms': now + 100,
            'clock_id': 'synthetic-grid-clock', 'evidence_mode': 'synthetic',
            'producer': {'role': 'test_fixture', 'instance_id': 'synthetic-user'},
            'data': {'action': action, 'utterance_id': f'utterance-{request_id}',
                     'final_transcript': phrase, 'asr_stage': 'final',
                     'source_kind': 'synthetic_fixture', 'user_confirmed': True,
                     'target_ref': {'kind': 'local'}}}


def synthetic_evidence(decision, frame_number, now):
    action, verdict, path, reason, _, _ = decision
    text = {'STRAIGHT': '沿当前方向前进', 'DETOUR_LEFT': '前方有障碍，准备从左侧绕行',
            'DETOUR_RIGHT': '前方有障碍，准备从右侧绕行'}.get(action)
    approved = bool(text and path)
    return {'type': 'guidance.evidence', 'timestamp_mono_ms': now,
            'clock_id': 'synthetic-grid-clock',
            'producer': {'role': 'test_fixture', 'instance_id': 'synthetic-grid-adapter'},
            'evidence_mode': 'synthetic',
            'data': {'clock_id': 'synthetic-grid-clock', 'sequence': frame_number,
                     'observed_mono_ms': now, 'valid_until_mono_ms': now + 300,
                     'space': {'schema': 'synthetic-guidance-approval.v1',
                               'approved': approved, 'movement_permission': approved,
                               'state_id': f'grid-state-{frame_number}',
                               'source_ref': f'synthetic-grid-frame-{frame_number}',
                               'coordinate_frame': 'body_forward',
                               'valid_until_mono_ms': now + 300, 'text': text}},
            '_fixture_decision': {'action': action, 'verdict': verdict, 'path': path, 'reason': reason}}


def run():
    engine = SpatialEngine()
    controller = GuidanceControl(instance_id='integration-grid', fixture_mode=True)
    grid = {'x_min_m': -0.8, 'x_max_m': 0.8, 'z_min_m': 1.5, 'z_max_m': 2.5,
            'cell_m': 0.05, 'source': 'synthetic_complete_grid_truth',
            'cell_source': 'synthetic_provisional'}
    start, goal = (0, 1.72), (0, 2.34)
    clear = np.full((20, 32), '已观测', dtype='<U3')
    center = clear.copy()
    center[9:13, 13:19] = '受阻'
    selected_side = engine.decide_grid(center, grid, start, goal, .15, .15)[0]
    if selected_side not in ('DETOUR_LEFT', 'DETOUR_RIGHT'):
        raise AssertionError('中央障碍未形成有真值的侧路')
    side_blocked = center.copy()
    if selected_side == 'DETOUR_LEFT':
        side_blocked[5:17, 20:32] = '受阻'
    else:
        side_blocked[5:17, :12] = '受阻'
    cases = [('straight', clear, 100), ('center_blocked_side_open', center, 120),
             ('selected_side_blocked', side_blocked, 140), ('restored', center, 160),
             ('fresh_after_pause', center, 200)]
    trace = []

    def handle(message, stage):
        response = controller.handle(message)
        trace.append({'stage': stage, 'input_type': message['type'], 'timestamp_mono_ms': message['timestamp_mono_ms'],
                      'input': message, 'outputs': response})
        return response

    def acknowledge_cancels(responses, now, stage):
        for cancel in responses:
            if cancel['type'] != 'output.cancel':
                continue
            ack = {'schema_version': 'interaction.v0.1', 'type': 'output.cancel.result',
                   'timestamp_mono_ms': now, 'request_id': cancel['request_id'],
                   'reply_to': cancel['message_id'], 'clock_id': 'synthetic-grid-clock',
                   'evidence_mode': 'synthetic', 'status': 'ok',
                   'producer': {'role': 'test_fixture', 'instance_id': 'synthetic-output'},
                   'data': {'target_event_id': cancel['data']['target_event_id'],
                            'device_stopped': True, 'queue_cleared': True,
                            'background_compute_exited': False}}
            handle(ack, stage + '_fixture_cancel_ack')

    decisions = []
    for index, (label, states, now) in enumerate(cases, 1):
        decision = engine.decide_grid(states, grid, start, goal, .15, .15)
        decisions.append({'label': label, 'frame_number': index, 'grid': states.tolist(),
                          'action': decision[0], 'verdict': decision[1], 'path': decision[2],
                          'reason': decision[3], 'body_half_width_m': .15, 'body_half_depth_m': .15,
                          'synthetic': True, 'grid_source': grid['source']})
        if label == 'fresh_after_pause':
            continue
        evidence = synthetic_evidence(decision, index, now)
        evidence.pop('_fixture_decision')
        response = handle(evidence, label)
        acknowledge_cancels(response, now + 1, label)
        if index == 1:
            response = handle(control_intent('start_guidance', now + 2, 'start-1'), label + '_start')
            acknowledge_cancels(response, now + 3, label)
    pause = handle(control_intent('pause_guidance', 180, 'pause-1'), 'pause')
    acknowledge_cancels(pause, 181, 'pause')
    handle(control_intent('resume_guidance', 190, 'resume-stale'), 'resume_without_new_frame')
    fresh = synthetic_evidence(engine.decide_grid(center, grid, start, goal, .15, .15), 5, 200)
    fresh.pop('_fixture_decision')
    handle(fresh, 'fresh_after_pause')
    handle(control_intent('resume_guidance', 210, 'resume-fresh'), 'resume_with_new_frame')
    end = handle(control_intent('end_guidance', 230, 'end-1'), 'end')
    acknowledge_cancels(end, 231, 'end')
    handle({'type': 'guidance.tick', 'timestamp_mono_ms': 240}, 'late_tick_after_end')
    actions = [item['action'] for item in decisions]
    if (actions[0] != 'STRAIGHT' or actions[1] not in ('DETOUR_LEFT', 'DETOUR_RIGHT')
            or actions[2] != 'OBSERVE' or actions[3] != actions[1] or actions[4] != actions[1]):
        raise AssertionError(f'空间真值序列未形成预期恢复：{actions}')
    by_stage = {item['stage']: item['outputs'] for item in trace}
    pause_confirmations = [out for item in trace for out in item['outputs']
                           if out['type'] == 'guidance.event' and out['data']['text'] == '已暂停']
    if len(pause_confirmations) != 1:
        raise AssertionError('暂停确认必须恰好一次')
    if not any(out['type'] == 'output.cancel' for out in by_stage['selected_side_blocked']):
        raise AssertionError('侧路阻断后旧提示未撤销')
    stale = next(out for out in by_stage['resume_without_new_frame'] if out['type'] == 'control.result')
    fresh_result = next(out for out in by_stage['resume_with_new_frame'] if out['type'] == 'control.result')
    if stale['data']['accepted'] or not fresh_result['data']['accepted']:
        raise AssertionError('暂停后的新依据屏障失效')
    if any(out['type'] == 'guidance.event' for out in by_stage['late_tick_after_end']) or controller.mode != 'idle':
        raise AssertionError('结束后迟到提示未清除')
    return {'schema': 'integration-synthetic-control.v1', 'evidence': 'synthetic_grid_decision_and_scheduler_only',
            'approval_scope': 'fixture_only_no_depth_frame_or_pose_provenance',
            'test_receiver': 'fixture_ack_only_no_real_audio_or_vibration',
            'synthetic_body_heading': 'body_forward_equals_task_forward_fixed_orientation',
            'synthetic_body_half_width_m': .15, 'synthetic_body_half_depth_m': .15,
            'grid': grid, 'decisions': decisions, 'trace': trace,
            'final_mode': controller.mode, 'final_output_stop': controller.output_stop,
            'source_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in {
                'spatial_engine': ROOT / 'Main_Control/spatial_check/engine.py',
                'guidance_control': ROOT / 'Main_Control/guidance_control/control.py',
                'integration': Path(__file__)}.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print([row['action'] for row in result['decisions']], result['final_mode'])


if __name__ == '__main__':
    main()

"""核空间实际update→严格适配→夹具引导的来源、期限和撤销。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_display_clock(result, rows):
    """原SDK/主机时钟与展示发布时间分别核；暂停缓存不能续期或提前继续。"""
    if any(row.get('publish_replay_offset_ms') != row.get('replay_offset_ms')
           or row.get('publish_replay_offset_ms', -1) < row.get('source_replay_offset_ms', 0)
           for row in rows):
        raise ValueError('展示发布时间早于来源或与映射时刻不符')
    source = result['sequence']
    for item in source:
        frame = next(row for row in rows if row['kind'] == 'frame'
                     and row.get('source_frame_id') == item['source_frame_id'])
        if (frame['data']['sourcePtsS'] != item['original_sdk_timestamp_ms'] / 1000
                or frame['data']['sourceClock'] != item['original_sdk_timestamp_domain']
                or frame['original_frame_s'] != item['original_frame_s']
                or frame['original_evaluation_s'] != item['original_evaluation_s']):
            raise ValueError('原SDK时间域与主机采集/评估时刻混用')
    resumed = next(i for i, row in enumerate(rows)
                   if row.get('stage') == 'resume_with_new_frame' and row.get('type') == 'task')
    final_id = source[-1]['source_frame_id']
    frame_index = next(i for i, row in enumerate(rows)
                       if row['kind'] == 'frame' and row.get('source_frame_id') == final_id)
    spatial_index = next(i for i, row in enumerate(rows)
                         if row.get('type') == 'spatial' and row.get('source_frame_id') == final_id)
    pose_index = next(i for i, row in enumerate(rows)
                      if row.get('type') == 'pose' and row.get('source_frame_id') == final_id)
    guidance_index = next(i for i, row in enumerate(rows)
                          if row.get('stage') == 'resume_with_new_frame' and row.get('type') == 'guidance')
    if not resumed < frame_index < pose_index < spatial_index < guidance_index:
        raise ValueError('暂停新帧须先被控制器消费，再恢复任务并发布缓存依据')
    frame, pose_row, spatial = rows[frame_index], rows[pose_index], rows[spatial_index]
    active = rows[resumed]
    origin = source[0]['replay_frame_ms']
    deadline = source[-1]['replay_action_deadline_ms']
    if (frame['source_replay_offset_ms'] >= active['source_replay_offset_ms']
            or frame['publish_replay_offset_ms'] <= active['publish_replay_offset_ms']
            or spatial['source_replay_offset_ms'] >= spatial['publish_replay_offset_ms']
            or pose_row['data']['sourceRemainingMs'] !=
            source[-1]['raw_pose']['valid_until_ms'] - source[-1]['original_sdk_timestamp_ms']
            - (pose_row['publish_replay_offset_ms'] - pose_row['source_replay_offset_ms'])
            or spatial['data']['sourceRemainingMs'] !=
            deadline - (origin + spatial['publish_replay_offset_ms'])):
        raise ValueError('缓存证据被提前发布或从恢复时重新续期')


def verify(folder, events_file, oracle_file):
    folder, events_file, oracle_file = Path(folder), Path(events_file), Path(oracle_file)
    result = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    events = [json.loads(line) for line in events_file.read_text(encoding='utf-8').splitlines() if line]
    oracle_rows = json.loads(oracle_file.read_text(encoding='utf-8'))
    oracle = {row['frame']: row for row in oracle_rows}
    rows = [json.loads(line) for line in (folder / 'dashboard.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if (result.get('schema') != 'integration-spatial-guidance-replay.v1'
            or result.get('production_movement_permission') is not False
            or len(events) != len(result['sequence']) or len(events) != 7):
        raise ValueError('公开空间回放版本、帧数或生产许可不符')
    expected = {'events': events_file, 'oracle': oracle_file,
                'engine': ROOT / 'Main_Control/spatial_check/engine.py',
                'check': ROOT / 'Main_Control/spatial_check/check.py',
                'guidance_control': ROOT / 'Main_Control/guidance_control/control.py',
                'validator': ROOT / 'Main_Control/integration/probe_depth_decision_guidance.py',
                'clock': ROOT / 'Main_Control/integration/replay_clock.py',
                'projection': ROOT / 'AI_Visualization/View_Code/adapters/integration_projection.py',
                'runtime': ROOT / 'Main_Control/integration/runtime.py',
                'sensor_input': ROOT / 'Main_Control/sensor_input/input.py',
                'integration': ROOT / 'Main_Control/integration/replay_spatial_decisions.py'}
    for item in events:
        spec = item['spatial_input']
        expected[f"depth:{spec['source_frame_id']}"] = events_file.parent / spec['depth']['png']
    if any(result['source_sha256'].get(key) != sha(path) for key, path in expected.items()):
        raise ValueError('当前源码、事件或原Z16已偏离运行快照')
    actions = [item['action'] for item in result['sequence']]
    if (actions[:2] != ['advance', 'observe']
            or actions[2] not in ('detour_left', 'detour_right')
            or actions[3:5] != ['observe', 'observe']
            or actions[5:] != [actions[2], actions[2]]):
        raise ValueError(f'原Z16正向、侧阻或补看恢复序列不符：{actions}')
    for item, event in zip(result['sequence'], events):
        spec = event['spatial_input']
        raw = item['raw_result']
        authority = oracle.get(spec['source_frame_id'])
        if (not isinstance(authority, dict)
                or authority['source_cells'] != raw.get('path_evidence_cells')
                or authority['path_expiry_s'] != raw.get('path_evidence_valid_until_monotonic_s')
                or item['source_frame_id'] != spec['source_frame_id']
                or item['original_frame_s'] != spec['frame_monotonic_s']
                or item['original_evaluation_s'] != spec['evaluation_monotonic_s']
                or raw['movement_permission'] is not False
                or item['replay_action_deadline_ms'] <= item['replay_evaluation_ms']):
            raise ValueError('帧归属、原时刻、生产许可或期限不符')
        if item['approved_fixture_only']:
            cells = raw['path_evidence_cells']
            if (not cells or item['path_evidence_cell_count'] != len(cells)
                    or raw['development_decision']['valid_until_monotonic_s'] !=
                    raw['path_evidence_valid_until_monotonic_s']):
                raise ValueError('开发候选路径缺逐格原期限')
    trace = result['control_trace']
    generated = [out for step in trace for out in step['outputs'] if out['type'] == 'guidance.event']
    cancels = [out for step in trace for out in step['outputs'] if out['type'] == 'output.cancel']
    f2 = next(step for step in trace if step['stage'] == 'f2')
    first = next(out for step in trace if step['stage'] == 'start' for out in step['outputs']
                 if out['type'] == 'guidance.event')
    stale = next(out for step in trace if step['stage'] == 'resume_without_new_frame'
                 for out in step['outputs'] if out['type'] == 'control.result')
    fresh = next(out for step in trace if step['stage'] == 'resume_with_new_frame'
                 for out in step['outputs'] if out['type'] == 'control.result')
    if (not any(out['type'] == 'output.cancel' and
                out['data']['target_event_id'] == first['data']['event_id'] for out in f2['outputs'])
            or sum(out['data'].get('text') == '已暂停' for out in generated) != 1
            or stale['data']['accepted'] or not fresh['data']['accepted']
            or not any('绕行' in out['data'].get('text', '') for out in generated)
            or any(out['type'] == 'guidance.event' for step in trace
                   if step['stage'] == 'late_tick_after_end' for out in step['outputs'])):
        raise ValueError('引导撤销、暂停、恢复或结束边界不符')
    if (sum(row['kind'] == 'frame' for row in rows) != 7
            or sum(row.get('type') == 'pose' for row in rows) != 7
            or sum(row.get('type') == 'spatial' for row in rows) != 7
            or not any(row.get('type') == 'spatial' and
                       row['data'].get('developmentDecision', {}).get('action') == actions[2]
                       for row in rows)
            or any(row.get('type') == 'spatial' and
                   row['data'].get('developmentDecision', {}).get('movementPermission') is not False
                   for row in rows if row['data'].get('developmentDecision'))):
        raise ValueError('大屏负载缺帧、空间绕行或保持false的许可')
    validate_display_clock(result, rows)
    return {'schema': 'integration-spatial-guidance-validation.v1',
            'status': 'synthetic_first_hit_full_software_chain_pass',
            'source_snapshot_current_match': True, 'source_sha256': result['source_sha256'],
            'actions': actions, 'path_cells': [item['path_evidence_cell_count'] for item in result['sequence']],
            'guidance_events': dict(Counter(out['data']['priority'] for out in generated)),
            'cancel_requests': len(cancels), 'pause_confirmation_once': True,
            'old_action_cancelled': True, 'fresh_resume_accepted': True,
            'expired_and_ended': True, 'dashboard_rows': len(rows),
            'limits': '合成首交几何、位姿、固定身体与任务fixture；非真人通行或真实声振'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--events', type=Path, required=True)
    parser.add_argument('--oracle', type=Path, required=True)
    args = parser.parse_args()
    data = verify(args.folder, args.events, args.oracle)
    (args.folder / 'validation.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(data, ensure_ascii=False))


if __name__ == '__main__':
    main()

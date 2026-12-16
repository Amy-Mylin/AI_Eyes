"""核公共入口子集、时间门槛、失效恢复和独立 fixture 控制证据。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def verify(folder, route_path):
    folder = Path(folder)
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    direction = json.loads((folder / 'direction_fixture.json').read_text(encoding='utf-8'))
    route = json.loads(Path(route_path).read_text(encoding='utf-8'))
    real, paused, fixture, retry = (rows(folder / name) for name in
                                    ('real_frames.jsonl', 'pause_recovery.jsonl',
                                     'synthetic_control.jsonl', 'synthetic_retry.jsonl'))
    frames = [row for row in real if row['kind'] == 'frame']
    if len(frames) != summary['real']['requested_frames'] or len(frames) == 112:
        raise AssertionError('未证明不同长度来源共用入口')
    if any(row['sequence'] != i for i, row in enumerate(frames)):
        raise AssertionError('原帧顺序被改写')
    if len({row['session_id'] for row in frames}) != 1 or any(
            row['capture_time_domain'] != 'timestamp_domain.system_time' for row in frames):
        raise AssertionError('原会话或时间域不一致')
    reference_end = max(node['rgb_timestamp_ms'] for node in route['nodes'])
    queried = [row for row in frames if row['route_location'] is not None]
    if not queried or any(row['pose']['rgb_timestamp_ms'] <= reference_end for row in queried):
        raise AssertionError('路线引用了未来参考帧')
    if any(row['navigation']['actionable'] for row in queried):
        raise AssertionError('路线缺人体/空间证据仍可行动')
    if (any(row['task_direction']['task_status'] != 'unknown'
            or row['task_direction']['body_forward_anchor'] is not None for row in frames)
            or direction['declared']['accepted'] is not True
            or direction['same_epoch']['task_status'] != 'development_declared'
            or direction['changed_epoch']['reason'] != 'source_or_epoch_changed_reference_revoked'):
        raise AssertionError('任务参考来源、身体未知或epoch撤销不符')
    if not any(row['pose']['tracking'] == 'lost' and not row['pose_valid'] for row in frames):
        raise AssertionError('真实失位未撤销')
    if len({row['pose']['reference_epoch'] for row in frames}) < 2:
        raise AssertionError('参考系重建未进入共同入口')
    if (real[-2]['kind'] != 'tick' or real[-2]['pose_valid'] or real[-2]['route_valid']
            or real[-2]['pose_event']['reason'] != 'pose_expired_no_new_frame'
            or real[-1]['kind'] != 'revocation' or real[-1]['reason'] != 'subset_end'):
        raise AssertionError('无输入时效或子集结束未撤销')
    if not any(row['kind'] == 'revocation' and row['reason'] == 'source_paused' for row in paused):
        raise AssertionError('暂停源未撤销')
    if not any(row['kind'] == 'frame' and row['frame_id'] == 'f00004'
               and row['pose']['tracking'] == 'initializing' for row in paused):
        raise AssertionError('继续后没有等待新帧重新初始化')
    pause_text = [out for row in fixture for out in row['responses']
                  if out['type'] == 'guidance.event' and out['data']['text'] == '已暂停']
    if (len(pause_text) != 1 or fixture[-1]['stage'] != 'late_tick'
            or any(out['type'] == 'guidance.event' for row in fixture[-2:]
                   for out in row['responses'])):
        raise AssertionError('暂停确认或结束后的迟到提示失效')
    retry_first = [out for row in retry if row['stage'] == 'start'
                   for out in row['responses'] if out['type'] == 'guidance.event']
    retry_after = [out for row in retry if row['stage'] == 'fresh-4'
                   for out in row['responses'] if out['type'] == 'guidance.event']
    if (len(retry_first) != 1 or len(retry_after) != 1
            or retry_first[0]['data']['event_id'] == retry_after[0]['data']['event_id']
            or summary['retry_fixture']['retry_attempts'] != 2):
        raise AssertionError('控制器有界补发与取消ACK子链不符')
    display = rows(folder / 'dashboard_real.jsonl')
    fixture_display = rows(folder / 'dashboard_fixture.jsonl')
    if (sum(row['kind'] == 'frame' for row in display) != len(frames)
            or not any(row.get('type') == 'navigation' for row in display)
            or not any(row.get('type') == 'guidance' for row in fixture_display)):
        raise AssertionError('大屏负载缺画面、路线或控制事件')
    root = Path(__file__).resolve().parents[2]
    sources = {'runtime': Path(__file__).with_name('runtime.py'),
               'replay_runtime': Path(__file__).with_name('replay_runtime.py'),
               'replay_clock': Path(__file__).with_name('replay_clock.py'),
               'sensor_input': root / 'Main_Control/sensor_input/input.py',
               'sensor_producer': root / 'Main_Control/sensor_input/producer.py',
               'route_navigation': root / 'Main_Control/route_navigation/navigation.py',
               'task_direction': root / 'Main_Control/route_navigation/task_direction.py',
               'spatial_check': root / 'Main_Control/spatial_check/check.py',
               'guidance_control': root / 'Main_Control/guidance_control/control.py',
               'visualization_projection': root / 'AI_Visualization/View_Code/adapters/integration_projection.py',
               'fixture_decisions': root / 'Main_Control/integration/results/synthetic_control_sequence.json',
               'capture_manifest': Path(frames[0]['dashboard_frame']['imagePath']).parent.parent / 'capture.json',
               'route_package': Path(route_path)}
    source_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for name, path in sources.items()}
    recorded_hashes = summary.get('source_sha256')
    current_match = (all(source_hashes.get(key) == value for key, value in recorded_hashes.items())
                     if isinstance(recorded_hashes, dict) else None)
    status = ('software_replay_pass_current_sources' if current_match is True else
              'historical_replay_source_changed' if current_match is False else
              'historical_replay_no_source_snapshot')
    return {'schema': 'integration-runtime-validation.v1', 'status': status,
            'real_frames': len(frames), 'pose_states': dict(Counter(row['pose']['tracking'] for row in frames)),
            'route_queries_after_reference': len(queried), 'source_tick_revoked': True,
            'source_pause_recovered': True, 'fixture_pause_confirmation_once': True,
            'fixture_late_message_rejected': True, 'dashboard_real_rows': len(display),
            'fixture_bounded_retry': True,
            'dashboard_fixture_rows': len(fixture_display),
            'recorded_source_sha256': recorded_hashes,
            'current_source_sha256': source_hashes,
            'source_snapshot_current_match': current_match,
            'limits': '已有真实文件和独立合成fixture；非实时设备、正式空间批准或真实播放'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--route', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.folder, args.route)
    (args.folder / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

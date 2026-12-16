"""把已运行的真实位姿与独立合成控制轨迹转成大屏模块可消费的只读负载。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'AI_Visualization' / 'View_Code' / 'adapters'))
from integration_projection import guidance_from_message, pose_from_tracker  # noqa: E402


def real_payload(replay_path):
    replay = json.loads(Path(replay_path).read_text(encoding='utf-8'))
    if replay.get('schema') != 'integration-real-replay.v1':
        raise ValueError('真实回放版本不匹配')
    capture = Path(replay['source_capture'])
    items = []
    first = replay['frames'][0]['capture_timestamp_ms']
    for row in replay['frames']:
        png = capture / 'rgb' / f"{row['sample_id']}.png"
        if not png.is_file():
            raise FileNotFoundError(png)
        pose = row['pose_result']
        ttl = pose.get('valid_until_ms')
        remaining = ttl - row['capture_timestamp_ms'] if ttl is not None else None
        data = pose_from_tracker(pose, 'moving-rgbd-review',
                                 f"{row['session_id']}:{row['sample_id']}",
                                 remaining_ms=remaining if remaining and remaining > 0 else None)
        items.append({
            'replay_offset_ms': round(row['capture_timestamp_ms'] - first, 3),
            'original_capture_timestamp_ms': row['capture_timestamp_ms'],
            'original_capture_time_domain': row['capture_time_domain'],
            'frame': {'frameId': row['sample_id'], 'taskId': 'moving-rgbd-review',
                      'imagePath': str(png), 'sourceRunId': row['run_id'],
                      'sourceSessionId': row['session_id'], 'sourceStreamId': row['stream_id'],
                      'sourcePtsS': row['capture_timestamp_ms'] / 1000,
                      'sourceClock': row['capture_time_domain'],
                      'sourceHash': hashlib.sha256(png.read_bytes()).hexdigest()},
            'pose': data,
            'spatial_dependency': {'status': 'unknown', 'reason': row['space_reason']},
            'saved_route_navigation': row['saved_route_navigation'],
        })
    return {'schema': 'integration-dashboard-payload.v1', 'evidence': 'real_recorded_rgbd',
            'source_replay': str(Path(replay_path).resolve()),
            'session_id': replay['source_session'], 'original_time_domain': items[0]['original_capture_time_domain'],
            'transport_at_rule': '发送时刻；原采集时刻另存，不重读续期',
            'items': items, 'eof': replay['events'][-1] if replay['events'] else None}


def synthetic_payload(trace_path):
    trace = json.loads(Path(trace_path).read_text(encoding='utf-8'))
    if trace.get('schema') != 'integration-synthetic-control.v1':
        raise ValueError('合成控制轨迹版本不匹配')
    items = []
    for step in trace['trace']:
        incoming = step.get('input') or {}
        if incoming.get('type') == 'output.cancel.result':
            items.append({'stage': step['stage'], 'replay_offset_ms': step['timestamp_mono_ms'],
                          'guidance': guidance_from_message(incoming, 'synthetic-grid-review',
                                                            'synthetic-grid-truth-control-trace')})
        for message in step['outputs']:
            if message['type'] not in ('guidance.event', 'output.cancel', 'output.cancel.result'):
                continue
            items.append({'stage': step['stage'], 'replay_offset_ms': step['timestamp_mono_ms'],
                          'guidance': guidance_from_message(message, 'synthetic-grid-review',
                                                            'synthetic-grid-truth-control-trace')})
    return {'schema': 'integration-dashboard-payload.v1',
            'evidence': 'synthetic_grid_truth_fixture', 'source_trace': str(Path(trace_path).resolve()),
            'test_receiver': trace['test_receiver'], 'items': items}


def depth_guidance_payload(trace_path):
    trace = json.loads(Path(trace_path).read_text(encoding='utf-8'))
    if trace.get('schema') != 'integration-depth-guidance.v1':
        raise ValueError('深度直行撤销轨迹版本不匹配')
    items = []
    for step in trace['trace']:
        for message in step['outputs']:
            if message['type'] not in ('guidance.event', 'output.cancel'):
                continue
            items.append({'stage': step['stage'], 'guidance': guidance_from_message(
                message, 'synthetic-depth-review', 'synthetic-depth-decision-trace')})
    return {'schema': 'integration-dashboard-payload.v1',
            'evidence': 'synthetic_depth_straight_then_unknown_only',
            'source_trace': str(Path(trace_path).resolve()), 'items': items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-replay', type=Path, required=True)
    parser.add_argument('--synthetic-control', type=Path, required=True)
    parser.add_argument('--depth-guidance', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    real = real_payload(args.real_replay)
    synthetic = synthetic_payload(args.synthetic_control)
    files = [('real_dashboard_payload.json', real), ('synthetic_dashboard_payload.json', synthetic)]
    if args.depth_guidance:
        files.append(('depth_guidance_dashboard_payload.json', depth_guidance_payload(args.depth_guidance)))
    for name, value in files:
        (args.out_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('真实位姿帧', len(real['items']), '合成输出状态', len(synthetic['items']))


if __name__ == '__main__':
    main()

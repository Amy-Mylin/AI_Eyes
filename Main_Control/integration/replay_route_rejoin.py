"""目的地保留与回接门离线入口：真实RGB-D、合成控制、七帧空间各自留证。"""

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from route_rejoin import RouteTask
from navigation import load_capture_frame, load_route


ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / 'Scene_Capture/captures/20261109_165408'
ROUTE = ROOT / 'Main_Control/route_navigation/evidence/development_route.json'
SPACE_BASE = ROOT / 'Main_Control/spatial_check/results/closed-boundary-20261110/round5-full-regression'
ORACLE = ROOT / 'Main_Control/spatial_check/results/closed-boundary-20261110/round3-audit/oracle_cells_and_sources.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthetic_route():
    nodes = []
    for z in (0., 1., 2., 3., 4.):
        pose = np.eye(4)
        pose[2, 3] = z
        nodes.append({'T_route_camera': pose.tolist(), 'uv': [], 'des': [], 'z': []})
    return {'route_id': 'synthetic-rejoin', 'route_revision': 'synthetic-only',
            'source_capture': 'synthetic', 'record_session_id': 'reference',
            'reference_epoch': 1, 'nodes': nodes}


def synthetic_location(task, index, *, x=0., z=1.25, lost=False):
    nav = task.pipeline.route
    pose = np.eye(4)
    pose[0, 3], pose[2, 3] = x, z
    time = 1000 + 100 * index
    return {'source_capture': 'synthetic', 'run_id': 'synthetic-run', 'session_id': 'synthetic-session',
            'stream_id': 'synthetic-rgbd', 'frame_id': f'control-{index}', 'rgb_timestamp_ms': time,
            'clock': 'timestamp_domain.system_time', 'reference_epoch': 1,
            'coordinate_frame': 'rgb_optical_x_right_y_down_z_forward',
            'route_id': nav.route['route_id'], 'route_revision': nav.route['route_revision'],
            'route_anchor_id': nav.anchor_id, 'route_status': 'lost' if lost else 'localized',
            'reason': 'synthetic_localization_lost' if lost else 'synthetic_location',
            'T_route_camera': None if lost else pose.tolist(), 'valid_until_ms': None if lost else time + 700}


def synthetic_receipts(task, location, *, connected=True, reconnect=False):
    common = {key: location[key] for key in ('source_capture', 'run_id', 'session_id', 'stream_id', 'frame_id', 'clock')}
    receipt = {**common, 'route_reference_epoch': location['reference_epoch'],
               'route_id': location['route_id'], 'route_revision': location['route_revision'],
               'route_anchor_id': location['route_anchor_id'],
               'route_coordinate_frame': location['coordinate_frame'],
               'valid_until_ms': location['rgb_timestamp_ms'] + 80,
               'evidence_mode': 'synthetic_state', 'source_ref': 'synthetic-control-only'}
    spatial = {**receipt, 'connected_passage_valid': connected}
    vector = [0., 0., 1.]
    request = task.pipeline.route.reconnect_request(location)
    if request:
        vector = request['suggested_connection_direction']
        if reconnect:
            spatial.update(reconnect_path_valid=True, reconnect_request_id=request['request_id'],
                           target_segment_index=request['target_segment_index'],
                           target_route_position=request['target_route_position'],
                           from_route_position=request['from_route_position'],
                           connection_direction_route=request['suggested_connection_direction'])
    return {'body_forward_route': vector, 'body_evidence': receipt, 'spatial': spatial}


def synthetic_sequence():
    task = RouteTask(synthetic_route(), task_id='same-destination-task', destination='合成终点，仅测控制')
    rows = []
    def frame(stage, index, *, x=0., z=1.25, lost=False, connected=True, reconnect=False, mutate=None):
        location = synthetic_location(task, index, x=x, z=z, lost=lost)
        receipts = synthetic_receipts(task, location, connected=connected, reconnect=reconnect)
        if mutate:
            mutate(receipts)
        result = task.consume_location(location, **receipts)
        rows.append({'stage': stage, 'input_location': location, 'input_receipts': receipts, **result})
        return receipts
    frame('start', 0, z=.02)
    frame('progress', 1)
    frame('blocked_keep_destination', 2, connected=False)
    old = frame('deviated_same_frame_check', 3, x=.6, reconnect=True)
    frame('old_frame_receipt_refused', 4, x=.6, mutate=lambda r: r.update(spatial=copy.deepcopy(old['spatial'])))
    frame('old_request_with_new_frame_refused', 5, x=.6, reconnect=True,
          mutate=lambda r: r['spatial'].update(reconnect_request_id=old['spatial']['reconnect_request_id']))
    frame('wrong_target_refused', 6, x=.6, reconnect=True,
          mutate=lambda r: r['spatial'].update(target_route_position=[9, 9, 9]))
    frame('localization_lost', 7, lost=True)
    frame('fresh_reconnect_after_loss', 8, x=.6, reconnect=True)
    frame('back_on_original_segment', 9, x=.1)
    rows.append({'stage': 'pause', **task.control('pause', now_ms=1910)})
    frame('paused_frame_is_observation_only', 10)
    rows.append({'stage': 'resume', **task.control('resume', now_ms=2010)})
    frame('old_frame_after_resume_refused', 10)
    frame('fresh_frame_after_resume', 11)
    rows.append({'stage': 'earliest_deadline_revoked', 'task': task.tick(2180)})
    frame('fresh_after_expiry', 12)
    rows.append({'stage': 'end', **task.control('end', now_ms=2210)})
    frame('late_frame_after_end_refused', 13, x=.6, reconnect=True)
    rows.append({'stage': 'late_resume_after_end_refused', **task.control('resume', now_ms=2310)})
    expected = ['on_route', 'on_route', 'blocked', 'reconnecting', 'deviated', 'deviated', 'deviated',
                'lost', 'reconnecting', 'on_route', 'paused', 'paused', 'awaiting_evidence',
                'awaiting_evidence', 'on_route', 'lost', 'on_route', 'completed', 'completed', 'completed']
    assert [row['task']['phase'] for row in rows] == expected
    assert all(row['task']['task_id'] == task.task_id and row['task']['destination'] == task.destination for row in rows)
    assert all(row['task']['current_segment_index'] == 1 for row in rows[1:])
    assert not any(row['task']['live_actionable'] for row in rows)
    return {'evidence': 'synthetic_location_body_and_spatial_control_only', 'rows': rows,
            'limits': '全部位置、身体和空间回执均是合成控制；不是D435i真实通行或绕障证据。'}


def real_replay(limit=82, *, capture=CAPTURE, route_path=ROUTE):
    from runtime import IntegrationRuntime
    from input import SceneCaptureReplay
    capture, route_path = Path(capture), Path(route_path)
    manifest = json.loads((capture / 'capture.json').read_text(encoding='utf-8'))
    rows, files = [], {'capture_manifest': capture / 'capture.json', 'route_package': route_path}
    count = min(limit, len(manifest['samples']))
    for sample in manifest['samples'][:count]:
        for kind in ('rgb', 'depth'):
            files[f"{kind}:{sample['id']}"] = capture / kind / f"{sample['id']}.png"
    before = {key: sha(path) for key, path in files.items()}
    route = load_route(route_path)
    source = SceneCaptureReplay(capture)
    runtime = IntegrationRuntime(source_capture=capture.name, stream_id='d435i-rgbd',
                                 route=route, task_id='real-file-refusal',
                                 route_destination='开发路线末端，未实走', expected_session_id=source.session_id)
    packets = iter(source)
    for index in range(count):
        packet = next(packets)
        handled = runtime.handle_packet(packet)
        result = {'local_pose': handled['pose'], 'route_location': handled['route_location'],
                  'navigation': handled['navigation'], 'task': handled['route_task'],
                  'route_input_evidence': handled['route_input_evidence']}
        rows.append({'frame_id': handled['frame_id'], 'rgb_timestamp_ms': packet.meta['timestamps']['rgb_ms'],
                     'rgb_clock': packet.meta['timestamps']['rgb_clock'], **result})
    assert all(not row['task']['actionable'] for row in rows)
    if before != {key: sha(path) for key, path in files.items()}:
        raise RuntimeError('回放期间原RGB-D、路线或采集清单改变')
    end = runtime.handle_source_status({'state': 'subset_end'})
    return {'evidence': 'recorded_d435i_rgbd_without_body_or_passage_receipts',
            'source_sha256': before,
            'entry': 'IntegrationRuntime.handle_packet -> RouteTask.consume_location -> RouteNavigator.step',
            'frame_count': len(rows),
            'local_pose_counts': dict(Counter(row['local_pose']['tracking'] for row in rows)),
            'route_location_counts': dict(Counter(row['route_location']['route_status'] for row in rows if row['route_location'])),
            'route_reasons': dict(Counter(row['navigation']['reason'] for row in rows if row['navigation'])),
            'rows': rows, 'end': end,
            'limits': '真实正例仅为文件位姿/重定位；无实测身体朝向与完整直线连接通路，所有路线行动拒绝。'}


def seven_frame_spatial():
    # 复用公开SpatialEngine入口及逐格来源验证；七帧原数据本身为合成首交深度。
    from replay_spatial_decisions import run
    result = run(SPACE_BASE / 'frozen_events.jsonl', ORACLE)
    sequence = result['sequence']
    assert len(sequence) == 7
    assert all(row['raw_result']['movement_permission'] is False for row in sequence)
    return {'evidence': result['evidence'], 'source_sha256': result['source_sha256'],
            'sequence': [{'frame_id': row['source_frame_id'], 'action': row['action'],
                          'path_evidence_cells': row['path_evidence_cell_count'],
                          'movement_permission': row['raw_result']['movement_permission']} for row in sequence],
            'limits': '合成深度空间回归；未将左右绕行路径改称直线回接证明，未生成真实路线许可。'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=CAPTURE, help='真实RGB-D采集目录，默认使用项目内既有批次')
    parser.add_argument('--route', type=Path, default=ROUTE, help='开发路线包，默认使用项目内既有路线')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--real-limit', type=int, default=82)
    parser.add_argument('--skip-seven-frame', action='store_true')
    args = parser.parse_args()
    if args.real_limit < 77:
        raise ValueError('真实回放至少77帧以包含独立查询帧')
    if args.out_dir.exists():
        raise FileExistsError('使用新目录，保留旧验证证据')
    paths = {'task': Path(__file__).with_name('route_rejoin.py'), 'entry': Path(__file__),
             'runtime': Path(__file__).with_name('runtime.py'),
             'navigation': ROOT / 'Main_Control/route_navigation/navigation.py'}
    before = {key: sha(path) for key, path in paths.items()}
    outputs = {'synthetic_control': synthetic_sequence(),
               'real_rgbd_refusal': real_replay(args.real_limit, capture=args.capture, route_path=args.route)}
    if not args.skip_seven_frame:
        outputs['synthetic_seven_frame_space'] = seven_frame_spatial()
    if before != {key: sha(path) for key, path in paths.items()}:
        raise RuntimeError('运行期间源码改变，请从新目录复验')
    args.out_dir.mkdir(parents=True)
    for name, output in outputs.items():
        (args.out_dir / f'{name}.json').write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    summary = {'schema': 'route-rejoin-offline-validation.v1', 'source_sha256': before,
               'real_frame_count': outputs['real_rgbd_refusal']['frame_count'],
               'real_pose_counts': outputs['real_rgbd_refusal']['local_pose_counts'],
               'real_route_counts': outputs['real_rgbd_refusal']['route_location_counts'],
               'real_route_actions': 0, 'synthetic_sequence': [row['task']['phase'] for row in outputs['synthetic_control']['rows']],
               'seven_frame_checked': 'synthetic_seven_frame_space' in outputs,
               'live_actionable': False,
               'remaining': ['独立路线复走与偏离真值', '同帧实测身体朝向', '真实空间直线回接及近身连接证据',
                             '盒端实时联合负载', '实际声振取消与恢复', '佩戴行走和入口到达']}
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()

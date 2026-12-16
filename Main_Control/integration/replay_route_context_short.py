"""同批f00076–80短回放：有来源的合成身体方向叠加，近段缺测仍拒绝路线行动。"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from runtime import IntegrationRuntime
from input import SceneCaptureReplay
from navigation import load_route


ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / 'Scene_Capture/captures/20261109_165408'
ROUTE = ROOT / 'Main_Control/route_navigation/evidence/development_route.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    source = SceneCaptureReplay(CAPTURE)
    route = load_route(ROUTE)
    runtime = IntegrationRuntime(source_capture=CAPTURE.name, stream_id='d435i-rgbd',
                                 route=route, fixture_mode=True,
                                 expected_session_id=source.session_id)
    paths = {'runtime': ROOT / 'Main_Control/integration/runtime.py',
             'sensor_input': ROOT / 'Main_Control/sensor_input/input.py',
             'route_navigation': ROOT / 'Main_Control/route_navigation/navigation.py',
             'route_package': ROUTE, 'capture_manifest': CAPTURE / 'capture.json'}
    before = {name: sha(path) for name, path in paths.items()}
    rows = []
    for index, packet in enumerate(itertools.islice(source, 76, 81)):
        rgb_time = packet.meta['timestamps']['rgb_ms']
        evidence = {'source_capture': CAPTURE.name, 'run_id': packet.meta['run_id'],
                    'session_id': packet.meta['session_id'], 'stream_id': 'd435i-rgbd',
                    'frame_id': packet.meta['source']['sample_id'],
                    'clock': packet.meta['timestamps']['rgb_clock'],
                    'local_reference_epoch': 1,
                    'evidence_mode': 'synthetic',
                    'source': 'synthetic_body_direction_overlay_only',
                    'vector_anchor': [0, 0, 1], 'valid_until_ms': rgb_time + 100}
        if index == 2:
            evidence['frame_id'] = 'wrong-frame'
        if index == 3:
            evidence['local_reference_epoch'] = 2
        if index == 4:
            evidence['valid_until_ms'] = rgb_time
        result = runtime.handle_packet(packet, navigation_context={
            'schema': 'integration-route-context.v1', 'body_direction_evidence': evidence})
        rows.append({'source_frame_id': packet.meta['source']['sample_id'],
                     'source_rgb_frame_number': packet.meta['source']['rgb_frame'],
                     'source_rgb_timestamp_ms': rgb_time,
                     'source_clock': packet.meta['timestamps']['rgb_clock'],
                     'injected_body_evidence': evidence,
                     'pose_tracking': result['pose']['tracking'],
                     'local_reference_epoch': result['pose']['reference_epoch'],
                     'route_location': result['route_location'],
                     'route_input_evidence': result['route_input_evidence'],
                     'navigation': result['navigation'],
                     'missing_dependencies': result['missing_dependencies']})
    ended = runtime.handle_source_status({'state': 'subset_end'})
    if before != {name: sha(path) for name, path in paths.items()}:
        raise RuntimeError('短回放期间源码或来源改变')
    if (len(rows) != 5 or any(row['navigation']['actionable'] for row in rows)
            or rows[1]['route_input_evidence']['spatial_receipt']['connected_passage_valid']
            or any(row['route_input_evidence']['body_forward_route'] is not None for row in rows[2:])
            or ended['route_state'] != 'revoked'):
        raise AssertionError('同帧方向/空间拒绝或终态撤销不符')
    return {'schema': 'integration-route-context-real-short.v1',
            'evidence': 'real_recorded_rgbd_with_explicit_synthetic_body_negative_overlay',
            'source_session': source.session_id, 'frame_count': len(rows),
            'rows': rows, 'source_end': {'reason': ended['reason'],
                                       'route_state': ended['route_state']},
            'source_sha256': before,
            'limits': '当前手持开发路线近段未核/空间许可false；注入方向只测回执门，不算真实身体方向'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('目标结果已存在')
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'frames': result['frame_count'], 'reasons': [row['navigation']['reason'] for row in result['rows']],
                      'actions': sum(row['navigation']['actionable'] for row in result['rows'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()

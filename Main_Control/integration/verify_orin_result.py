"""只读核盒端回放来源与失效边界；不要求跨平台数值逐位一致。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PC_RESULT = ROOT / 'Main_Control/integration/results/moving_replay_with_route.json'
ZIP = ROOT / 'Main_Control/integration/bundles/control_stack_replay_20261109.zip'
CONFIG = ROOT / 'Main_Control/integration/bundles/replay_paths.json'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify(folder, expected):
    folder = Path(folder)
    result_path = folder / 'orin_replay_result.json'
    summary_path = folder / 'orin_replay_summary.json'
    if sha(result_path) != expected['result'] or sha(summary_path) != expected['summary']:
        raise ValueError('拉回结果与盒端回执 SHA-256 不符')
    if sha(ZIP) != expected['zip'] or sha(CONFIG) != expected['config']:
        raise ValueError('本地包或固定配置与盒端不一致')
    result = json.loads(result_path.read_text(encoding='utf-8'))
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    stdout = json.loads((folder / 'run.stdout').read_text(encoding='utf-8'))
    preflight = json.loads((folder / 'preflight.stdout').read_text(encoding='utf-8'))
    if (summary != stdout or preflight.get('files_verified') != 234
            or (folder / 'run.stderr').stat().st_size
            or (folder / 'preflight.stderr').stat().st_size):
        raise ValueError('盒端日志、摘要或预检不一致')
    pc = json.loads(PC_RESULT.read_text(encoding='utf-8'))
    rows, pc_rows = result['frames'], pc['frames']
    if (len(rows) != 112 or len(pc_rows) != 112 or summary['frames'] != 112
            or result['source_session'] != pc['source_session']
            or summary['source_session'] != pc['source_session']
            or result['source_sha256'] != pc['source_sha256']):
        raise ValueError('原批session、源码/数据哈希或帧数不一致')
    for index, (row, original) in enumerate(zip(rows, pc_rows)):
        keys = ('run_id', 'session_id', 'stream_id', 'sample_id', 'sequence',
                'rgb_frame_number', 'depth_frame_number', 'capture_timestamp_ms',
                'capture_time_domain', 'calibration_version')
        if any(row[key] != original[key] for key in keys):
            raise ValueError(f'第{index}帧来源或原时钟与电脑记录不一致')
        if row['pose_tracking'] == 'lost' and row['pose_evidence_valid_after_frame']:
            raise ValueError(f'第{index}帧位姿丢失后仍有效')
        navigation = row['saved_route_navigation']
        if navigation is not None and (navigation['actionable'] or navigation.get('live_actionable')):
            raise ValueError('开发路线无身体/通路证据却可行动')
    tracked = [row for row in rows if row['pose_tracking'] == 'tracking'
               and row['camera_position_anchor_m'] is not None
               and row['pose_result'].get('quality', {}).get('inliers', 0) > 0]
    nonidentity = [row for row in tracked if sum(v * v for v in row['camera_position_anchor_m']) > 0.000025]
    routes = [row for row in rows if row['saved_route_location'] is not None]
    localized = [row for row in routes if row['saved_route_location']['route_status'] == 'localized'
                 and row['saved_route_location'].get('T_route_camera') is not None
                 and row['saved_route_location'].get('quality', {}).get('inliers', 0) > 0]
    if not nonidentity or not localized:
        raise ValueError('盒端没有非恒等可信位姿或有意义路线定位')
    eof = result['events'][-1]
    if (eof['type'] != 'source.eof' or eof['pose_evidence_valid']
            or eof['route_state'] != 'revoked' or eof['space_state'] != 'revoked'
            or summary['route_actionable_count'] != 0 or summary['guidance_event_count'] != 0
            or summary['eof_revoked'] is not True):
        raise ValueError('EOF、路线或提示失效边界不符')
    return {'schema': 'integration-orin-replay-validation.v1',
            'status': 'orin_recorded_file_replay_pass', 'evidence': 'one_cpu_file_replay_on_orin',
            'source_session': result['source_session'], 'source_frame_time_match': 112,
            'source_code_data_hash_match': True, 'tracked_nonidentity_count': len(nonidentity),
            'localized_with_quality_count': len(localized),
            'pose_states': dict(Counter(row['pose_tracking'] for row in rows)),
            'route_states': dict(Counter(row['saved_route_location']['route_status'] for row in routes)),
            'route_query_count': len(routes), 'eof_revoked': True,
            'route_actionable_count': 0, 'guidance_event_count': 0,
            'dependencies': summary['dependencies'],
            'remote_sha256': expected,
            'cpu_settings': {'nice': 10, 'affinity_core': 7, 'OPENBLAS_NUM_THREADS': 1,
                             'OMP_NUM_THREADS': 1, 'MKL_NUM_THREADS': 1, 'NUMEXPR_NUM_THREADS': 1},
            'cache': {'files_inside_control_stack': expected['cache_files'],
                      'du_human': expected['cache_du']},
            'limits': '仅已有真实记录的盒端CPU文件回放；非新现场采集、实时负载、独立复走或实际声振'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--remote-result-sha', required=True)
    parser.add_argument('--remote-summary-sha', required=True)
    parser.add_argument('--remote-zip-sha', required=True)
    parser.add_argument('--remote-config-sha', required=True)
    parser.add_argument('--cache-files', type=int, required=True)
    parser.add_argument('--cache-du', required=True)
    args = parser.parse_args()
    expected = {'result': args.remote_result_sha, 'summary': args.remote_summary_sha,
                'zip': args.remote_zip_sha, 'config': args.remote_config_sha,
                'cache_files': args.cache_files, 'cache_du': args.cache_du}
    outcome = verify(args.folder, expected)
    path = args.folder / 'validation.json'
    path.write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(outcome, ensure_ascii=False))


if __name__ == '__main__':
    main()

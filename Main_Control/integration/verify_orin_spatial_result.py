"""核拉回的盒端七帧结果、日志、来源时钟与电脑同版范围。"""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path

from verify_spatial_guidance import verify as verify_core


ROOT = Path(__file__).resolve().parents[2]
PC = ROOT / 'Main_Control/integration/results/spatial_closed_boundary_http_final_20261110/result.json'
EVENTS = ROOT / 'Main_Control/spatial_check/results/closed-boundary-20261110/round5-full-regression/frozen_events.jsonl'
ORACLE = ROOT / 'Main_Control/spatial_check/results/closed-boundary-20261110/round3-audit/oracle_cells_and_sources.json'
ZIP = ROOT / 'Main_Control/integration/bundles/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a.zip'
CONFIG = ROOT / 'Main_Control/integration/bundles/spatial_fixture_paths_spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    folder = args.folder
    receipt = {'result': '0d96c5501d1fa7355e87c4eeda697e9c6cd42d19dc59d88f22758cca61ebfdba',
               'validation': 'dcb460c35fbe8b5b68e99f2d6f30ac7e3c040e7b3e63c8a90088da3f037640ec',
               'summary': '3c2a89ab9f364d308170ff6c86bc1911f51d4ed5d497b93ac359231bba1c4a0c',
               'zip': '6d0757b2df2e32b988e00d2603bd0c513c4b42944f37d5659fdf231dd7814ca4',
               'config': '00ce156149842629f6308ff78b8449f392b96f477c27f68a7f9dcb948717cd1b'}
    if any(sha(folder / f'{name}.json') != receipt[name] for name in ('result', 'validation', 'summary')):
        raise ValueError('拉回JSON与盒端SHA回执不符')
    if sha(ZIP) != receipt['zip'] or sha(CONFIG) != receipt['config']:
        raise ValueError('本地ZIP或配置与盒端同版不符')
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    stdout = json.loads(next(folder.glob('*_run.stdout')).read_text(encoding='utf-8'))
    preflight = json.loads(next(folder.glob('*_preflight.stdout')).read_text(encoding='utf-8'))
    if (summary != stdout or preflight['files_verified'] != 19
            or any(path.stat().st_size for path in folder.glob('*.stderr'))):
        raise ValueError('盒端运行、预检与stderr不一致')
    pc, nx = (json.loads(path.read_text(encoding='utf-8')) for path in (PC, folder / 'result.json'))
    checked = verify_core(folder, EVENTS, ORACLE)
    if (pc['source_sha256'] != nx['source_sha256']
            or summary['source_session'] != 'synthetic-session'
            or summary['production_movement_permission'] is not False
            or summary['real_audio_vibration'] is not False):
        raise ValueError('冻结代码/原图/session或许可证据不一致')
    for first, second in zip(pc['sequence'], nx['sequence']):
        for key in ('source_frame_id', 'action', 'original_frame_s', 'original_evaluation_s',
                    'original_sdk_timestamp_ms', 'original_sdk_timestamp_domain',
                    'replay_action_deadline_ms', 'path_evidence_cell_count'):
            if first[key] != second[key]:
                raise ValueError(f'盒端原时钟或状态分歧：{key}')
        if first['raw_result']['path_evidence_cells'] != second['raw_result']['path_evidence_cells']:
            raise ValueError('盒端路径格来源集合与电脑本轮结果不同')
        png = folder / f"preview_{second['source_frame_id']}.png"
        encoded = second['raw_result']['depth_preview'].partition(',')[2]
        if png.read_bytes() != base64.b64decode(encoded):
            raise ValueError('盒端预览副本与原结果不一致')
    outcomes = [row['action'] for row in nx['sequence']]
    result = {'schema': 'integration-orin-spatial-validation.v1',
              'status': 'orin_synthetic_first_hit_file_replay_pass',
              'source_session': summary['source_session'],
              'source_sha256_equal_pc': True, 'original_time_and_path_cells_equal_pc': True,
              'actions': outcomes, 'path_cells': checked['path_cells'],
              'guidance_events': checked['guidance_events'],
              'cancel_requests': checked['cancel_requests'],
              'production_movement_permission': False,
              'real_audio_vibration': False,
              'dependencies': summary['dependencies'],
              'remote_sha256': receipt,
              'limits': '单次Orin CPU合成文件回放；非相机实时、用户身体、真人通行或设备声振'}
    (folder / 'local_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

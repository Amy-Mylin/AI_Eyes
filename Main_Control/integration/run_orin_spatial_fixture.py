"""盒端一次CPU合成空间文件回放；只读七帧，不打开设备或输出声振。"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

from verify_orin_spatial_bundle import dependencies, verify_root
from replay_spatial_decisions import run, display_rows
from verify_spatial_guidance import verify
from adult_once import run as run_adult_once


EXPECTED_CONFIG_PARENT = Path('/home/mylin/Downloads/peizhi/control_stack')
EXPECTED_RELEASE_PARENT = Path('/home/mylin/Desktop/Eyes/control_stack/releases')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    if config_path.parent != EXPECTED_CONFIG_PARENT:
        raise ValueError('固定配置须位于peizhi/control_stack')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config.get('schema') != 'ai-eyes-spatial-fixture-paths.v1':
        raise ValueError('空间文件回放配置版本不符')
    root = Path(config['release_root']).resolve()
    if root.parent != EXPECTED_RELEASE_PARENT or root.name != config_path.stem.removeprefix('spatial_fixture_paths_'):
        raise ValueError('固定配置名与独立release目录不一致')
    manifest = verify_root(root)
    if manifest.get('release_id') != root.name:
        raise ValueError('包清单与release版本不一致')
    versions = dependencies()
    source = (root / config['events_relpath']).resolve()
    oracle = (root / config['oracle_relpath']).resolve()
    results_dir = (root / config['results_relpath']).resolve()
    if (not source.is_relative_to(root) or not oracle.is_relative_to(root)
            or not results_dir.is_relative_to(root)
            or config['events_relpath'] != manifest['events_relpath']
            or config['oracle_relpath'] != manifest['oracle_relpath']
            or config['results_relpath'] != 'results'):
        raise ValueError('固定配置越出release或与包清单不一致')
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = results_dir / f'spatial_fixture_{stamp}_{uuid.uuid4().hex[:6]}'
    result = run(source, oracle)
    out.mkdir(exist_ok=False)
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    rows = display_rows(result, out)
    with (out / 'dashboard.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    checked = verify(out, source, oracle)
    (out / 'validation.json').write_text(json.dumps(checked, ensure_ascii=False, indent=2), encoding='utf-8')
    adult = run_adult_once(source)
    (out / 'adult_once.json').write_text(json.dumps(adult, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {'schema': 'ai-eyes-orin-spatial-fixture-result.v1',
               'evidence': 'synthetic_first_hit_file_replay_on_orin',
               'source_session': manifest['source_session'],
               'engine_sha256': manifest['engine_sha256'],
               'actions': checked['actions'], 'path_cells': checked['path_cells'],
               'cancel_requests': checked['cancel_requests'],
               'production_movement_permission': False, 'real_audio_vibration': False,
               'dependencies': versions, 'result_dir': str(out),
               'adult_once': [{key: item[key] for key in
                               ('source_frame_id', 'normal_update_ms', 'normal_json_ms',
                                'action_candidate', 'verdict', 'original_z16_sha256')}
                              for item in adult['cases']],
               'limits': '合成原Z16、位姿、人体、任务及夹具回执；非真人通行或实时设备'}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    verify_root(root)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()

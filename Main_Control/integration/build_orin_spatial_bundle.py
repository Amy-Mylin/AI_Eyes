"""只打包冻结的七帧空间CPU文件链；不运行盒端或修改旧112帧包。"""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

from verify_orin_spatial_bundle import SCHEMA, verify_archive
from verify_spatial_guidance import verify as verify_pc


ROOT = Path(__file__).resolve().parents[2]
EVENT_DIR = ROOT / 'Main_Control/spatial_check/results/closed-boundary-20261110/round5-full-regression'
ORACLE = ROOT / 'Main_Control/spatial_check/results/closed-boundary-20261110/round3-audit/oracle_cells_and_sources.json'
PC_RESULT = ROOT / 'Main_Control/integration/results/spatial_runtime_z16_crossplatform_20261110'
DEST = Path(__file__).parent / 'bundles'
CODE = {
    'Main_Control/spatial_check/check.py': 'app/Main_Control/spatial_check/check.py',
    'Main_Control/spatial_check/engine.py': 'app/Main_Control/spatial_check/engine.py',
    'Main_Control/guidance_control/control.py': 'app/Main_Control/guidance_control/control.py',
    'Main_Control/integration/replay_spatial_decisions.py': 'app/Main_Control/integration/replay_spatial_decisions.py',
    'Main_Control/integration/probe_depth_decision_guidance.py': 'app/Main_Control/integration/probe_depth_decision_guidance.py',
    'Main_Control/integration/replay_clock.py': 'app/Main_Control/integration/replay_clock.py',
    'Main_Control/integration/verify_spatial_guidance.py': 'app/Main_Control/integration/verify_spatial_guidance.py',
    'Main_Control/integration/verify_orin_spatial_bundle.py': 'app/Main_Control/integration/verify_orin_spatial_bundle.py',
    'Main_Control/integration/run_orin_spatial_fixture.py': 'app/Main_Control/integration/run_orin_spatial_fixture.py',
    'Main_Control/integration/runtime.py': 'app/Main_Control/integration/runtime.py',
    'Main_Control/integration/adult_once.py': 'app/Main_Control/integration/adult_once.py',
    'Main_Control/sensor_input/input.py': 'app/Main_Control/sensor_input/input.py',
    'Main_Control/route_navigation/navigation.py': 'app/Main_Control/route_navigation/navigation.py',
    'Main_Control/route_navigation/task_direction.py': 'app/Main_Control/route_navigation/task_direction.py',
    'AI_Visualization/View_Code/adapters/integration_projection.py':
        'app/AI_Visualization/View_Code/adapters/integration_projection.py',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while part := stream.read(1024 * 1024):
            h.update(part)
    return h.hexdigest()


def build():
    pc = verify_pc(PC_RESULT, EVENT_DIR / 'frozen_events.jsonl', ORACLE)
    expected_engine = 'eac5b67e8402f7e34dee02e826bf4ba866356aca97611573398ec8c3d476ea47'
    if pc['source_sha256']['engine'] != expected_engine:
        raise ValueError('空间窄修复源码非当前冻结版')
    events = [json.loads(line) for line in (EVENT_DIR / 'frozen_events.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if len(events) != 7 or any(item['spatial_input']['session_id'] != events[0]['spatial_input']['session_id']
                               for item in events):
        raise ValueError('七帧同会话夹具不完整')
    sources = [(ROOT / source, target, 'code') for source, target in CODE.items()]
    source_data = 'data/spatial_fixture'
    sources.append((EVENT_DIR / 'frozen_events.jsonl', f'{source_data}/frozen_events.jsonl', 'event_manifest'))
    sources.append((ORACLE, f'{source_data}/oracle_cells_and_sources.json', 'frozen_closed_boundary_oracle'))
    for index, item in enumerate(events, 1):
        name = item['spatial_input']['depth']['png']
        if name != f'f{index}.png':
            raise ValueError('七帧原图名称或顺序不符')
        sources.append((EVENT_DIR / name, f'{source_data}/{name}', 'original_z16'))
    if len(sources) != 24 or any(not path.is_file() for path, _, _ in sources):
        raise ValueError('小包源码或七帧原图缺失')
    files = [{'path': target, 'bytes': path.stat().st_size,
              'sha256': digest(path), 'role': role} for path, target, role in sources]
    frozen = {entry['path']: entry['sha256'] for entry in files}
    source_revision = hashlib.sha256(json.dumps(
        sorted(frozen.items()), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()[:12]
    release = f'spatial_closed_boundary_20261110_eac5b67e_{source_revision}'
    cross = {'engine': 'app/Main_Control/spatial_check/engine.py',
             'check': 'app/Main_Control/spatial_check/check.py',
             'guidance_control': 'app/Main_Control/guidance_control/control.py',
             'validator': 'app/Main_Control/integration/probe_depth_decision_guidance.py',
             'clock': 'app/Main_Control/integration/replay_clock.py',
             'projection': 'app/AI_Visualization/View_Code/adapters/integration_projection.py',
             'integration': 'app/Main_Control/integration/replay_spatial_decisions.py',
             'runtime': 'app/Main_Control/integration/runtime.py',
             'sensor_input': 'app/Main_Control/sensor_input/input.py',
             'events': f'{source_data}/frozen_events.jsonl'}
    cross['oracle'] = f'{source_data}/oracle_cells_and_sources.json'
    if any(pc['source_sha256'][name] != frozen[target] for name, target in cross.items()):
        raise ValueError('待部署源码与已验电脑空间结果不一致')
    for index in range(1, 8):
        if pc['source_sha256'][f'depth:f{index}'] != frozen[f'{source_data}/f{index}.png']:
            raise ValueError('原始Z16已变化')
    manifest = {'schema': SCHEMA, 'evidence': 'synthetic_first_hit_fixture',
                'release_id': release,
                'source_session': events[0]['spatial_input']['session_id'],
                'engine_sha256': expected_engine,
                'events_relpath': f'{source_data}/frozen_events.jsonl',
                'oracle_relpath': f'{source_data}/oracle_cells_and_sources.json',
                'pc_result_sha256': digest(PC_RESULT / 'result.json'),
                'pc_validation_sha256': digest(PC_RESULT / 'validation.json'),
                'files': files}
    DEST.mkdir(exist_ok=True)
    archive = DEST / f'{release}.zip'
    config_path = DEST / f'spatial_fixture_paths_{release}.json'
    sidecar = DEST / (archive.name + '.sha256')
    manifest_path = DEST / f'{release}_manifest.json'
    report_path = DEST / f'{release}_build.json'
    if any(path.exists() for path in (archive, config_path, sidecar, manifest_path, report_path)):
        raise FileExistsError('同一release标识已存在，拒绝覆盖；先核成员差异')
    with tempfile.NamedTemporaryFile(dir=DEST, suffix='.tmp', prefix=release, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, 'w') as zipped:
            for path, target, role in sources:
                zipped.write(path, target,
                             compress_type=zipfile.ZIP_STORED if role == 'original_z16' else zipfile.ZIP_DEFLATED)
            zipped.writestr('bundle_manifest.json', json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                                                               separators=(',', ':')), compress_type=zipfile.ZIP_DEFLATED)
        verify_archive(temporary_path)
        if any(digest(path) != frozen[target] for path, target, _ in sources):
            raise RuntimeError('打包期间源码或原Z16变化')
        os.link(temporary_path, archive)  # 同名已出现时原子失败，不覆盖已有版本。
    finally:
        temporary_path.unlink(missing_ok=True)
    config = {'schema': 'ai-eyes-spatial-fixture-paths.v1',
              'release_root': f'/home/mylin/Desktop/Eyes/control_stack/releases/{release}',
              'events_relpath': manifest['events_relpath'], 'results_relpath': 'results'}
    config['oracle_relpath'] = manifest['oracle_relpath']
    with config_path.open('x', encoding='utf-8') as file:
        file.write(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    with sidecar.open('x', encoding='ascii') as file:
        file.write(f'{digest(archive)}  {archive.name}\n')
    with manifest_path.open('x', encoding='utf-8') as file:
        file.write(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    report = {'schema': 'ai-eyes-spatial-fixture-build.v1',
              'status': 'local_bundle_verified_not_uploaded_or_run_on_orin',
              'archive': str(archive), 'archive_bytes': archive.stat().st_size,
              'archive_sha256': digest(archive), 'config': str(config_path),
              'config_sha256': digest(config_path), 'files': len(files),
              'original_z16_frames': 7, 'source_session': manifest['source_session'],
              'engine_sha256': expected_engine,
              'release_root': config['release_root'],
              'peizhi_path': f'/home/mylin/Downloads/peizhi/control_stack/spatial_fixture_paths_{release}.json'}
    with report_path.open('x', encoding='utf-8') as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


if __name__ == '__main__':
    print(json.dumps(build(), ensure_ascii=False))

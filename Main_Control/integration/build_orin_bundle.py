"""从冻结PC证据打包最小 Orin CPU 文件回放；不运行算法或连接盒端。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

from verify_orin_bundle import MANIFEST_NAME, SCHEMA, verify_archive
from verify_real_result import verify as verify_pc_result


ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / 'Scene_Capture/captures/20261109_165408'
ROUTE = ROOT / 'Main_Control/route_navigation/evidence/development_route.json'
BASELINE = ROOT / 'Main_Control/integration/results/moving_replay_with_route.json'
BUNDLES = Path(__file__).resolve().parent / 'bundles'

CODE = {
    'Main_Control/integration/replay_real.py': 'app/Main_Control/integration/replay_real.py',
    'Main_Control/integration/replay_clock.py': 'app/Main_Control/integration/replay_clock.py',
    'Main_Control/integration/verify_orin_bundle.py': 'app/Main_Control/integration/verify_orin_bundle.py',
    'Main_Control/integration/run_orin_replay.py': 'app/Main_Control/integration/run_orin_replay.py',
    'Main_Control/sensor_input/input.py': 'app/Main_Control/sensor_input/input.py',
    'Main_Control/route_navigation/navigation.py': 'app/Main_Control/route_navigation/navigation.py',
    'Main_Control/guidance_control/control.py': 'app/Main_Control/guidance_control/control.py',
    'Main_Control/spatial_check/check.py': 'app/Main_Control/spatial_check/check.py',
}


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build():
    verify_pc_result(BASELINE)  # 只核旧结果与当前源码/数据哈希，不重算位姿。
    baseline = json.loads(BASELINE.read_text(encoding='utf-8'))
    capture = json.loads((CAPTURE / 'capture.json').read_text(encoding='utf-8'))
    route = json.loads(ROUTE.read_text(encoding='utf-8'))
    samples = capture.get('samples')
    if (not isinstance(samples, list) or len(samples) != 112
            or CAPTURE.name != route.get('source_capture')
            or route.get('status') != 'development_recorded'
            or route.get('verified_navigation_routes') != 0
            or route.get('body_path_verified') is not False):
        raise ValueError('采集批次或路线身份与开发记录不符')
    ids = [item['id'] for item in samples]
    if len(ids) != len(set(ids)) or ids[0] != 'f00000' or ids[-1] != 'f00111':
        raise ValueError('原始112帧身份或顺序不符')
    if any(node['frame_id'] not in ids for node in route['nodes']):
        raise ValueError('路线参考帧不在原采集批次')
    for name, raw in (('capture', capture), ('route', route)):
        serialized = json.dumps(raw, ensure_ascii=False)
        if any(marker in serialized for marker in ('E:\\', 'C:\\', 'E:/', 'C:/')):
            raise ValueError(f'{name} 内容有Windows绝对路径')
    sources = [(ROOT / src, dest, 'code') for src, dest in CODE.items()]
    capture_relpath = f'data/captures/{CAPTURE.name}'
    sources.append((CAPTURE / 'capture.json', f'{capture_relpath}/capture.json', 'capture_manifest'))
    sources.append((ROUTE, 'data/routes/development_route.json', 'route_package'))
    for sample_id in ids:
        for stream in ('rgb', 'depth'):
            sources.append((CAPTURE / stream / f'{sample_id}.png',
                            f'{capture_relpath}/{stream}/{sample_id}.png', 'recorded_frame'))
    if len(sources) != 234 or any(not source.is_file() for source, _, _ in sources):
        raise ValueError('最小源码/路线/112对原图不完整')
    files = [{'path': dest, 'bytes': source.stat().st_size,
              'sha256': hash_file(source), 'role': role}
             for source, dest, role in sources]
    source_map = {
        'sensor_input': 'app/Main_Control/sensor_input/input.py',
        'route_navigation': 'app/Main_Control/route_navigation/navigation.py',
        'spatial_check': 'app/Main_Control/spatial_check/check.py',
        'guidance_control': 'app/Main_Control/guidance_control/control.py',
        'integration': 'app/Main_Control/integration/replay_real.py',
        'replay_clock': 'app/Main_Control/integration/replay_clock.py',
        'capture_manifest': f'{capture_relpath}/capture.json',
        'route_package': 'data/routes/development_route.json',
    }
    hashes = {item['path']: item['sha256'] for item in files}
    if any(baseline['source_sha256'][name] != hashes[path] for name, path in source_map.items()):
        raise ValueError('当前源码/数据已偏离冻结PC回放')
    manifest = {'schema': SCHEMA, 'evidence': 'recorded_offline_replay_only',
                'source_capture': CAPTURE.name, 'source_session': baseline['source_session'],
                'route_id': route['route_id'], 'route_revision': route['route_revision'],
                'route_record_session': route['record_session_id'],
                'route_reference_frames': [node['frame_id'] for node in route['nodes']],
                'route_body_path_verified': False,
                'capture_relpath': capture_relpath,
                'route_relpath': 'data/routes/development_route.json',
                'pc_baseline_sha256': hash_file(BASELINE),
                'runtime': {'python_min': '3.10', 'imports': ['numpy', 'cv2', 'PIL'],
                            'device_sdk_required': False, 'gpu_required': False,
                            'same_numeric_output_required': False},
                'files': files}
    BUNDLES.mkdir(parents=True, exist_ok=True)
    archive_path = BUNDLES / 'control_stack_replay_20261109.zip'
    with tempfile.NamedTemporaryFile(dir=BUNDLES, prefix='control_stack_', suffix='.tmp', delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, 'w') as archive:
            for source, dest, role in sources:
                compression = zipfile.ZIP_STORED if role == 'recorded_frame' else zipfile.ZIP_DEFLATED
                archive.write(source, dest, compress_type=compression)
            archive.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                                                       separators=(',', ':')), compress_type=zipfile.ZIP_DEFLATED)
        verify_archive(temporary_path)
        if any(hash_file(source) != hashes[dest] for source, dest, _ in sources):
            raise RuntimeError('打包期间原文件变化，拒绝发布')
        os.replace(temporary_path, archive_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    config = {'schema': 'ai-eyes-orin-replay-paths.v1',
              'module_root': '/home/mylin/Desktop/Eyes/control_stack',
              'capture_relpath': capture_relpath,
              'route_relpath': 'data/routes/development_route.json',
              'results_relpath': 'results'}
    config_path = BUNDLES / 'replay_paths.json'
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest_path = BUNDLES / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    archive_sha = hash_file(archive_path)
    (BUNDLES / (archive_path.name + '.sha256')).write_text(
        f'{archive_sha}  {archive_path.name}\n', encoding='ascii')
    result = {'schema': 'ai-eyes-orin-replay-build.v1', 'archive': str(archive_path),
              'archive_bytes': archive_path.stat().st_size, 'archive_sha256': archive_sha,
              'config': str(config_path), 'config_bytes': config_path.stat().st_size,
              'manifest': str(manifest_path), 'file_count': len(files),
              'recorded_rgb_frames': 112, 'recorded_depth_frames': 112,
              'source_capture': CAPTURE.name, 'source_session': baseline['source_session'],
              'route_id': route['route_id'], 'route_record_session': route['record_session_id'],
              'pc_baseline_sha256': manifest['pc_baseline_sha256'],
              'status': 'local_package_verified_not_deployed_or_run_on_orin'}
    (BUNDLES / 'build_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(build(), ensure_ascii=False))


if __name__ == '__main__':
    main()

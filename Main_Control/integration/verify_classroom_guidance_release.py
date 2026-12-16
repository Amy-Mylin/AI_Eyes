"""只读核正式教室包源码与两项原生库；不启采集、麦克风或输出服务。"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import sys


RAY = 'app/Main_Control/spatial_check/libconnected_bypass_rays.so'
RGB = 'app/Main_Control/spatial_check/contract_candidate/librgb_projection.so'
ENTRY = 'app/Main_Control/spatial_check/contract_candidate/run_live_contract.py'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while data := stream.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def verify(release):
    if not release.is_absolute():
        raise ValueError('正式发布目录必须是绝对路径')
    release = release.resolve(strict=True)
    manifest_path = release / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = manifest.get('files')
    if (manifest.get('schema') != 'classroom-guidance-source-bundle.v1' or
            manifest.get('entry') != ENTRY or not isinstance(files, list) or
            not files):
        raise ValueError('正式教室包清单版本、入口或成员无效')
    paths = []
    for item in files:
        name = item.get('path')
        digest = item.get('sha256')
        if not isinstance(name, str):
            raise ValueError('清单成员路径无效')
        safe = PurePosixPath(name)
        if (not name or '\\' in name or ':' in name or safe.is_absolute() or
                '..' in safe.parts or not isinstance(digest, str) or
                len(digest) != 64):
            raise ValueError(f'清单成员路径或SHA无效：{name}')
        source = (release / name).resolve(strict=True)
        if not source.is_relative_to(release) or not source.is_file():
            raise ValueError(f'清单成员缺失或越界：{name}')
        if sha256(source) != digest:
            raise ValueError(f'清单成员SHA不符：{name}')
        paths.append(name)
    if len(paths) != len(set(paths)) or ENTRY not in paths:
        raise ValueError('清单成员重复或正常入口缺失')
    source_sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if (source_sha != manifest.get('source_sha256') or
            release.name != 'classroom_guidance_' + source_sha[:12]):
        raise ValueError('源码总SHA或冻结目录名不符')
    native = {}
    for name in (RAY, RGB):
        path = release / name
        if not path.is_file():
            raise FileNotFoundError(f'正式原生库缺失：{name}')
        native[name] = sha256(path)
    spatial = release / 'app/Main_Control/spatial_check'
    contract = spatial / 'contract_candidate'
    route = release / 'app/Main_Control/route_navigation'
    sys.path[:0] = [str(contract), str(spatial), str(route)]
    rays = importlib.import_module('connected_bypass_native')
    visual = importlib.import_module('native_visual')
    for module in (rays, visual):
        if not Path(module.__file__).resolve().is_relative_to(release):
            raise ValueError(f'原生包装模块意外来自包外：{module.__name__}')
    _, ray_backend = rays.private_inspector(workers=4, channels_only=True)
    rgb_backend = visual.NativeVisualMap().backend
    if ray_backend != 'native_rays_4workers_channels':
        raise RuntimeError(f'射线检查退回非原生后端：{ray_backend}')
    if rgb_backend != 'native_exact_projection':
        raise RuntimeError(f'彩深投影退回非原生后端：{rgb_backend}')
    return {'release': str(release), 'manifest_sha256': sha256(manifest_path),
            'source_sha256': source_sha, 'files_verified': len(files),
            'entry': str(release / ENTRY), 'native_sha256': native,
            'ray_backend': ray_backend, 'rgb_backend': rgb_backend,
            'device_started': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = {'schema': 'classroom-guidance-install-check.v1',
              'status': 'failed', 'requested_release': str(args.release)}
    try:
        result.update(verify(args.release))
        result['status'] = 'passed'
    except Exception as error:
        result['error'] = f'{type(error).__name__}:{error}'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()

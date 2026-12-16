"""只读核七帧空间回放小包；不运行相机、空间算法或播放器。"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile


SCHEMA = 'ai-eyes-spatial-fixture-bundle.v2'
LEGACY_SCHEMA = 'ai-eyes-spatial-fixture-bundle.v1'


def sha(stream):
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def check(manifest):
    files = manifest.get('files')
    release = manifest.get('release_id')
    if (manifest.get('schema') not in (SCHEMA, LEGACY_SCHEMA)
            or manifest.get('evidence') != 'synthetic_first_hit_fixture'
            or not isinstance(release, str) or not release.startswith('spatial_closed_boundary_20261110_eac5b67e_')
            or not isinstance(files, list)):
        raise ValueError('空间小包版本或证据类型不符')
    names = []
    for item in files:
        name = item['path']
        path = PurePosixPath(name)
        if ('\\' in name or ':' in name or path.is_absolute() or '..' in path.parts
                or not isinstance(item.get('bytes'), int) or item['bytes'] < 0
                or not isinstance(item.get('sha256'), str) or len(item['sha256']) != 64):
            raise ValueError('包内路径、长度或哈希无效')
        names.append(name)
    expected = 19 if manifest['schema'] == LEGACY_SCHEMA else 24
    if len(names) != len(set(names)) or len(files) != expected:
        raise ValueError('空间小包必需代码/七帧数据不完整或重复')
    if manifest['schema'] == SCHEMA and not {
            'app/Main_Control/integration/runtime.py',
            'app/Main_Control/integration/adult_once.py',
            'app/Main_Control/sensor_input/input.py',
            'app/Main_Control/route_navigation/navigation.py',
            'app/Main_Control/route_navigation/task_direction.py',
    }.issubset(names):
        raise ValueError('v2正常入口与成人两帧诊断源码缺失')
    return files


def verify_root(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'bundle_manifest.json').read_text(encoding='utf-8'))
    for item in check(manifest):
        path = (root / item['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != item['bytes']:
            raise ValueError(f"包内文件缺失或越界：{item['path']}")
        with path.open('rb') as stream:
            if sha(stream) != item['sha256']:
                raise ValueError(f"包内文件SHA不符：{item['path']}")
    return manifest


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or 'bundle_manifest.json' not in names:
            raise ValueError('压缩包清单缺失或路径重复')
        manifest = json.loads(archive.read('bundle_manifest.json'))
        files = check(manifest)
        if set(names) != {item['path'] for item in files} | {'bundle_manifest.json'}:
            raise ValueError('压缩包有清单外文件或缺件')
        for item in files:
            info = archive.getinfo(item['path'])
            if info.file_size != item['bytes']:
                raise ValueError(f"长度不符：{item['path']}")
            with archive.open(info) as stream:
                if sha(stream) != item['sha256']:
                    raise ValueError(f"SHA不符：{item['path']}")
    return manifest


def dependencies():
    if sys.version_info < (3, 10):
        raise RuntimeError('需要Python3.10或更新')
    versions = {'python': sys.version.split()[0]}
    for name in ('numpy', 'PIL', 'cv2'):
        module = importlib.import_module(name)
        versions[name] = module.__version__
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--root', type=Path)
    where.add_argument('--archive', type=Path)
    parser.add_argument('--check-deps', action='store_true')
    args = parser.parse_args()
    manifest = verify_root(args.root) if args.root else verify_archive(args.archive)
    out = {'schema': manifest['schema'], 'files_verified': len(manifest['files']),
           'source_session': manifest['source_session'], 'engine_sha256': manifest['engine_sha256']}
    if args.check_deps:
        out['dependencies'] = dependencies()
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()

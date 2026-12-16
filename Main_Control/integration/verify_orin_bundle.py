"""只读核部署包/解包文件与依赖；不会打开相机或运行回放。"""

import argparse
import hashlib
import importlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath


MANIFEST_NAME = 'bundle_manifest.json'
SCHEMA = 'ai-eyes-offline-replay-bundle.v1'


def sha256_stream(stream):
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def safe_name(name):
    path = PurePosixPath(name)
    if not name or '\\' in name or ':' in name or path.is_absolute() or '..' in path.parts:
        raise ValueError(f'包内路径无效：{name}')
    return name


def check_manifest(manifest):
    if manifest.get('schema') != SCHEMA or manifest.get('evidence') != 'recorded_offline_replay_only':
        raise ValueError('部署包版本或证据类型不符')
    files = manifest.get('files')
    if not isinstance(files, list) or len(files) != 234:
        raise ValueError('部署包须为6个已核源码、2个部署脚本、112对图像、采集清单和路线包')
    names = [safe_name(item['path']) for item in files]
    if len(names) != len(set(names)):
        raise ValueError('部署包路径重复')
    for item in files:
        if (not isinstance(item.get('bytes'), int) or item['bytes'] < 0
                or not isinstance(item.get('sha256'), str) or len(item['sha256']) != 64):
            raise ValueError('文件长度或哈希无效')
    return files


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or MANIFEST_NAME not in names:
            raise ValueError('压缩包清单缺失或存在重复路径')
        manifest = json.loads(archive.read(MANIFEST_NAME))
        files = check_manifest(manifest)
        expected = {item['path'] for item in files} | {MANIFEST_NAME}
        if set(names) != expected:
            raise ValueError('压缩包有缺件或清单外文件')
        for item in files:
            info = archive.getinfo(item['path'])
            if info.file_size != item['bytes']:
                raise ValueError(f"文件大小不符：{item['path']}")
            with archive.open(info) as stream:
                if sha256_stream(stream) != item['sha256']:
                    raise ValueError(f"文件 SHA-256 不符：{item['path']}")
    return manifest


def verify_root(root):
    root = Path(root).resolve()
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding='utf-8'))
    files = check_manifest(manifest)
    for item in files:
        path = (root / item['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != item['bytes']:
            raise ValueError(f"解包文件缺失、越界或大小不符：{item['path']}")
        with path.open('rb') as stream:
            if sha256_stream(stream) != item['sha256']:
                raise ValueError(f"解包文件 SHA-256 不符：{item['path']}")
    return manifest


def check_deps():
    if sys.version_info < (3, 10):
        raise RuntimeError('需要 Python 3.10 或更新版本')
    versions = {'python': sys.version.split()[0]}
    for name in ('numpy', 'cv2', 'PIL'):
        try:
            module = importlib.import_module(name)
        except Exception as error:
            raise RuntimeError(f'{name} 当前解释器不可导入：{error}') from error
        versions[name] = module.__version__
    cv2 = sys.modules['cv2']
    missing = [name for name in ('imread', 'ORB_create', 'BFMatcher', 'solvePnPRansac',
                                'solvePnPRefineLM', 'projectPoints', 'erode')
               if not hasattr(cv2, name)]
    if missing:
        raise RuntimeError(f'OpenCV 缺路线回放 API：{missing}')
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument('--archive', type=Path)
    location.add_argument('--root', type=Path)
    parser.add_argument('--check-deps', action='store_true')
    args = parser.parse_args()
    manifest = verify_archive(args.archive) if args.archive else verify_root(args.root)
    result = {'schema': manifest['schema'], 'files_verified': len(manifest['files']),
              'source_capture': manifest['source_capture'], 'route_id': manifest['route_id']}
    if args.check_deps:
        result['dependencies'] = check_deps()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

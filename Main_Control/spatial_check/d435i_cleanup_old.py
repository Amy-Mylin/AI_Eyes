"""只清理已逐文件校验迁移的 D435i 旧副本；保留新结果和系统文件。"""

import hashlib
import json
from pathlib import Path


PAIRS = (
    (Path('/home/mylin/Desktop/Eyes/peizi/d435i'),
     Path('/home/mylin/Desktop/Eyes/d435i/results'), 9),
    (Path('/home/mylin/Downloads/peizhi/d435i'),
     Path('/home/mylin/Desktop/Eyes/d435i/vendor/artifacts'), 9),
)
REPORT = Path('/home/mylin/Desktop/Eyes/d435i/results/migration-cleanup-20261110.json')


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    if REPORT.exists():
        raise RuntimeError('清理报告已存在，拒绝重复执行')
    rows = []
    for old_root, new_root, count in PAIRS:
        if (not old_root.is_dir() or old_root.is_symlink()
                or old_root.resolve() != old_root
                or not new_root.is_dir() or new_root.is_symlink()
                or new_root.resolve() != new_root):
            raise RuntimeError(f'目录边界异常：{old_root}')
        sources = sorted(path for path in old_root.rglob('*') if path.is_file())
        if len(sources) != count:
            raise RuntimeError(f'旧目录文件数改变：{old_root}，实际 {len(sources)}')
        for source in sources:
            if source.is_symlink() or not source.resolve().is_relative_to(old_root):
                raise RuntimeError(f'旧文件路径异常：{source}')
            target = new_root / source.relative_to(old_root)
            if (not target.is_file() or target.is_symlink()
                    or not target.resolve().is_relative_to(new_root)):
                raise RuntimeError(f'新文件缺失或路径异常：{target}')
            old_hash, new_hash = digest(source), digest(target)
            if old_hash != new_hash:
                raise RuntimeError(f'SHA-256 不一致：{source}')
            rows.append(dict(source=str(source), target=str(target), sha256=old_hash))
    report = dict(schema='d435i-migration-cleanup.v1', status='verified_before_delete',
                  files=rows)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    try:
        for row in rows:
            Path(row['source']).unlink()
        for old_root, _, _ in PAIRS:
            for directory in sorted((p for p in old_root.rglob('*') if p.is_dir()),
                                    key=lambda p: len(p.parts), reverse=True):
                directory.rmdir()
            old_root.rmdir()
        report['status'] = 'deleted_verified_old_copies'
    except Exception as error:
        report['status'] = 'partial_delete_needs_review'
        report['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(dict(status=report['status'], files=len(rows), report=str(REPORT)),
                         ensure_ascii=False))


if __name__ == '__main__':
    main()

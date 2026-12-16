"""只读验证唯一生产者文件模式；不会导入盒端 owner 或启动设备。"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

try:
    from .input import ReplayClock, SharedInput
    from .producer import from_scene_capture
except ImportError:
    from input import ReplayClock, SharedInput
    from producer import from_scene_capture


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file', type=Path, required=True)
    p.add_argument('--summary', type=Path)
    p.add_argument('--ndjson', action='store_true')
    a = p.parse_args()
    source = from_scene_capture(a.file)
    counts = Counter()
    replay_clock = ReplayClock()
    first = None
    last = None

    def consume(packet):
        nonlocal first, last
        first = first or packet.meta
        last = packet.meta
        counts['frames'] += 1
        counts['temporal_valid'] += packet.meta['validity']['temporal']
        counts['depth_geometry_valid'] += packet.meta['validity']['depth_geometry']
        counts['cross_pixel_valid'] += packet.meta['validity']['cross_pixel']
        counts['imu_present'] += packet.meta['imu_status'] == 'present'
        if a.ndjson:
            print(json.dumps(replay_clock.observe(packet).meta, ensure_ascii=False, allow_nan=False))

    bus = SharedInput(source)
    bus.subscribe(consume)
    status = bus.run()
    root = Path(__file__).resolve().parent
    snapshot = root / 'evidence' / 'producer-source'
    summary = {'source_kind': 'owner_file', 'mode': 'file', 'file_batch': str(a.file),
        'counts': dict(counts), 'first_original_timestamps': first['timestamps'] if first else None,
        'last_original_timestamps': last['timestamps'] if last else None,
        'status': status, 'runtime': {'python': sys.version.split()[0],
            'numpy': np.__version__, 'opencv': cv2.__version__},
        'source_hashes': {'capture_json_sha256': sha256(a.file / 'capture.json'),
            'input_py_sha256': sha256(root / 'input.py'),
            'producer_py_sha256': sha256(root / 'producer.py'),
            'owner_hook_py_sha256': sha256(root / 'owner_hook.py'),
            'owner_integration_patch_sha256': sha256(root / 'owner_integration.patch'),
            **{path.name: sha256(path) for path in snapshot.iterdir() if path.is_file()}}}
    if a.summary:
        a.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    if not a.ndjson:
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""同一抽样输入对照原 live_update.py 内 RayFusion 与 v1，静止批次检查误清空。"""
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
from surface_v1 import SurfaceV1

base = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('legacy_ray_fusion_v2', base / 'evidence/legacy_ray_fusion_v2.py')
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
OldRayFusion = legacy.RayFusion


def compare(capture_id):
    folder = base / 'captures' / capture_id
    meta = json.loads((folder / 'result.json').read_text(encoding='utf8'))
    rows = {r['version']: r for r in meta['frames']}
    old, new = OldRayFusion((240, 320)), SurfaceV1((240, 320))
    old_removed = new_removed = live = 0
    export_rows = {}
    export_path = base / 'evidence/surface_v1/frames.jsonl'
    if capture_id == '20261109_213545_dynamic' and export_path.exists():
        export_rows = {r['sample']: r for r in (json.loads(s) for s in export_path.read_text(encoding='utf8').splitlines())}
    last_epoch = None
    for path in sorted((folder / 'samples').glob('*.npz')):
        row = rows[int(path.stem[1:])]
        status = row['status']
        epoch = export_rows.get(path.name, {}).get('epoch', 1)
        if last_epoch is not None and epoch != last_epoch:
            old, new = OldRayFusion((240, 320)), SurfaceV1((240, 320))
        last_epoch = epoch
        if status in ('PREVIEW', 'WARMUP'):
            old, new = OldRayFusion((240, 320)), SurfaceV1((240, 320))
            continue
        if status == 'FROZEN':
            old.history = []; old.evidence.fill(0); new.freeze()
            continue
        d = np.load(path)['depth'][::2, ::2].astype(np.float32) * meta['depth_scale']
        c = cv2.imread(str(path.with_suffix('.jpg')))[::2, ::2]
        old_removed += old.update(d, c)[0]
        new_removed += len(new.update(d, c, frame_id=row['frame'], timestamp_s=row['capture_epoch'],
                                     raw_timestamp_ms=row['depth_timestamp_ms']).clear_events)
        live += 1
    return {'capture_id': capture_id, 'same_sample_live_frames': live,
            'old_v2_removed_pixel_events': old_removed, 'new_v1_confirmed_pixel_events': new_removed,
            'interpretation': 'counts are repeated pixel events; not independent cleared area or false-positive rate'}


data = [compare('20261109_185537_dynamic'), compare('20261109_213545_dynamic')]
(base / 'evidence/surface_v1/same_sample_comparison.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
print(json.dumps(data, ensure_ascii=False))

"""对本轮真实导出做边界检查，不替代现场验收。"""
import json
from pathlib import Path
import numpy as np

p = Path(__file__).resolve().parent / 'evidence/surface_v1'
rows = [json.loads(s) for s in (p / 'frames.jsonl').read_text(encoding='utf8').splitlines()]
meta = json.loads((p / 'manifest.json').read_text(encoding='utf8'))
moving = json.loads((p / 'moving_165408.json').read_text(encoding='utf8'))
comparison = json.loads((p / 'same_sample_comparison.json').read_text(encoding='utf8'))
assert len(rows) == 504 and {r['state'] for r in rows} == {'WARMUP','PREVIEW','LIVE','FROZEN'}
assert sum(r['reset_boundary'] for r in rows) == 5
assert all(r['after_current'] == 0 for r in rows if r['state'] == 'FROZEN')
assert any(r['state'] == 'LIVE' and r['after_current'] > 0 and r['after_unknown'] > 0 for r in rows)
assert moving['fixed_reference_check']['accepted_current_surfaces'] == 0
assert len(moving['samples']) == 112
assert moving['fixed_reference_check']['rejected_real_samples'] == 112
assert len(moving['orb_fixed_reference_checks']) == 112
assert any(x['motion_px'] is not None and x['motion_px'] > 2 for x in moving['orb_fixed_reference_checks'])
assert meta['db3_camera_info']['depth']['value']['fx'] > 300
assert meta['array_shape_yx'] == [240, 320] and meta['pixel_stride_xy'] == [2, 2]
assert all(r['original_timestamp_domain']['depth'] == 'System Time' for r in rows)
assert any(a['state'] == 'FROZEN' and b['state'] == 'LIVE' and a['epoch'] == b['epoch'] and b['after_current'] > 0
           for a, b in zip(rows, rows[1:]))
assert comparison[0]['new_v1_confirmed_pixel_events'] < comparison[0]['old_v2_removed_pixel_events']
a = np.load(p / 'clear_events.npz')
assert len(a['x']) == meta['clear_events'] > 0
assert np.all(a['cleared_z_end_m'] > a['cleared_z_start_m'])
assert np.all(a['cleared_z_end_m'] < np.min(a['proof_raw_depth_m'], axis=1))
assert np.all(a['new_depth_m'] > a['old_depth_m'])
assert np.all(a['confirm_timestamp_s'] > a['old_wall_timestamp_s'])
assert np.all(a['old_frame_id'] < a['confirm_frame_id'])
assert np.all(np.diff(a['proof_frame_ids'], axis=1) > 0)
assert np.all(np.diff(a['proof_raw_depth_timestamps_ms'], axis=1) > 0)
assert np.all(np.abs(a['proof_raw_depth_m'][:, -1] - a['new_depth_m']) < .025 + .005*a['proof_raw_depth_m'][:, -1])
for view in meta['views']:
    snapshot = np.load(p / (Path(view['sample']).stem + '.npz'))
    mask = snapshot['cleared_interval']
    assert np.all(snapshot['current_clear_end_m'][mask] > snapshot['current_clear_start_m'][mask])
    assert np.all(snapshot['current_clear_end_m'][mask] < snapshot['surface_depth_m'][mask])
batches = [json.loads(s) for s in (p / 'clear_events.jsonl').read_text(encoding='utf8').splitlines()]
assert sum(b['count'] for b in batches) == len(a['x'])
for b in batches:
    sl = slice(b['offset'], b['offset'] + b['count'])
    assert np.all(a['epoch'][sl] == b['epoch'])
    r = next(r for r in rows if r['sample'] == b['sample'])
    assert r['state'] == 'LIVE' and r['epoch'] == b['epoch']
q = next(b for b in batches if b['sample'] == 'f01858.npz')
sl = slice(q['offset'], q['offset'] + q['count'])
roi = (a['x'][sl] > 75) & (a['x'][sl] < 160) & (a['y'][sl] > 75) & (a['y'][sl] < 200)
assert roi.sum() >= 100 and np.median(a['new_depth_m'][sl][roi]) > np.median(a['old_depth_m'][sl][roi]) + .1
print(json.dumps({'real_samples': len(rows), 'moving_samples': len(moving['samples']),
                  'resets': sum(r['reset_boundary'] for r in rows), 'clear_events': len(a['x']),
                  'f01858_roi_confirmed': int(roi.sum()),
                  'f01858_roi_old_depth_median_m': float(np.median(a['old_depth_m'][sl][roi])),
                  'f01858_roi_new_depth_median_m': float(np.median(a['new_depth_m'][sl][roi]))}, ensure_ascii=False))

"""用空间模块的几何真值生成器，实际调用连续空间引擎回放。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control' / 'spatial_check'))
from engine import SpatialEngine  # noqa: E402
from test_engine import event  # noqa: E402


def run(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = SpatialEngine()
    center = [(-0.2, 0.2, 2.0, 2.12, 0.8)]
    side_blocked = center + [(0.2, 0.8, 1.75, 2.3, 0.8)]
    cases = [('straight', (), False), ('center_blocked', center, False),
             ('side_detour', center, True), ('side_blocked', side_blocked, False),
             ('restored', center, True)]
    source_path = out_dir / 'events.jsonl'
    result_path = out_dir / 'spatial_results.jsonl'
    summary = []
    with source_path.open('w', encoding='utf-8') as source, result_path.open('w', encoding='utf-8') as results:
        for number, (label, boxes, shifted) in enumerate(cases, 1):
            spec, pose, task, image = event(number, boxes, shifted)
            file_name = f'depth_f{number}.png'
            Image.fromarray(image).save(out_dir / file_name)
            spec['depth']['png'] = file_name
            spec['depth']['source'] = f'synthetic geometry truth {label}'
            payload = {'label': label, 'spatial_input': spec, 'pose': pose, 'task': task,
                       'geometry_boxes_m': boxes, 'synthetic': True}
            source.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')
            result = engine.update(spec, out_dir, pose, task)
            results.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
            summary.append({'label': label, 'source_frame_id': spec['source_frame_id'],
                            'action_candidate': result['action_candidate'], 'verdict': result['verdict'],
                            'reason': result['reason'], 'map_reference_epoch': result.get('map_reference_epoch'),
                            'movement_permission': result['movement_permission'],
                            'candidate_path_xz_m': result['candidate_path_xz_m']})
    return {'schema': 'integration-synthetic-space.v1', 'evidence': 'synthetic_geometry_truth',
            'source_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in {
                'engine': ROOT / 'Main_Control/spatial_check/engine.py',
                'check': ROOT / 'Main_Control/spatial_check/check.py',
                'fixture': ROOT / 'Main_Control/spatial_check/test_engine.py',
                'events': source_path, 'results': result_path}.items()},
            'events_file': str(source_path), 'results_file': str(result_path), 'sequence': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out_dir.resolve())
    (args.out_dir / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print([row['action_candidate'] for row in result['sequence']])


if __name__ == '__main__':
    main()

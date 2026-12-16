"""生成明确标为合成的离线消费样例；无设备访问。"""

import json
from pathlib import Path

from PIL import Image

from check import inspect
from test_check import scene, settings


def main():
    folder = Path(__file__).parent / 'example_synthetic'
    folder.mkdir(exist_ok=True)
    Image.fromarray(scene([(-0.42, -0.35, 1.8, 2.15, 1.7),
                           (0.35, 0.42, 1.8, 2.15, 1.7)])).save(folder / 'depth_z16.png')
    spec = settings('depth_z16.png')
    spec['evidence_type'] = 'synthetic_first_hit_z16'
    spec['depth']['source'] = 'synthetic two-side obstacle ray cast, no real sensor'
    spec['intrinsics']['source'] = 'synthetic pinhole, no real stream'
    spec['camera_to_world']['source'] = 'synthetic fixed mount'
    spec['body'].update(source='synthetic provisional example',
                        width_source='synthetic provisional', height_source='synthetic provisional',
                        depth_source='synthetic provisional', clearance_source='synthetic provisional')
    spec['scope']['source'] = 'synthetic finite corridor'
    (folder / 'input.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf-8')
    result = inspect(spec, folder)
    (folder / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(result['verdict'], folder)


if __name__ == '__main__':
    main()

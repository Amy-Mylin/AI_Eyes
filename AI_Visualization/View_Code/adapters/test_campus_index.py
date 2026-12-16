"""核新增轻量索引仍指向有来源的模块资产。"""

import hashlib
import json
import tempfile
from pathlib import Path
import unittest

from build_campus_index import DEFAULT_MANIFEST, ROOT, build


class CampusIndexTests(unittest.TestCase):
    def test_existing_assets_and_additional_location(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'published'
            catalog = build(DEFAULT_MANIFEST, output)
            self.assertEqual(len(catalog['assets']), 2)
            route = next(item for item in catalog['assets'] if item['kind'] == 'route')
            scene = next(item for item in catalog['assets'] if item['kind'] == 'scene')
            self.assertEqual(route['cameraPathLengthM'], 0.0938)
            self.assertEqual(len(route['pointsXZ']), 4)
            self.assertFalse(route['bodyPathVerified'])
            self.assertEqual(scene['files']['color']['count'], 112)
            self.assertEqual(scene['files']['depth']['count'], 112)
            self.assertEqual(scene['files']['pose']['count'], 112)
            self.assertEqual(scene['files']['gaussian']['count'], 2)
            index = json.loads((output / f"frame-index-{scene['id']}.json").read_text(
                encoding='utf-8'))
            self.assertEqual(len(index['frames']), 112)
            self.assertEqual(len(index['models']), 2)
            self.assertEqual([item['vertices'] for item in index['models']],
                             [198170, 195233])
            self.assertGreater(index['frames'][0]['validPercent'], 0)
            self.assertTrue((output / f"depth-previews/{scene['id']}/f00000.png").is_file())
            preview = output / 'previews' / f"{scene['id']}.jpg"
            self.assertEqual(hashlib.sha256(preview.read_bytes()).hexdigest(),
                             scene['previewSha256'])

            extra = json.loads(DEFAULT_MANIFEST.read_text(encoding='utf-8'))
            extra['locations'] = [{
                'id': 'batch-gs-1794383138677-move',
                'name': '现场采集批次 gs_1794383138677_move',
                'note': '地点尚未核实',
            }]
            extra['assets'] = []
            summary = ROOT / 'Scene_Capture/captures/gs_1794383138677_move/summary.json'
            image = ROOT / 'Scene_Capture/captures/gs_1794383138677_move/preview.jpg'
            extra['assets'].append({
                'id': 'scene-gs-move', 'locationId': 'batch-gs-1794383138677-move',
                'kind': 'scene', 'title': '现场采集批次预览',
                'note': '按原始批次归档',
                'sourcePath': str(summary.relative_to(ROOT)).replace('\\', '/'),
                'sourceSha256': hashlib.sha256(summary.read_bytes()).hexdigest(),
                'previewPath': str(image.relative_to(ROOT)).replace('\\', '/'),
                'previewSha256': hashlib.sha256(image.read_bytes()).hexdigest(),
            })
            path = Path(folder) / 'new-index.json'
            path.write_text(json.dumps(extra, ensure_ascii=False), encoding='utf-8')
            added = build(path, Path(folder) / 'new-published')
            self.assertEqual(len(added['locations']), 1)
            self.assertEqual(len(added['assets']), 1)
            self.assertTrue((Path(folder) / 'new-published/previews/scene-gs-move.jpg').is_file())
            extra['assets'][-1]['sourceSha256'] = '0' * 64
            path.write_text(json.dumps(extra), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                build(path, Path(folder) / 'rejected')


if __name__ == '__main__':
    unittest.main()

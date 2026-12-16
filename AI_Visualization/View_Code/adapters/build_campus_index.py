"""从模块现有文件生成小型校园资料索引；不复制路线包或原始采集。"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / 'AI_Visualization/方案讨论/校园路线场景索引源-v1.json'
DEFAULT_OUTPUT = ROOT / 'AI_Visualization/素材/campus'
ROUTE_ROOT = ROOT / 'Main_Control/route_navigation'
SCENE_ROOT = ROOT / 'Scene_Capture/captures'
POSE_ROOT = ROOT / 'Main_Control/integration/results'
IDENTIFIER = re.compile(r'^[a-z0-9][a-z0-9-]{0,79}$')


def read_source(relative, allowed, expected_hash):
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        raise ValueError('来源路径和SHA-256必须完整')
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(allowed.resolve()) or not path.is_file():
        raise ValueError('资料必须位于对应模块允许的目录内')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash.lower():
        raise ValueError(f'来源SHA-256不匹配：{relative}')
    return path, data


def build(manifest_path=DEFAULT_MANIFEST, output=DEFAULT_OUTPUT):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('schema') != 'campus-source-index.v1':
        raise ValueError('索引源版本不支持')
    locations = manifest.get('locations')
    assets = manifest.get('assets')
    if not isinstance(locations, list) or not isinstance(assets, list):
        raise ValueError('地点和资料清单无效')
    places = {}
    for item in locations:
        key = item.get('id')
        if not isinstance(key, str) or not IDENTIFIER.fullmatch(key) or key in places:
            raise ValueError('地点编号重复或无效')
        if not item.get('name') or not item.get('note'):
            raise ValueError('地点名称或来源说明缺失')
        places[key] = dict(id=key, name=item['name'], note=item['note'])
    output = Path(output)
    public = []
    ids = set()
    preview_copies = []
    for asset in assets:
        key = asset.get('id')
        kind = asset.get('kind')
        if (not isinstance(key, str) or not IDENTIFIER.fullmatch(key)
                or key in ids or asset.get('locationId') not in places
                or kind not in ('route', 'scene')
                or not asset.get('title') or not asset.get('note')):
            raise ValueError('资料编号、地点或类别无效')
        ids.add(key)
        source, content = read_source(
            asset.get('sourcePath'),
            ROUTE_ROOT if kind == 'route' else SCENE_ROOT,
            asset.get('sourceSha256'),
        )
        common = {
            'id': key, 'locationId': asset['locationId'], 'kind': kind,
            'title': asset['title'], 'note': asset['note'],
            'sourcePath': asset['sourcePath'],
            'sourceSha256': asset['sourceSha256'].lower(),
        }
        if kind == 'route':
            route = json.loads(content)
            if (route.get('schema_version') != 1
                    or route.get('status') != 'development_recorded'
                    or route.get('verified_navigation_routes') != 0
                    or not isinstance(route.get('nodes'), list)
                    or len(route['nodes']) < 2):
                raise ValueError('路线包不是已核开发路线')
            common.update(
                routeId=route['route_id'],
                sourceCapture=route['source_capture'],
                revision=route.get('route_revision'),
                cameraPathLengthM=route['camera_path_length_m'],
                bodyPathVerified=route['body_path_verified'],
                pointsXZ=[
                    [node['T_route_camera'][0][3], node['T_route_camera'][2][3]]
                    for node in route['nodes']
                ],
            )
        else:
            summary = json.loads(content)
            preview_path, preview = read_source(
                asset.get('previewPath'), SCENE_ROOT, asset.get('previewSha256'),
            )
            if (preview_path.parent != source.parent
                    or not preview.startswith(b'\xff\xd8\xff')
                    or summary.get('mode') not in ('replay', 'live')):
                raise ValueError('场景预览与来源批次不匹配')
            batch = asset.get('captureBatch')
            if batch:
                capture_path = (SCENE_ROOT / batch / 'capture.json').resolve()
                if not capture_path.is_relative_to(SCENE_ROOT.resolve()):
                    raise ValueError('采集批次路径无效')
                _, capture_bytes = read_source(
                    str(capture_path.relative_to(ROOT)), SCENE_ROOT,
                    asset.get('captureManifestSha256'),
                )
                capture = json.loads(capture_bytes)
                frame_count = len(capture['samples'])
                counts = summary['counts']
                if summary['mode'] != 'replay' or sum(
                        counts.get(name, 0) for name in
                        ('initializing', 'tracking', 'lost')) != frame_count:
                    raise ValueError('高斯回放帧数与关联采集批次不一致')
                scene_frames = [
                    json.loads(line)['frame']
                    for line in (source.parent / 'frames.jsonl').read_text(
                        encoding='utf-8').splitlines() if line
                ]
                if scene_frames != [sample['id'] for sample in capture['samples']]:
                    raise ValueError('高斯预览逐帧来源与原采集批次不一致')
                rgb_count = len(list((SCENE_ROOT / batch / 'rgb').glob('*.png')))
                depth_count = len(list((SCENE_ROOT / batch / 'depth').glob('*.png')))
                if rgb_count != frame_count or depth_count != frame_count:
                    raise ValueError('RGB/深度原始文件数量与批次清单不一致')
                _, pose_bytes = read_source(
                    asset.get('posePath'), POSE_ROOT, asset.get('poseSha256'),
                )
                pose_result = json.loads(pose_bytes)
                if (pose_result.get('frame_count') != frame_count
                        or not pose_result.get('source_session', '').startswith(batch + ':')
                        or pose_result['frames'][0]['sample_id'] != capture['samples'][0]['id']
                        or pose_result['frames'][-1]['sample_id'] != capture['samples'][-1]['id']):
                    raise ValueError('位姿记录与采集批次不对应')
            else:
                rgb_count = depth_count = 0
            model_count = len(list(source.parent.glob('epoch-*.ply')))
            details_url = None
            if batch:
                details_url = f'/campus/frame-index-{key}.json'
                frame_index = []
                depth_output = output / 'depth-previews' / key
                depth_output.mkdir(parents=True, exist_ok=True)
                scale = capture['depth_scale_m']
                for sequence, (sample, pose_row) in enumerate(
                        zip(capture['samples'], pose_result['frames'])):
                    frame_id = sample['id']
                    if (pose_row.get('sample_id') != frame_id
                            or pose_row.get('session_id') != pose_result['source_session']
                            or pose_row.get('rgb_frame_number') != sample['rgb_frame']
                            or pose_row.get('depth_frame_number') != sample['depth_frame']):
                        raise ValueError('位姿中间帧与同批RGB-D帧号或session不一致')
                    depth_file = SCENE_ROOT / batch / 'depth' / f'{frame_id}.png'
                    raw = np.asarray(Image.open(depth_file)).astype(np.uint16)
                    if raw.shape != (capture['depth']['height'], capture['depth']['width']):
                        raise ValueError('Z16尺寸与原采集配置不一致')
                    valid = (raw != 0) & (raw != 65535)
                    meters = raw.astype(np.float32) * scale
                    valid &= (meters > 0.1) & (meters < 8)
                    values = meters[::2, ::2]
                    visible = valid[::2, ::2]
                    ratio = np.clip((values - 0.3) / 3.7, 0, 1)
                    image = np.empty((*values.shape, 3), dtype=np.uint8)
                    image[:] = [90, 96, 105]
                    image[visible, 0] = (225 - 165 * ratio[visible]).astype(np.uint8)
                    image[visible, 1] = (145 - 50 * ratio[visible]).astype(np.uint8)
                    image[visible, 2] = (68 + 160 * ratio[visible]).astype(np.uint8)
                    Image.fromarray(image, 'RGB').save(
                        depth_output / f'{frame_id}.png', optimize=True,
                    )
                    frame_index.append({
                        'id': frame_id, 'sequence': sequence,
                        'rgbFrame': sample['rgb_frame'],
                        'depthFrame': sample['depth_frame'],
                        'rgbTimestampMs': sample['rgb_timestamp_ms'],
                        'depthTimestampMs': sample['depth_timestamp_ms'],
                        'clock': sample['depth_clock'],
                        'validPercent': round(100 * np.count_nonzero(valid) / valid.size, 1),
                        'medianDepthM': round(float(np.median(meters[valid])), 3)
                        if np.any(valid) else None,
                        'tracking': pose_row['pose_tracking'],
                        'reason': pose_row['pose_reason'],
                        'referenceEpoch': pose_row['pose_reference_epoch'],
                        'positionM': pose_row['camera_position_anchor_m']
                        if pose_row['pose_tracking'] == 'tracking' else None,
                        'quality': pose_row['pose_result'].get('quality'),
                        'rgbSha256': hashlib.sha256(
                            (SCENE_ROOT / batch / 'rgb' / f'{frame_id}.png').read_bytes()).hexdigest(),
                        'depthSha256': hashlib.sha256(depth_file.read_bytes()).hexdigest(),
                    })
                models = []
                for model in sorted(source.parent.glob('epoch-*.ply')):
                    with model.open('rb') as stream:
                        header = stream.read(1024).split(b'end_header')[0]
                    vertex = re.search(rb'element vertex (\d+)', header)
                    if (not vertex or not all(
                            name in header for name in
                            (b'f_dc_0', b'opacity', b'scale_0', b'rot_0'))):
                        raise ValueError('PLY缺少已核高斯参数或顶点数')
                    models.append({
                        'name': model.name, 'bytes': model.stat().st_size,
                        'vertices': int(vertex.group(1)),
                        'sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
                        'url': f'/api/campus/{key}/model/{model.stem}',
                    })
                (output / f'frame-index-{key}.json').write_text(
                    json.dumps({
                        'schema': 'campus-frame-index.v1',
                        'assetId': key, 'captureBatch': batch,
                        'captureManifestSha256': asset['captureManifestSha256'],
                        'poseSha256': asset['poseSha256'],
                        'depthScaleM': scale,
                        'depthPreviewRangeM': [0.3, 4.0],
                        'frames': frame_index, 'models': models,
                    }, ensure_ascii=False), encoding='utf-8',
                )
            common.update(
                captureBatch=batch or source.parent.name,
                sceneBatch=source.parent.name,
                previewUrl=f'/campus/previews/{key}.jpg',
                previewSha256=asset['previewSha256'].lower(),
                mode=summary['mode'],
                counts=summary['counts'],
                virtualShiftM=summary.get('virtual_shift_m'),
                detailsUrl=details_url,
                files={
                    'color': {'count': rgb_count, 'path': f'Scene_Capture/captures/{batch}/rgb'},
                    'depth': {'count': depth_count, 'path': f'Scene_Capture/captures/{batch}/depth'},
                    'pose': {'count': len(pose_result['frames']) if batch else 0,
                             'path': asset.get('posePath')},
                    'gaussian': {'count': model_count,
                                 'path': asset['sourcePath'].rsplit('/', 1)[0] + '/epoch-*.ply'},
                },
            )
            preview_copies.append((preview_path, key))
        public.append(common)
    (output / 'previews').mkdir(parents=True, exist_ok=True)
    for path, key in preview_copies:
        shutil.copyfile(path, output / 'previews' / f'{key}.jpg')
    catalog = {
        'schema': 'campus-display-index.v1',
        'locations': list(places.values()),
        'assets': public,
    }
    (output / 'catalog.json').write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8',
    )
    return catalog


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    catalog = build(args.manifest, args.out_dir)
    print('已核地点', len(catalog['locations']), '资料', len(catalog['assets']))

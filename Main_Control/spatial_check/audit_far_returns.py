"""只在离线对照层试算远回波射线；生产空间结论保持原样。"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from check import count_free_rays, inspect


ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / 'results' / 'volume_capture_20261112'
REVIEW = CAPTURE / 'review'
OUTPUT = CAPTURE / 'far_return_audit'
STAGES = ('空地', '宽', '窄', '后方阻挡', '恢复')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_z16(path, shape):
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode not in ('I', 'I;16') or image.size != shape[::-1]:
            raise ValueError(f'原始 Z16 PNG 尺寸或格式不匹配: {path}')
        raw = np.asarray(image)
    if raw.dtype.kind not in 'iu' or raw.min() < 0 or raw.max() > 65535:
        raise ValueError(f'原始 Z16 像素越界: {path}')
    return raw


def rays_for_mask(raw, mask, spec, analysis_height):
    intr = spec['intrinsics']
    pose = np.asarray(spec['camera_to_world']['matrix'], dtype=float)
    scale = spec['depth']['scale_m']
    yy, xx = np.indices(raw.shape)
    depth = raw[mask].astype(float) * scale
    camera = np.stack(((xx[mask] - intr['cx']) * depth / intr['fx'],
                       (yy[mask] - intr['cy']) * depth / intr['fy'], depth), axis=0)
    world = pose[:3, :3] @ camera + pose[:3, 3:4]
    scope = spec['scope']
    rows = round((scope['far_m'] - scope['near_m']) / scope['cell_m'])
    cols = round((scope['right_m'] - scope['left_m']) / scope['cell_m'])
    return count_free_rays(*world, mask, pose, intr, scope,
                           analysis_height, rows, cols)


def experimental_layer(spec, raw, original):
    scale = spec['depth']['scale_m']
    depth = raw.astype(float) * scale
    representable = (raw != 0) & (raw != 65535) & (depth > 0.1)
    near = representable & (depth < 8.0)
    extended = representable
    near_rays = rays_for_mask(raw, near, spec, original['analysis_height_m'])
    recorded_rays = np.asarray(original['ray_counts'], dtype=np.int32)
    if not np.array_equal(near_rays, recorded_rays):
        raise ValueError('同帧近回波射线与原 check.inspect 结果不一致')
    experimental_rays = rays_for_mask(raw, extended, spec, original['analysis_height_m'])
    if np.any(experimental_rays < near_rays):
        raise ValueError('额外远回波不应移除原近回波射线')

    floor = np.asarray(original['floor_returns_per_third'])
    obstacle = np.asarray(original['obstacle_returns'])
    original_grid = np.asarray(original['grid'])
    hypothetical = original_grid.copy()
    full_floor = np.all(floor >= 1, axis=2)
    full_height = np.all(experimental_rays >= 1, axis=(0, 3))
    age = spec['evaluation_monotonic_s'] - spec['frame_monotonic_s']
    fresh = 0 <= age <= spec['max_age_s']
    new_observed = (original_grid == '未知') & full_floor & full_height & (obstacle == 0) & fresh
    hypothetical[new_observed] = '已观测'
    if np.any(hypothetical[original_grid == '受阻'] != '受阻'):
        raise ValueError('实验层改变了真实近障格')
    if np.any(new_observed & ~full_floor):
        raise ValueError('实验层在无地面返回处伪造已观测')
    if not np.array_equal(obstacle, np.asarray(original['obstacle_returns'])):
        raise ValueError('近障返回被改动')
    if original['movement_permission'] is not False:
        raise ValueError('实验对照不得处理已有移动许可')
    return {
        'experimental_far_ray_counts': (experimental_rays - near_rays).tolist(),
        'hypothetical_grid': hypothetical.tolist(),
        'new_height_subcells_with_far_rays': int(np.count_nonzero((near_rays == 0) &
                                                                  (experimental_rays > 0))),
        'new_height_bins_with_far_rays': int(np.count_nonzero(np.any(
            (near_rays == 0) & (experimental_rays > 0), axis=3))),
        'unknown_cells_with_all_height_gaps_filled': int(np.count_nonzero(
            (original_grid == '未知') & np.any(near_rays < 1, axis=(0, 3)) & full_height)),
        'new_hypothetical_observed_cells': int(np.count_nonzero(new_observed)),
        'original_counts': {name: int(np.count_nonzero(original_grid == name))
                            for name in ('已观测', '受阻', '未知')},
        'hypothetical_counts': {name: int(np.count_nonzero(hypothetical == name))
                                for name in ('已观测', '受阻', '未知')},
        'near_blocked_cells_preserved': int(np.count_nonzero(original_grid == '受阻')),
        'missing_floor_cells_not_filled': int(np.count_nonzero((original_grid == '未知') & ~full_floor)),
        'far_return_pixels': int(np.count_nonzero(extended & ~near)),
        'production_verdict': original['verdict'],
        'production_movement_permission': original['movement_permission'],
        'experimental_status': '远回波可信下界未证实；仅观察原8米过滤对射线覆盖的影响',
    }


def projected_center_mask(spec):
    intr = spec['intrinsics']
    pose = np.asarray(spec['camera_to_world']['matrix'], dtype=float)
    yy, xx = np.indices((intr['height'], intr['width']))
    direction = np.stack(((xx - intr['cx']) / intr['fx'],
                          (yy - intr['cy']) / intr['fy'], np.ones_like(xx)), axis=0)
    direction = (pose[:3, :3] @ direction.reshape(3, -1)).reshape(3, *xx.shape)
    origin = pose[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        distance = (2.5 - origin[2]) / direction[2]
        x = origin[0] + distance * direction[0]
        y = origin[1] + distance * direction[1]
    return (distance > 0) & (x >= 0) & (x < 0.1) & (y >= 0.6) & (y < 1.3)


def stage_statistics(manifest, integrity, central_mask, scale):
    per_stage = []
    total = 0
    for index, stage in enumerate(manifest['stages']):
        if stage['label'] != STAGES[index] or stage['status'] != 'captured':
            raise ValueError('五段名称、顺序或状态不符合本轮清单')
        rows = []
        central_values = []
        for frame in stage['frames']:
            relative = f"{index:02d}_{stage['label']}/{frame['file']}"
            path = CAPTURE / relative
            if sha256(path) != integrity['files_sha256'].get(relative):
                raise ValueError(f'原深度文件哈希不匹配: {relative}')
            raw = read_z16(path, (480, 640))
            depth = raw.astype(float) * scale
            valid = (raw != 0) & (raw != 65535) & (depth > 0.1)
            far = valid & (depth >= 8.0)
            values = depth[central_mask]
            central_values.append(values)
            central_far = (values >= 8) & (values < 65535 * scale)
            rows.append({
                'frame_number': frame['frame_number'],
                'file': relative,
                'depth_sha256': integrity['files_sha256'][relative],
                'all_valid_pixels': int(np.count_nonzero(valid)),
                'all_far_pixels': int(np.count_nonzero(far)),
                'center_far_fraction': float(np.mean(central_far)),
                'center_far_8_to_10': int(np.count_nonzero(central_far & (values < 10))),
                'center_far_10_to_30': int(np.count_nonzero(central_far & (values >= 10) & (values < 30))),
                'center_far_30_to_60': int(np.count_nonzero(central_far & (values >= 30) & (values < 60))),
                'center_far_60_plus': int(np.count_nonzero(central_far & (values >= 60))),
            })
            total += 1
        center = np.stack(central_values)
        far_mask = (center >= 8) & (center < 65535 * scale)
        spans = np.where(far_mask, center, np.nan)
        with np.errstate(all='ignore'):
            stable = np.sum(far_mask, axis=0) == len(rows)
            spread = np.ptp(spans[:, stable], axis=0) if np.any(stable) else np.array([])
        per_stage.append({
            'label': stage['label'], 'frame_count': len(rows), 'frames': rows,
            'center_far_fraction_mean': float(np.mean([row['center_far_fraction'] for row in rows])),
            'center_far_fraction_min': float(min(row['center_far_fraction'] for row in rows)),
            'center_far_fraction_max': float(max(row['center_far_fraction'] for row in rows)),
            'center_far_all_frames_pixel_count': int(np.count_nonzero(stable)),
            'center_far_depth_span_median_m': float(np.median(spread)) if spread.size else None,
            'center_far_depth_span_p95_m': float(np.percentile(spread, 95)) if spread.size else None,
        })
    if total != 91:
        raise ValueError(f'应有91张阶段深度帧，实得{total}')
    return per_stage


def no_far_control():
    from tempfile import TemporaryDirectory
    from test_check import scene, settings

    findings = []
    with TemporaryDirectory() as folder:
        base = Path(folder)
        synthetic_far = scene(())
        synthetic_far[synthetic_far == 5000] = 12000
        for name, raw in (('synthetic_near_only', scene(())),
                          ('all_zero', np.zeros((480, 640), dtype=np.uint16)),
                          ('all_65535', np.full((480, 640), 65535, dtype=np.uint16)),
                          ('expired_synthetic_far', synthetic_far)):
            Image.fromarray(raw).save(base / 'depth.png')
            spec = settings('depth.png')
            if name == 'expired_synthetic_far':
                spec['evaluation_monotonic_s'] = spec['frame_monotonic_s'] + spec['max_age_s'] + 1
            original = inspect(spec, base)
            layer = experimental_layer(spec, raw, original)
            if name != 'expired_synthetic_far' and layer['new_height_subcells_with_far_rays']:
                raise ValueError(f'{name} 在无远数据时新增射线')
            if layer['new_hypothetical_observed_cells']:
                raise ValueError(f'{name} 在无远数据或过期时新增候选')
            findings.append({'case': name,
                             'new_height_subcells': layer['new_height_subcells_with_far_rays'],
                             'new_hypothetical_observed_cells': 0})
    return findings


def main():
    manifest_path = CAPTURE / 'manifest.json'
    manifest = read_json(manifest_path)
    integrity = read_json(CAPTURE / 'integrity.json')
    site = read_json(CAPTURE / 'site_facts.json')
    pose = read_json(REVIEW / 'candidate_floor_pose.json')
    review = read_json(REVIEW / 'summary.json')
    manifest_hash = sha256(manifest_path)
    if not (manifest_hash == site['manifest_sha256'] == review['manifest_sha256']):
        raise ValueError('现场事实、复核与原清单哈希不一致')
    if not (manifest['session_id'] == integrity['session_id'] == site['session_id']):
        raise ValueError('原记录会话不一致')
    if not (site['height_m'] == pose['height_tape_m'] == 0.85):
        raise ValueError('候选地面高度来源不一致')
    expected_scope = {'left_m': -0.8, 'right_m': 0.8, 'near_m': 1.5,
                      'far_m': 4.5, 'cell_m': 0.1, 'measurement_height_m': 1.6}
    if any(review['scope'][key] != value for key, value in expected_scope.items()):
        raise ValueError('已有五帧诊断范围与锁定范围不同')
    central_mask = projected_center_mask({'intrinsics': manifest['depth']['intrinsics'],
                                          'camera_to_world': pose})
    all_frames = stage_statistics(manifest, integrity, central_mask, manifest['depth']['scale_m'])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    five = []
    for index, label in enumerate(STAGES):
        spec = read_json(REVIEW / f'{index:02d}_input.json')
        original_saved = read_json(REVIEW / f'{index:02d}_result.json')
        if spec['scope'] != review['scope'] or spec['camera_to_world']['matrix'] != pose['matrix']:
            raise ValueError(f'{label} 五帧配置与固定诊断或候选姿态不一致')
        original = inspect(spec, REVIEW)
        saved_check = {key: value for key, value in original_saved.items()
                       if key != 'source_frame_id'}
        if original != saved_check or original_saved['source_frame_id'] != review['records'][index]['source_frame_id']:
            changed = [key for key in set(original) | set(saved_check)
                       if original.get(key) != saved_check.get(key)]
            raise ValueError(f'{label} 原 check.inspect 逐字段不一致: {changed}')
        path = (REVIEW / spec['depth']['png']).resolve()
        raw = read_z16(path, (480, 640))
        if sha256(path) != integrity['files_sha256'][f"{index:02d}_{label}/{path.name}"]:
            raise ValueError(f'{label} 代表帧哈希不匹配')
        layer = experimental_layer(spec, raw, original)
        save(OUTPUT / f'{index:02d}_{label}_experimental.json', layer)
        five.append({'label': label, 'source_frame_id': review['records'][index]['source_frame_id'],
                     'original_result_equal_all_fields': True,
                     'depth_sha256': sha256(path),
                     'new_height_subcells_with_far_rays': layer['new_height_subcells_with_far_rays'],
                     'new_height_bins_with_far_rays': layer['new_height_bins_with_far_rays'],
                     'new_hypothetical_observed_cells': layer['new_hypothetical_observed_cells'],
                     'original_counts': layer['original_counts'],
                     'hypothetical_counts': layer['hypothetical_counts'],
                     'near_blocked_cells_preserved': layer['near_blocked_cells_preserved'],
                     'missing_floor_cells_not_filled': layer['missing_floor_cells_not_filled']})
    controls = no_far_control()
    summary = {
        'schema': 'experimental-far-return-audit.v1',
        'source_manifest_sha256': manifest_hash,
        'source_session_id': manifest['session_id'],
        'candidate_pose_source': pose['source'],
        'scope': expected_scope,
        'center_projection': {'z_m': 2.5, 'x_m': [0, 0.1], 'y_m': [0.6, 1.3],
                              'exact_projected_pixel_count': int(np.count_nonzero(central_mask))},
        'five_recomputed_representatives': five,
        'all_91_frame_far_statistics': all_frames,
        'no_far_controls': controls,
        'production_verdict_changed': False,
        'production_movement_permission': False,
        'producer_sha256': {name: sha256(ROOT / name) for name in
                           ('audit_far_returns.py', 'check.py', 'test_check.py')},
        'limitation': '远回波可信下界未证实，30–60米回波可能不是可靠表面；实验层只显示原8米过滤对射线覆盖的影响，不可用于通行或更新生产默认。',
    }
    save(OUTPUT / 'summary.json', summary)
    for row in five:
        print(row['label'], row['new_height_subcells_with_far_rays'],
              row['new_hypothetical_observed_cells'])
    print(OUTPUT / 'summary.json')


if __name__ == '__main__':
    main()

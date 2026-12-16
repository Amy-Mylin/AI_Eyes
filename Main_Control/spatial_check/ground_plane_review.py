"""固定训练/留出帧的近段双区地面候选与远段外推核查。"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from check import inspect


ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / 'results' / 'volume_capture_20261112'
REVIEW = CAPTURE / 'review'
OUTPUT = CAPTURE / 'ground_plane_review'
TRAIN = (9, 12, 15)
HELD_OUT = (10, 13, 16, 18)
ROI = (250, 310, 420, 470)  # 半开 x0,y0,x1,y1；固定后不按结果调整。
REGIONS = {
    'far_left': (250, 310, 335, 390),
    'far_right': (335, 310, 420, 390),
    'near_left': (250, 390, 335, 470),
    'near_right': (335, 390, 420, 470),
}
MAX_SAMPLES_PER_FRAME_REGION = 1000
SEED = 7


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def points_for_region(raw, intr, scale, region):
    x0, y0, x1, y1 = region
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pixels = raw[y0:y1, x0:x1]
    depth = pixels.astype(float) * scale
    valid = (pixels != 0) & (pixels != 65535) & (depth > 0.1) & (depth < 8)
    z = depth[valid]
    return np.stack(((xx[valid] - intr['cx']) * z / intr['fx'],
                     (yy[valid] - intr['cy']) * z / intr['fy'], z), axis=1)


def fit_once(points):
    """与现有拟合相同的2.5厘米共识/3厘米P95门，训练点总数有上限。"""
    rng = np.random.default_rng(SEED)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(250):
        triple = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(triple[1] - triple[0], triple[2] - triple[0])
        magnitude = np.linalg.norm(normal)
        if magnitude < 1e-6:
            continue
        normal /= magnitude
        offset = -normal @ triple[0]
        support = np.abs(points @ normal + offset) <= 0.025
        if support.sum() > best.sum():
            best = support
    if best.sum() < 3:
        raise ValueError('联合训练点没有可拟合平面')
    center = points[best].mean(axis=0)
    _, _, vt = np.linalg.svd(points[best] - center, full_matrices=False)
    up = vt[-1]
    height = -up @ center
    if height < 0:
        up, height = -up, -height
    p95 = float(np.percentile(np.abs((points[best] - center) @ up), 95))
    gate_failures = []
    if best.sum() < 2000 or best.mean() < 0.55:
        gate_failures.append('联合训练点未形成55%地面共识')
    if p95 > 0.03:
        gate_failures.append('训练内点P95残差超过3厘米')
    if abs(height - 0.85) > 0.05:
        gate_failures.append('拟合高度与85厘米报告差超过5厘米')
    forward = np.array([0.0, 0.0, 1.0])
    forward -= up * (up @ forward)
    if np.linalg.norm(forward) < 0.3:
        raise ValueError('镜头前向无法投影到拟合地面')
    forward /= np.linalg.norm(forward)
    lateral = np.cross(up, forward)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack((lateral, up, forward))
    matrix[1, 3] = height
    return {'matrix': matrix.tolist(), 'up_camera': up.tolist(), 'height_depth_m': float(height),
            'train_inliers': int(best.sum()), 'train_points': int(len(points)),
            'train_inlier_fraction': float(best.mean()), 'train_inlier_p95_m': p95,
            'geometry_gate_passed': not gate_failures, 'geometry_gate_failures': gate_failures,
            'source': '本轮空地index9,12,15固定中央近左/近右双区联合RANSAC/SVD；远区留出外推；85厘米现场报告；候选'}


def evaluate(points, pose):
    matrix = np.asarray(pose['matrix'])
    up = matrix[1, :3]
    height = matrix[1, 3]
    residual = np.abs(points @ up + height)
    within_4cm = residual <= 0.04
    local = points[within_4cm]
    angle = None
    local_height = None
    if len(local) >= 30:
        center = local.mean(axis=0)
        _, _, vt = np.linalg.svd(local - center, full_matrices=False)
        local_up = vt[-1]
        if local_up @ up < 0:
            local_up = -local_up
        angle = math.degrees(math.acos(np.clip(local_up @ up, -1, 1)))
        local_height = -local_up @ center
    return {
        'valid_points': int(len(points)),
        'residual_median_m': float(np.median(residual)) if len(points) else None,
        'residual_p95_m': float(np.percentile(residual, 95)) if len(points) else None,
        'support_4cm_fraction': float(np.mean(within_4cm)) if len(points) else None,
        'local_normal_angle_deg': float(angle) if angle is not None else None,
        'local_height_m': float(local_height) if local_height is not None else None,
        'local_height_difference_m': float(abs(local_height - height)) if local_height is not None else None,
    }


def near_return_masks(raw, spec):
    intr = spec['intrinsics']
    pose = np.asarray(spec['camera_to_world']['matrix'])
    scope = spec['scope']
    depth = raw.astype(float) * spec['depth']['scale_m']
    yy, xx = np.indices(raw.shape)
    valid = (raw != 0) & (raw != 65535) & (depth > 0.1) & (depth < 8)
    camera = np.stack(((xx - intr['cx']) * depth / intr['fx'],
                       (yy - intr['cy']) * depth / intr['fy'], depth), axis=0).reshape(3, -1)
    world = (pose[:3, :3] @ camera + pose[:3, 3:4]).reshape(3, *raw.shape)
    x, y, z = world
    inside = valid & (x >= scope['left_m']) & (x < scope['right_m']) & (z >= scope['near_m']) & (
        z < scope['far_m'])
    obstacle = inside & (y >= 0.06) & (y <= scope['measurement_height_m'])
    ground = inside & (np.abs(y) <= min(0.04, scope['cell_m'] / 2))
    validity = spec['camera_to_world'].get('ground_validity')
    if validity:
        ground &= ((x >= validity['x_min_m']) & (x < validity['x_max_m']) &
                   (z >= validity['z_near_m']) & (z < validity['z_far_m']))
    return obstacle, ground


def expected_ray_holdout(raw, intr, scale, pose):
    """按固定像素的预期地面交点分组，绝不按实测深度挑进远近区。"""
    x0, y0, x1, y1 = ROI
    yy, xx = np.mgrid[y0:y1, x0:x1]
    matrix = np.asarray(pose['matrix'])
    ray = np.stack(((xx - intr['cx']) / intr['fx'],
                    (yy - intr['cy']) / intr['fy'], np.ones_like(xx)), axis=0).reshape(3, -1)
    direction = (matrix[:3, :3] @ ray).reshape(3, yy.shape[0], yy.shape[1])
    origin = matrix[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        travel = -origin[1] / direction[1]
        expected_x = origin[0] + travel * direction[0]
        expected_z = origin[2] + travel * direction[2]
    pixels = raw[y0:y1, x0:x1]
    measured = pixels.astype(float) * scale
    valid = (pixels != 0) & (pixels != 65535) & (measured > 0.1) & (measured < 8)
    camera = np.stack(((xx - intr['cx']) * measured / intr['fx'],
                       (yy - intr['cy']) * measured / intr['fy'], measured), axis=0).reshape(3, -1)
    world_y = (matrix[1, :3] @ camera).reshape(yy.shape) + origin[1]
    groups = []
    for near, far in ((1.5, 2.5), (2.5, 3.5), (3.5, 4.5)):
        mask = valid & (travel > 0) & (expected_x >= -0.3) & (expected_x < 0.3) & (
            expected_z >= near) & (expected_z < far)
        residual = np.abs(world_y[mask])
        groups.append({'expected_z_m': [near, far], 'expected_x_m': [-0.3, 0.3],
                       'fixed_pixel_count': int(np.count_nonzero((travel > 0) &
                                                                  (expected_x >= -0.3) & (expected_x < 0.3) &
                                                                  (expected_z >= near) & (expected_z < far))),
                       'valid_return_count': int(len(residual)),
                       'residual_median_m': float(np.median(residual)) if len(residual) else None,
                       'support_4cm_fraction': float(np.mean(residual <= 0.04)) if len(residual) else None})
    return groups


def compare_stages(candidate):
    rows = []
    display_rows = []
    for index, label in enumerate(('空地', '宽', '窄', '后方阻挡', '恢复')):
        spec = read(REVIEW / f'{index:02d}_input.json')
        prior = read(REVIEW / f'{index:02d}_result.json')
        path = (REVIEW / spec['depth']['png']).resolve()
        with Image.open(path) as image:
            raw = np.asarray(image)
        if (spec['scope']['left_m'], spec['scope']['right_m'], spec['scope']['near_m'],
                spec['scope']['far_m'], spec['scope']['cell_m'], spec['scope']['measurement_height_m']) != (
                -0.8, 0.8, 1.5, 4.5, 0.1, 1.6):
            raise ValueError('五段诊断范围发生变化')
        original_pose = spec['camera_to_world']
        old_pixels, _ = near_return_masks(raw, spec)
        spec['camera_to_world'] = candidate
        # REVIEW与OUTPUT是同一采集目录下的相邻目录，原图相对路径保持可复现。
        save(OUTPUT / f'{index:02d}_{label}_candidate_input.json', spec)
        new_pixels, new_ground = near_return_masks(raw, spec)
        result = inspect(spec, REVIEW)
        result.pop('depth_preview', None)
        display = dict(result, depth_preview=prior['depth_preview'],
                       source_frame_id=prior['source_frame_id'])
        display_rows.append(json.dumps(display, ensure_ascii=False, allow_nan=False))
        save(OUTPUT / f'{index:02d}_{label}_candidate_result.json', result)
        old_grid = np.asarray(prior['grid'])
        new_grid = np.asarray(result['grid'])
        depth_m = raw.astype(float) * spec['depth']['scale_m']
        raw_near = (raw != 0) & (raw != 65535) & (depth_m > 0.1) & (depth_m < 8)
        # x∈[-0.2,0.2)、z∈[3.0,4.5)：固定箱体中央观察区，不随结果移动。
        box = np.s_[15:30, 6:10]
        old_box = old_grid[box]
        new_box = new_grid[box]
        valid_ground_cells = np.s_[0:10, 5:11]
        old_floor = np.asarray(prior['floor_returns_per_third'])[valid_ground_cells]
        new_floor = np.asarray(result['floor_returns_per_third'])[valid_ground_cells]
        old_rays = np.asarray(prior['ray_counts'])[:, 0:10, 5:11, :]
        new_rays = np.asarray(result['ray_counts'])[:, 0:10, 5:11, :]
        rows.append({
            'label': label, 'depth_sha256': sha(path),
            'old_pose_source': original_pose['source'],
            'old_grid_counts': {name: int(np.count_nonzero(old_grid == name))
                                for name in ('已观测', '受阻', '未知')},
            'new_grid_counts': {name: int(np.count_nonzero(new_grid == name))
                                for name in ('已观测', '受阻', '未知')},
            'old_blocked_cells_lost': int(np.count_nonzero((old_grid == '受阻') & (new_grid != '受阻'))),
            'new_blocked_cells': int(np.count_nonzero(new_grid == '受阻')),
            'raw_near_return_pixels_unchanged': int(np.count_nonzero(raw_near)),
            'near_obstacle_pixels_old': int(np.count_nonzero(old_pixels)),
            'near_obstacle_pixels_new': int(np.count_nonzero(new_pixels)),
            'near_obstacle_pixels_preserved_same_raw': int(np.count_nonzero(old_pixels & new_pixels)),
            'near_obstacle_pixels_lost': int(np.count_nonzero(old_pixels & ~new_pixels)),
            'old_obstacle_pixels_now_ground': int(np.count_nonzero(old_pixels & new_ground)),
            'box_center_old_blocked_cells': int(np.count_nonzero(old_box == '受阻')),
            'box_center_new_blocked_cells': int(np.count_nonzero(new_box == '受阻')),
            'box_center_old_obstacle_returns': int(np.asarray(prior['obstacle_returns'])[box].sum()),
            'box_center_new_obstacle_returns': int(np.asarray(result['obstacle_returns'])[box].sum()),
            'near_validity_cells': 60,
            'near_validity_old_full_floor_cells': int(np.count_nonzero(np.all(old_floor >= 1, axis=2))),
            'near_validity_new_full_floor_cells': int(np.count_nonzero(np.all(new_floor >= 1, axis=2))),
            'near_validity_old_full_height_ray_cells': int(np.count_nonzero(np.all(old_rays >= 1, axis=(0, 3)))),
            'near_validity_new_full_height_ray_cells': int(np.count_nonzero(np.all(new_rays >= 1, axis=(0, 3)))),
            'candidate_verdict': result['verdict'],
            'candidate_movement_permission': result['movement_permission'],
        })
    (OUTPUT / 'candidate_spatial_results.v2.jsonl').write_text(
        '\n'.join(display_rows) + '\n', encoding='utf-8')
    return rows


def synthetic_low_obstacle_control():
    """混入20厘米高合成障碍，拟合应留在原地面且障碍不能获4厘米支持。"""
    x = np.linspace(-0.5, 0.5, 100)
    z = np.linspace(1.5, 3.0, 100)
    xx, zz = np.meshgrid(x, z)
    floor = np.stack((xx.ravel(), np.full(xx.size, 0.85), zz.ravel()), axis=1)
    obstacle = floor.copy()
    obstacle[:, 1] -= 0.2
    candidate = fit_once(np.concatenate((floor, obstacle[:2000])))
    support = evaluate(obstacle, candidate)['support_4cm_fraction']
    if not candidate['geometry_gate_passed'] or abs(candidate['height_depth_m'] - 0.85) > 0.01 or support != 0:
        raise ValueError('合成20厘米低障碍被当成地面')
    return {'synthetic_low_obstacle_height_m': 0.2, 'mixed_obstacle_points': 2000,
            'fitted_height_m': candidate['height_depth_m'],
            'obstacle_ground_4cm_support_fraction': support}


def main():
    manifest_path = CAPTURE / 'manifest.json'
    manifest = read(manifest_path)
    integrity = read(CAPTURE / 'integrity.json')
    site = read(CAPTURE / 'site_facts.json')
    old_pose = read(REVIEW / 'candidate_floor_pose.json')
    if not (sha(manifest_path) == site['manifest_sha256'] == integrity.get('manifest_sha256', site['manifest_sha256'])):
        raise ValueError('现场事实与原始清单哈希不一致')
    if not (manifest['session_id'] == integrity['session_id'] == site['session_id']):
        raise ValueError('本轮会话不一致')
    if site['height_m'] != 0.85:
        raise ValueError('现场报告高度不是85厘米')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    intr = manifest['depth']['intrinsics']
    scale = manifest['depth']['scale_m']
    stage = manifest['stages'][0]
    samples = []
    broad_samples = []
    region_points = {}
    source_rows = []
    rng = np.random.default_rng(SEED)
    broad_rng = np.random.default_rng(SEED)
    for index in TRAIN + HELD_OUT:
        frame = stage['frames'][index]
        relative = f"00_空地/{frame['file']}"
        path = CAPTURE / relative
        actual_hash = sha(path)
        if actual_hash != integrity['files_sha256'].get(relative):
            raise ValueError(f'训练/留出原图哈希不匹配: {relative}')
        with Image.open(path) as image:
            if image.format != 'PNG' or image.mode not in ('I', 'I;16') or image.size != (640, 480):
                raise ValueError(f'原图格式不符: {relative}')
            raw = np.asarray(image)
        source_rows.append({'index': index, 'frame_number': frame['frame_number'],
                            'file': relative, 'sha256': actual_hash,
                            'split': 'train' if index in TRAIN else 'held_out'})
        for name, region in REGIONS.items():
            points = points_for_region(raw, intr, scale, region)
            region_points[(index, name)] = points
            if index in TRAIN:
                broad_pick = broad_rng.choice(len(points), min(len(points), MAX_SAMPLES_PER_FRAME_REGION),
                                               replace=False)
                broad_samples.append(points[broad_pick])
            if index in TRAIN and name.startswith('near_'):
                if len(points) < 100:
                    raise ValueError(f'训练区域有效点不足: {index}/{name}')
                pick = rng.choice(len(points), min(len(points), MAX_SAMPLES_PER_FRAME_REGION), replace=False)
                samples.append(points[pick])
    first_broad_candidate = fit_once(np.concatenate(broad_samples))
    first_broad_candidate['source'] = '第一固定候选：空地index9,12,15中央近远左右四区等额联合；未达55%共识，未送入空间检查'
    if first_broad_candidate['geometry_gate_passed']:
        raise ValueError('首个广区候选状态与已冻结失败记录不一致')
    candidate = None
    failure = None
    try:
        candidate = fit_once(np.concatenate(samples))
    except ValueError as error:
        failure = str(error)
    if candidate and candidate['geometry_gate_failures']:
        failure = '；'.join(candidate['geometry_gate_failures'])
    evaluations = []
    for index in TRAIN + HELD_OUT:
        for name in REGIONS:
            points = region_points[(index, name)]
            evaluations.append({'index': index, 'region': name,
                                'old': evaluate(points, old_pose),
                                'candidate': evaluate(points, candidate) if candidate else None})
    held = [item for item in evaluations if item['index'] in HELD_OUT]
    old_median = float(np.median([item['old']['residual_median_m'] for item in held]))
    new_median = (float(np.median([item['candidate']['residual_median_m'] for item in held]))
                  if candidate else None)
    held_improved = candidate is not None and new_median < old_median
    expected_groups = []
    if candidate is not None:
        for index in HELD_OUT:
            frame = stage['frames'][index]
            with Image.open(CAPTURE / '00_空地' / frame['file']) as image:
                raw = np.asarray(image)
            expected_groups.append({'index': index,
                                    'old': expected_ray_holdout(raw, intr, scale, old_pose),
                                    'candidate': expected_ray_holdout(raw, intr, scale, candidate)})
        near_groups = [item['candidate'][0] for item in expected_groups]
        near_supported = all(item['valid_return_count'] >= 2000 and
                             item['support_4cm_fraction'] >= 0.55 for item in near_groups)
        if near_supported:
            candidate['ground_validity'] = {
                'source': '空地留出index10/13/16/18固定像素预期地面射线，近段各≥2000有效点且4cm支持≥55%；远段未通过',
                'x_min_m': -0.3, 'x_max_m': 0.3,
                'z_near_m': 1.5, 'z_far_m': 2.5,
            }
        else:
            failure = '固定像素预期近段留出支持不足'
    stage_rows = compare_stages(candidate) if candidate is not None and candidate['geometry_gate_passed'] and \
        candidate.get('ground_validity') else None
    control = synthetic_low_obstacle_control()
    summary = {
        'schema': 'ground-plane-review.v1',
        'producer_sha256': {name: sha(ROOT / name) for name in
                           ('ground_plane_review.py', 'check.py', 'calibrate_floor.py')},
        'capture_manifest_sha256': sha(manifest_path),
        'session_id': manifest['session_id'],
        'roi_xyxy_half_open': list(ROI),
        'regions_xyxy_half_open': {name: list(box) for name, box in REGIONS.items()},
        'train_indices': list(TRAIN), 'held_out_indices': list(HELD_OUT),
        'train_regions': ['near_left', 'near_right'],
        'held_out_regions': list(REGIONS),
        'max_samples_per_frame_region': MAX_SAMPLES_PER_FRAME_REGION,
        'ransac_iterations': 250, 'seed': SEED,
        'source_frames': source_rows,
        'old_pose': old_pose,
        'first_broad_four_region_candidate_rejected': first_broad_candidate,
        'candidate_pose': candidate,
        'candidate_failure': failure,
        'per_frame_region': evaluations,
        'held_out_fixed_pixel_expected_floor_ray_groups': expected_groups,
        'held_out_old_median_residual_m': old_median,
        'held_out_candidate_median_residual_m': new_median,
        'held_out_median_improved': held_improved,
        'ground_validity_supported': bool(candidate and candidate.get('ground_validity')),
        'five_stage_comparison_if_geometry_gate_passed': stage_rows,
        'synthetic_control': control,
        'status': ('near_ground_candidate_passed_far_unverified' if candidate and
                   candidate['geometry_gate_passed'] and candidate.get('ground_validity') and held_improved else
                   'candidate_geometry_passed_holdout_not_improved' if candidate and
                   candidate['geometry_gate_passed'] else 'candidate_rejected'),
        'limits': ('仅同机位既有帧与候选近段地面；人体参数仍缺，8米有效返回口径及原网格未变。'
                   '四留出帧预期z>2.5米地面支持不足，远段不外推。五段限定近区完整地面格增加，'
                   '但全高度射线完整格均为0，因此没有已观测通行格；旧姿态障碍点分类变化逐项列出，非独立障碍真值。'),
    }
    save(OUTPUT / 'summary.json', summary)
    print(summary['status'], 'old', old_median, 'candidate', new_median)
    print(OUTPUT / 'summary.json')


if __name__ == '__main__':
    main()

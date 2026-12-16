"""用既有单椅 Z16 记录复核有限体积的地面与高度覆盖，不给通行结论。"""

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from calibrate_floor import fit_floor
from check import inspect


ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / 'results' / 'chair_preview_85cm_20261111T111215Z_48e3'
OUTPUT = ROOT / 'results' / 'volume_coverage_20261112'
FRAME_IDS = (16, 30, 48)
HEIGHTS_M = (0.4, 0.8, 1.6)
FLOOR_ROIS = ((190, 402, 275, 472), (393, 398, 454, 465))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def summarize(result):
    grid = np.asarray(result['grid'])
    floor = np.asarray(result['floor_returns_per_third'])
    rays = np.asarray(result['ray_counts'])
    obstacle = np.asarray(result['obstacle_returns'])
    rows, cols = grid.shape
    missing_floor = np.any(floor < 1, axis=2)
    missing_height = np.any(rays < 1, axis=(0, 3))
    shadow = np.zeros((rows, cols), dtype=bool)
    shadow[1:] = np.maximum.accumulate(obstacle[:-1] >= 3, axis=0) & (grid[1:] == '未知')
    counts = {key: int(np.count_nonzero(grid == key)) for key in ('已观测', '受阻', '未知')}
    by_depth = []
    near = result['scope']['near_m']
    cell = result['scope']['cell_m']
    for index in range(rows):
        line = grid[index]
        by_depth.append({
            'z_m': [round(near + index * cell, 3), round(near + (index + 1) * cell, 3)],
            'observed': int(np.count_nonzero(line == '已观测')),
            'blocked': int(np.count_nonzero(line == '受阻')),
            'unknown': int(np.count_nonzero(line == '未知')),
            'unknown_missing_floor': int(np.count_nonzero((line == '未知') & missing_floor[index])),
            'unknown_missing_height': int(np.count_nonzero((line == '未知') & missing_height[index])),
        })
    return {
        'counts': counts,
        'total_cells': rows * cols,
        'unknown_with_missing_floor': int(np.count_nonzero((grid == '未知') & missing_floor)),
        'unknown_with_missing_height': int(np.count_nonzero((grid == '未知') & missing_height)),
        'unknown_behind_earlier_blocked_cell_candidate': int(np.count_nonzero(shadow)),
        'near_row': by_depth[0],
        'far_row': by_depth[-1],
        'camera_left_edge_unknown': int(np.count_nonzero(grid[:, -1] == '未知')),
        'camera_right_edge_unknown': int(np.count_nonzero(grid[:, 0] == '未知')),
        'by_depth': by_depth,
        'verdict': result['verdict'],
        'movement_permission': result['movement_permission'],
    }


def make_spec(manifest, frame, pose, height):
    observed = frame['host_monotonic_ns'] / 1e9
    return {
        'schema': 'spatial-check-input.v1',
        'depth': {
            'png': (Path('..') / CAPTURE.name / '00_单椅预览' / frame['file']).as_posix(),
            'scale_m': manifest['depth']['scale_m'],
            'source': f"D435i {manifest['depth']['device_serial']} 同轮原始 Z16",
        },
        'intrinsics': manifest['depth']['intrinsics'],
        'camera_to_world': pose,
        'scope': {
            'left_m': -0.8, 'right_m': 0.8,
            'near_m': 1.5, 'far_m': 3.0, 'cell_m': 0.1,
            'cell_source': '本次固定开发诊断网格，非量距验收阈值',
            'measurement_height_m': height,
            'measurement_height_source': '本次开发诊断层高，非人体实测',
            'source': '本次单椅既有深度有限体积覆盖诊断',
        },
        'body': manifest['setup']['body'],
        'frame_monotonic_s': observed,
        'evaluation_monotonic_s': observed,
        'max_age_s': 0.5,
        'max_age_source': '离线固定诊断时效参数；不用于现场发布',
        'evaluation_mode': 'offline_replay',
        'age_origin': 'offline_injected',
        'boot_id': manifest['boot_id'],
        'session_id': manifest['session_id'],
        'frame_number': frame['frame_number'],
        'sdk_timestamp_ms': frame['sdk_timestamp_ms'],
        'sdk_timestamp_domain': frame['sdk_timestamp_domain'],
        'stage_label': '单椅预览；候选地面条件诊断',
    }


def export_viewer(summary, out):
    """各高度单独导出三帧序列，保留原时间和身份供现有空间页导入。"""
    by_height = {height: [] for height in HEIGHTS_M}
    for item in summary['records']:
        result = json.loads((out / item['result']).read_text(encoding='utf-8'))
        spec = json.loads((out / item['input']).read_text(encoding='utf-8'))
        with Image.open(ROOT / item['depth_png']) as image:
            raw = np.asarray(image)
        depth = raw.astype(float) * spec['depth']['scale_m']
        valid = (raw != 0) & (raw != 65535) & (depth > 0.1) & (depth < 8)
        picture = np.full((*raw.shape, 3), [70, 75, 80], dtype=np.uint8)
        picture[valid] = [73, 145, 161]
        picture[valid & (depth < spec['scope']['far_m'])] = [221, 153, 78]
        stream = io.BytesIO()
        Image.fromarray(picture).save(stream, format='PNG')
        result['depth_preview'] = 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')
        result['source_frame_id'] = f"{result['session_id']}:sdk-{item['frame']}"
        result['stage_label'] += f"；开发检查高度{item['height_m']}米"
        by_height[item['height_m']].append(result)
    exports = []
    for height, rows in by_height.items():
        name = f'h{str(height).replace(".", "p")}_spatial_results.v2.jsonl'
        (out / name).write_text('\n'.join(json.dumps(row, ensure_ascii=False, allow_nan=False)
                                         for row in rows) + '\n', encoding='utf-8')
        exports.append(name)
    return exports


def synthetic_check():
    """同一 inspect/summarize 入口验证有效空格与障碍格会被区分。"""
    from tempfile import TemporaryDirectory
    from test_check import scene, settings

    with TemporaryDirectory() as folder:
        base = Path(folder)
        Image.fromarray(scene([(-0.4, -0.1, 1.8, 2.15, 1.7)])).save(base / 'depth.png')
        spec = settings('depth.png')
        for key in ('width_m', 'height_m', 'depth_m', 'clearance_m'):
            spec['body'][key] = None
        spec['scope']['measurement_height_m'] = 1.6
        spec['scope']['measurement_height_source'] = '合成诊断层高'
        spec['evidence_type'] = 'synthetic_first_hit_z16'
        result = inspect(spec, base)
        summary = summarize(result)
        assert summary['counts']['已观测'] > 0, summary['counts']
        assert summary['counts']['受阻'] > 0, summary['counts']
        assert summary['counts']['未知'] > 0, summary['counts']
        assert result['movement_permission'] is False
        return summary


def real_review():
    manifest = json.loads((CAPTURE / 'manifest.json').read_text(encoding='utf-8'))
    prior = json.loads((CAPTURE / '候选地面核查.json').read_text(encoding='utf-8'))
    frames = {f['frame_number']: f for f in manifest['stages'][0]['frames']}
    if any(number not in frames for number in FRAME_IDS):
        raise ValueError('固定复核帧不在同轮清单')
    if any(manifest['setup']['body'][key] is not None
           for key in ('width_m', 'height_m', 'depth_m', 'clearance_m')):
        raise ValueError('人体尺寸必须保持缺测')
    if manifest['setup']['camera_mount']['height_m'] != 0.85:
        raise ValueError('本轮镜头高度与固定复核不符')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = CAPTURE / '00_单椅预览'
    intrinsic = manifest['depth']['intrinsics']
    scale = manifest['depth']['scale_m']
    poses = {}
    attempts = []
    for number in FRAME_IDS:
        frame = frames[number]
        depth_file = source / frame['file']
        for index, corners in enumerate(FLOOR_ROIS):
            roi = dict(zip(('x0', 'y0', 'x1', 'y1'), corners))
            expected = next(item for item in prior if item['frame'] == number and item['roi'] == list(corners))
            try:
                pose = fit_floor(depth_file, intrinsic, scale, roi, 0.85)
                status = 'pass'
                if index == 0:
                    poses[number] = pose
            except ValueError as error:
                pose = None
                status = str(error)
            attempts.append({
                'frame': number, 'roi': list(corners), 'historical_status': expected['status'],
                'current_status': status, 'pose': pose,
            })
    if len(poses) != len(FRAME_IDS):
        raise ValueError('主地面 ROI 未在全部固定帧复现；停止空间诊断')

    records = []
    for number in FRAME_IDS:
        frame = frames[number]
        original = source / frame['file']
        rgb = source / frame['d435i_rgb_file']
        for height in HEIGHTS_M:
            name = f'frame{number}_h{str(height).replace(".", "p")}'
            # 输出目录与原始采集目录互不复制；相对路径指向有哈希的原图。
            spec = make_spec(manifest, frame, poses[number], height)
            save(OUTPUT / f'{name}_input.json', spec)
            result = inspect(spec, OUTPUT)
            result.pop('depth_preview', None)
            save(OUTPUT / f'{name}_result.json', result)
            records.append({
                'frame': number, 'height_m': height,
                'input': f'{name}_input.json', 'result': f'{name}_result.json',
                'depth_png': str(original.relative_to(ROOT)),
                'depth_sha256': digest(original),
                'rgb_png': str(rgb.relative_to(ROOT)),
                'rgb_sha256': digest(rgb),
                'host_monotonic_ns': frame['host_monotonic_ns'],
                'sdk_timestamp_ms': frame['sdk_timestamp_ms'],
                'sdk_timestamp_domain': frame['sdk_timestamp_domain'],
                'coverage': summarize(result),
            })
    rotations = [np.asarray(poses[n]['matrix'])[:3, :3] for n in FRAME_IDS]
    angles = []
    for a in range(len(rotations)):
        for b in range(a + 1, len(rotations)):
            relative = rotations[a] @ rotations[b].T
            angle = math.degrees(math.acos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
            angles.append(round(angle, 3))
    roi_agreement = []
    for number in FRAME_IDS:
        pair = [item for item in attempts if item['frame'] == number]
        if pair[0]['pose'] is None or pair[1]['pose'] is None:
            roi_agreement.append({'frame': number, 'both_fit': False})
            continue
        first = np.asarray(pair[0]['pose']['matrix'])[:3, :3]
        second = np.asarray(pair[1]['pose']['matrix'])[:3, :3]
        relative = first @ second.T
        angle = math.degrees(math.acos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
        roi_agreement.append({
            'frame': number, 'both_fit': True,
            'height_difference_m': round(abs(pair[0]['pose']['height_depth_m'] -
                                             pair[1]['pose']['height_depth_m']), 4),
            'rotation_difference_deg': round(angle, 3),
        })
    summary = {
        'schema': 'volume-coverage-review.v1',
        'evidence': 'existing-real-Z16-offline-candidate-pose',
        'capture_manifest': str((CAPTURE / 'manifest.json').relative_to(ROOT)),
        'manifest_sha256': digest(CAPTURE / 'manifest.json'),
        'historical_floor_review': str((CAPTURE / '候选地面核查.json').relative_to(ROOT)),
        'historical_floor_review_sha256': digest(CAPTURE / '候选地面核查.json'),
        'producer_sha256': {name: digest(ROOT / name) for name in
                           ('review_volume_coverage.py', 'check.py', 'calibrate_floor.py')},
        'scope': {'x_m': [-0.8, 0.8], 'z_m': [1.5, 3.0], 'cell_m': 0.1,
                  'measurement_heights_m': list(HEIGHTS_M), 'body_parameters': 'all null'},
        'floor_fit_attempts': attempts,
        'floor_roi_agreement': roi_agreement,
        'primary_pose_max_pairwise_rotation_deg': max(angles),
        'records': records,
        'conclusion': '候选地面姿态条件下的有限体积覆盖诊断；非正式地面/人体通行依据。',
        'limits': [
            '小地面ROI在第48帧历史高度核查失败；两个ROI不能全帧共同确认地面。',
            '阴影格仅表示同列较近处有障碍且后方未知，不证明未知原因。',
            '近段1.5米以内与范围边缘以外未检查；格间射线和真实量距误差未验证。',
            '人体宽高厚和行动余量全缺测；离线评价时刻为原帧观察时刻，不代表现场新鲜。',
        ],
    }
    summary['visualization_exports'] = export_viewer(summary, OUTPUT)
    save(OUTPUT / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic', action='store_true', help='仅执行同入口合成正例')
    args = parser.parse_args()
    if args.synthetic:
        summary = synthetic_check()
        print('synthetic', summary['counts'])
    else:
        summary = real_review()
        for item in summary['records']:
            print(item['frame'], item['height_m'], item['coverage']['counts'])
        print(OUTPUT / 'summary.json')


if __name__ == '__main__':
    main()

"""离线求解同批 RGB 与原始深度像素的外参；无真实匹配观测则不生成通过态。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .input import SceneCaptureReplay
except ImportError:
    from input import SceneCaptureReplay


def solve(capture: str, observations: str) -> dict:
    source = SceneCaptureReplay(capture)
    if source.kind != 'capture':
        raise ValueError('当前仅支持含原始深度和彩色内参的 capture.json 批次')
    rows = json.loads(Path(observations).read_text(encoding='utf8'))
    first = next(iter(source))
    if not first.meta['validity']['temporal']:
        raise ValueError('采集批次缺可比较的同源时间依据')
    cal = first.meta['calibration']
    if rows.get('batch_id') != cal['batch_id']:
        raise ValueError('标注的 batch_id 与采集批次不一致')
    samples = {r['id']: r for r in source.manifest['samples']}
    groups = {}
    k = cal['intrinsics']['depth']
    if any(abs(x) > 1e-9 for x in k.get('coeffs', [])):
        raise ValueError('非零深度畸变尚未支持反投影')
    scale = cal['depth_scale_m']
    for r in rows.get('matches', []):
        if r['sample_id'] not in samples:
            raise ValueError('匹配点引用了其他批次或不存在的帧')
        sample = samples[r['sample_id']]
        multi = len(source.manifest.get('devices') or []) > 1
        if multi:
            pair_ok = (sample.get('rgb_host_arrival_ms') is not None and
                       sample.get('depth_host_arrival_ms') is not None and
                       abs(sample['rgb_host_arrival_ms'] - sample['depth_host_arrival_ms']) <= 40)
        else:
            pair_ok = (sample.get('rgb_clock') == sample.get('depth_clock') and
                       abs(sample['rgb_timestamp_ms'] - sample['depth_timestamp_ms']) <= 40)
        if not pair_ok:
            raise ValueError('匹配点所引帧时间域或配对误差不合格')
        u, v = r['depth_uv']
        cu, cv = r['rgb_uv']
        if not (0 <= u < k['size_hw'][1] and 0 <= v < k['size_hw'][0] and
                0 <= cu < cal['intrinsics']['rgb']['size_hw'][1] and
                0 <= cv < cal['intrinsics']['rgb']['size_hw'][0]):
            raise ValueError('像素超出原始图边界')
        z = cv2.imread(str(source.folder / 'depth' / f"{r['sample_id']}.png"), cv2.IMREAD_UNCHANGED)
        if z is None or z.dtype != np.uint16:
            raise ValueError('原始深度文件缺失或格式不符')
        # 用实测深度值，不接受标注文件自报距离。
        raw = int(z[int(v), int(u)])
        if raw == 0:
            raise ValueError('匹配点无深度')
        meters = raw * scale
        if not 0.2 <= meters <= 8:
            raise ValueError('匹配点不在 D435i 有效求解范围')
        xyz = [(u-k['cx']) / k['fx'] * meters, (v-k['cy']) / k['fy'] * meters, meters]
        groups.setdefault(r['sample_id'], []).append((xyz, [cu, cv]))
    ids = sorted(groups)
    if len(ids) < 5 or sum(map(len, groups.values())) < 30:
        raise ValueError('至少需 5 帧和 30 个真实对应点')
    train_ids, check_ids = ids[:-2], ids[-2:]
    train = [pair for sid in train_ids for pair in groups[sid]]
    check = [pair for sid in check_ids for pair in groups[sid]]
    if len(train) < 20 or len(check) < 8:
        raise ValueError('训练至少 20 点，独立留出两帧至少 8 点')
    points = np.asarray([p[0] for p in train], np.float32)
    pixels = np.asarray([p[1] for p in train], np.float32)
    ck = cal['intrinsics']['rgb']
    camera = np.array([[ck['fx'], 0, ck['cx']], [0, ck['fy'], ck['cy']], [0, 0, 1]], np.float64)
    distortion = np.asarray(ck['coeffs'], np.float64)
    if ck['model'] not in ('distortion.none', 'distortion.brown_conrady', 'distortion.inverse_brown_conrady'):
        raise ValueError('未支持的彩色畸变模型，不能套通用求解')
    if ck['model'] == 'distortion.inverse_brown_conrady' and np.any(abs(distortion) > 1e-9):
        raise ValueError('非零逆 Brown 畸变需专门转换后求解')
    ok, rotation, translation, inliers = cv2.solvePnPRansac(points, pixels, camera, distortion,
        reprojectionError=3.0, iterationsCount=300, confidence=0.999)
    if not ok or inliers is None or len(inliers) < 18:
        raise ValueError('外参求解失败或训练内点不足')
    test_points = np.asarray([p[0] for p in check], np.float32)
    test_pixels = np.asarray([p[1] for p in check], np.float32)
    projected, _ = cv2.projectPoints(test_points, rotation, translation, camera, distortion)
    errors = np.linalg.norm(projected.reshape(-1, 2) - test_pixels, axis=1)
    p95 = float(np.percentile(errors, 95))
    depths = np.asarray([p[0][2] for p in train + check])
    uv = np.asarray([p[1] for p in train + check])
    depth_uv = np.asarray([r['depth_uv'] for r in rows['matches']], np.float64)
    coverage = (np.ptp(uv[:, 0]) / ck['size_hw'][1], np.ptp(uv[:, 1]) / ck['size_hw'][0])
    if p95 > 3 or min(coverage) < .25 or np.ptp(depths) < .3:
        raise ValueError(f'留出误差、画面覆盖或深度跨度不足：p95={p95:.2f}px, coverage={coverage}')
    return {'status': 'verified', 'batch_id': cal['batch_id'], 'intrinsics_version': cal['version'],
            'method': 'measured_depth_to_color_pnp_with_heldout_frames',
            'rotation_row_major': cv2.Rodrigues(rotation)[0].reshape(-1).tolist(),
            'translation_m': translation.reshape(-1).tolist(),
            'valid_depth_m': [float(np.min(depths)), float(np.max(depths))],
            'reprojection_p95_px': p95, 'train_frames': train_ids, 'heldout_frames': check_ids,
            'matches': len(train) + len(check), 'coverage_xy': coverage,
            'valid_depth_roi_xyxy': [float(np.min(depth_uv[:, 0])), float(np.min(depth_uv[:, 1])),
                                     float(np.max(depth_uv[:, 0])), float(np.max(depth_uv[:, 1]))]}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture')
    p.add_argument('observations')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    result = solve(a.capture, a.observations)
    Path(a.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(a.output)

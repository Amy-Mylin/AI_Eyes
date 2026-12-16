"""同一批已存真RGB/Z16，冻结原LocalTracker与离线global_time候选前后对照。"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--calibration', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--range', default='3300:3600')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    first, last = (int(x) for x in args.range.split(':'))
    if first < 0 or last < first:
        raise ValueError('帧区间无效')
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    old = load_module('navigation_before_global_time', args.baseline)
    new = load_module('navigation_after_global_time', args.candidate)
    calibration = json.loads(args.calibration.read_text(encoding='utf-8'))
    source = None
    observations = {}
    for line in (args.capture / 'events.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        if row.get('kind') == 'source':
            source = row
        elif row.get('kind') == 'observation' and first <= row.get('seq', -1) <= last:
            observations[row['seq']] = row
    if source is None or len(observations) != last - first + 1:
        raise ValueError('原会话来源或连续观察事件缺失')
    before, after = old.LocalTracker(mode='offline_replay'), new.LocalTracker(mode='offline_replay')
    file_digest = hashlib.sha256()
    previous = None
    rows = []
    total_ms = 0.0
    for seq in range(first, last + 1):
        row = observations[seq]
        original = row['original']
        values = (original['colorTimestampMs'], original['depthTimestampMs'],
                  original['colorFrame'], original['depthFrame'])
        if previous is not None and any(cur <= old_value for cur, old_value in zip(values, previous)):
            raise ValueError(f'{seq}原设备时间或SDK帧号不递增')
        previous = values
        rgb_path, depth_path = args.capture / f'{seq:06d}.jpg', args.capture / f'{seq:06d}.png'
        rgb_bytes, depth_bytes = rgb_path.read_bytes(), depth_path.read_bytes()
        file_digest.update(f'{seq}:'.encode())
        file_digest.update(hashlib.sha256(rgb_bytes).digest())
        file_digest.update(hashlib.sha256(depth_bytes).digest())
        rgb = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        depth = cv2.imdecode(np.frombuffer(depth_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None or depth.dtype != np.uint16:
            raise ValueError(f'{seq}原片解码失败或深度类型不符')
        epoch = row['sourceEpoch']
        common = (args.capture.name, 'saved-global-time-offline', row['session'],
                  f'd435i-rgbd:source_epoch_{epoch}', str(seq),
                  original['colorFrame'], original['depthFrame'],
                  original['colorTimestampMs'], original['depthTimestampMs'],
                  original['colorClock'], original['depthClock'], rgb, depth, calibration)
        old_result = before.update(old.Frame(*common))
        start = time.perf_counter_ns()
        new_result = after.update(new.Frame(*common))
        total_ms += (time.perf_counter_ns() - start) / 1e6
        if new_result['live_actionable'] is not False or new_result['body_forward_anchor'] is not None:
            raise AssertionError(f'{seq}离线位姿错误升为行动许可或身体朝向')
        quality = new_result.get('quality') or {}
        rows.append({'seq': seq, 'sourceEpoch': epoch,
                     'rgbFrame': original['colorFrame'], 'depthFrame': original['depthFrame'],
                     'rgbTimestampMs': original['colorTimestampMs'],
                     'depthTimestampMs': original['depthTimestampMs'],
                     'rgbClock': original['colorClock'], 'depthClock': original['depthClock'],
                     'pairDeltaMs': abs(original['depthTimestampMs'] - original['colorTimestampMs']),
                     'before': {'tracking': old_result['tracking'], 'reason': old_result['reason']},
                     'after': {'tracking': new_result['tracking'], 'reason': new_result['reason'],
                               'referenceEpoch': new_result['reference_epoch'],
                               'quality': quality, 'T_anchor_camera': new_result.get('T_anchor_camera'),
                               'validUntilMs': new_result.get('valid_until_ms')}})
    last_time = observations[last]['original']['colorTimestampMs']
    early = after.invalidate(last_time + 699, clock='timestamp_domain.global_time')
    expired = after.invalidate(last_time + 700, clock='timestamp_domain.global_time')
    if early is not None or expired is None or expired['reason'] != 'pose_expired_no_new_frame':
        raise AssertionError('原global_time域的700ms到期边界异常')
    report = {'schema': 'saved-global-time-local-pose-review.v1',
              'mode': 'offline_replay', 'input': str(args.capture),
              'range': [first, last], 'frames': len(rows),
              'sourceClock': source.get('colorClock'),
              'sourceEventsSha256': sha(args.capture / 'events.jsonl'),
              'calibrationSha256': sha(args.calibration),
              'pairedFilesRollingSha256': file_digest.hexdigest(),
              'baselineSha256': sha(args.baseline), 'candidateSha256': sha(args.candidate),
              'pairDeltaMaxMs': max(x['pairDeltaMs'] for x in rows),
              'beforeStates': dict(Counter(x['before']['tracking'] for x in rows)),
              'beforeReasons': dict(Counter(x['before']['reason'] for x in rows)),
              'afterStates': dict(Counter(x['after']['tracking'] for x in rows)),
              'afterReasons': dict(Counter(x['after']['reason'] for x in rows)),
              'firstTrackingSeq': next((x['seq'] for x in rows if x['after']['tracking'] == 'tracking'), None),
              'candidateAlgorithmElapsedMs': round(total_ms, 2),
              'invalidationAt699Ms': None, 'invalidationAt700Ms': expired['reason'],
              'rows': rows,
              'limit': '保存原片仅重算局部相机位姿；无真实身体方向、地面通行许可或路线动作'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('frames', 'sourceClock', 'pairDeltaMaxMs',
        'beforeStates', 'beforeReasons', 'afterStates', 'afterReasons', 'firstTrackingSeq',
        'candidateAlgorithmElapsedMs', 'invalidationAt700Ms')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

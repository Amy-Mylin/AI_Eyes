"""保存原彩深的离线墙钟节奏回放：快深度采集与唯一PnP线程，不接设备或播放器。"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'route_navigation'))
from front_surface import FrontSurface
from head_surface_approach import HeadSurfaceApproach
from navigation import Frame, LocalTracker
from native_visual import NativeVisualMap
from producer import ObstacleContractPlayer


def load_records(capture, first, last):
    observations = []
    source = None
    with (capture / 'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('kind') == 'source':
                source = row
            elif row.get('kind') == 'observation' and first <= row.get('seq', -1) <= last:
                observations.append(row)
    if not observations or source is None:
        raise ValueError('所选范围缺原观察或本轮source记录')
    return sorted(observations, key=lambda value: value['observedNs']), source


def calibration_from_record(path, scale):
    calibration = json.loads(path.read_text(encoding='utf-8'))
    extrinsic = calibration['depth_to_color']
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(extrinsic['rotation']).reshape(3, 3, order='F')
    matrix[:3, 3] = extrinsic['translation']
    calibration['depth_to_color_matrix'] = matrix.tolist()
    calibration['depth_scale_m'] = scale
    calibration.setdefault('depth_geometry', 'raw_depth_optical')
    for key in ('depth', 'color'):
        intr = calibration[key]
        intr['ppx'] = intr.get('ppx', intr.get('cx'))
        intr['ppy'] = intr.get('ppy', intr.get('cy'))
        intr['cx'] = intr.get('cx', intr.get('ppx'))
        intr['cy'] = intr.get('cy', intr.get('ppy'))
    return calibration


async def replay(capture, calibration_file, first, last):
    rows, source_meta = load_records(capture, first, last)
    scale = source_meta.get('depthScaleM')
    if not isinstance(scale, (int, float)) or scale <= 0:
        raise ValueError('保存source缺原深度比例')
    calibration = calibration_from_record(calibration_file, scale)
    cv2.setNumThreads(4)
    front, tracker, approach = (FrontSurface(), LocalTracker(visual=NativeVisualMap(), mode='offline_replay'),
                                HeadSurfaceApproach())
    queue = asyncio.Queue(maxsize=1)
    origin = time.monotonic_ns() + 100_000_000
    first_observed = rows[0]['observedNs']
    replay_session = rows[0]['session']
    source = ObstacleContractPlayer(session=replay_session,
        producer_id='offline-test', clock_id='recorded-replay-clock',
        evidence_mode='synthetic', clock=time.monotonic_ns)
    result = {'mode': 'offline_wall_clock', 'source_capture': str(capture),
        'calibration_file': str(calibration_file), 'selected_range': [first, last],
        'source_session': replay_session, 'captured': 0, 'pose_processed': 0,
        'skipped_capture_late': 0, 'skipped_pose_pending': 0,
        'skipped_expired_at_publish': 0, 'rows': []}

    async def capture_loop():
        index = 0
        while index < len(rows):
            due = origin + rows[index]['observedNs'] - first_observed
            wait_ns = due - time.monotonic_ns()
            if wait_ns > 0:
                await asyncio.sleep(wait_ns / 1e9)
            now_ns = time.monotonic_ns()
            latest = index
            while (latest + 1 < len(rows) and
                   origin + rows[latest + 1]['observedNs'] - first_observed <= now_ns):
                latest += 1
            result['skipped_capture_late'] += latest - index
            row = rows[latest]
            index = latest + 1
            seq = row['seq']
            observed_ns = origin + row['observedNs'] - first_observed
            raw = cv2.imread(str(capture / f'{seq:06d}.png'), cv2.IMREAD_UNCHANGED)
            color = cv2.imread(str(capture / f'{seq:06d}.jpg'))
            if raw is None or color is None:
                raise ValueError(f'缺原彩深文件 seq={seq}')
            original = row['original']
            epoch = row['sourceEpoch']
            fact = front.observe(raw, scale, session=replay_session,
                epoch=epoch, seq=seq, sdk_frame=original['depthFrame'],
                observed_ns=observed_ns, now_ns=time.monotonic_ns())
            if fact['status'] == 'blocked' and len(front.history) == 3:
                fact = {**fact, '_overlap_mask': np.logical_and.reduce(
                    [entry[1] for entry in front.history])}
            frame = Frame(source_capture=str(capture), run_id=capture.name,
                session_id=replay_session, stream_id=f'd435i-rgbd:epoch{epoch}',
                frame_id=f'{replay_session}:epoch{epoch}:{seq}',
                rgb_frame_id=original['colorFrame'], depth_frame_id=original['depthFrame'],
                rgb_timestamp_ms=original['colorTimestampMs'],
                depth_timestamp_ms=original['depthTimestampMs'],
                clock=original['colorClock'], depth_clock=original['depthClock'],
                rgb=color, depth=raw, calibration=calibration)
            if queue.full():
                queue.get_nowait()
                result['skipped_pose_pending'] += 1
            queue.put_nowait((frame, fact, observed_ns, epoch))
            result['captured'] += 1
        await queue.put(None)

    async def pose_loop():
        while True:
            item = await queue.get()
            if item is None:
                break
            frame, fact, observed_ns, epoch = item
            pose_start_ns = time.monotonic_ns()
            pose = await asyncio.to_thread(tracker.update, frame)
            pose = dict(pose, source_epoch=epoch)
            decision = await asyncio.to_thread(approach.observe,
                frame.depth, fact, pose, calibration,
                observed_ns=observed_ns, source_epoch=epoch)
            published_ns = time.monotonic_ns()
            remaining_ms = (observed_ns + 500_000_000 - published_ns) / 1e6
            if remaining_ms <= 0:
                result['skipped_expired_at_publish'] += 1
            elif decision['imminent']:
                source.bind_frame({'front_surface': fact}, epoch,
                    int(fact['seq']), observed_ns)
                try:
                    source.request('front_surface', epoch, int(fact['seq']),
                        observed_ns + 500_000_000)
                finally:
                    source.clear_frame()
            elif source.active_key and source.active_key[0] == 'front_surface':
                source.cancel_independent_loss(allow_tail=fact['status'] == 'unknown')
            result['pose_processed'] += 1
            result['rows'].append({'seq': int(fact['seq']),
                'original_observed_ns': rows[0]['observedNs'] + observed_ns - origin,
                'front_status': fact['status'], 'pose_state': pose.get('tracking'),
                'pose_reference_epoch': pose.get('reference_epoch'),
                'approach_status': decision['status'],
                'imminent': decision['imminent'],
                'long_window': decision.get('long_window'),
                'short_window': decision.get('short_window'),
                'remaining_ms': round(remaining_ms, 2),
                'pose_and_surface_ms': round((published_ns - pose_start_ns) / 1e6, 2)})

    await asyncio.gather(capture_loop(), pose_loop())
    messages = list(source.queue.queue)
    risks = [row for row in messages if row.get('type') == 'scene.result']
    result['risk_messages'] = len(risks)
    result['risk_ids'] = sorted({row['data']['risk_segment_id'] for row in risks})
    result['first_risk_seq'] = (int(risks[0]['message_id'].split('frame')[-1])
                                if risks else None)
    result['min_risk_remaining_ms'] = min((row['remaining_ms'] for row in result['rows']
        if row['imminent'] and row['remaining_ms'] > 0), default=None)
    timings = [row['pose_and_surface_ms'] for row in result['rows']]
    result['pose_p95_ms'] = (sorted(timings)[int(.95 * (len(timings) - 1))]
                              if timings else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--range', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    first, last = [int(value) for value in args.range.split(':', 1)]
    report = asyncio.run(replay(args.capture, args.calibration, first, last))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('mode', 'captured',
        'pose_processed', 'skipped_capture_late', 'skipped_pose_pending',
        'risk_messages', 'risk_ids', 'first_risk_seq', 'min_risk_remaining_ms',
        'pose_p95_ms')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

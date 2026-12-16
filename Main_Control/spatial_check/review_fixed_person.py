"""用一个固定人体轮廓核对一段已采集的原生深度，输出逐帧依据。"""
import argparse
from collections import Counter
import json
from pathlib import Path

from check import inspect
from fixed_lane import summarize_lanes
from review_depth_repeatability import analyze as analyze_repeatability


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def review(capture, profile_path, person_path):
    capture = capture.resolve()
    raw = read(capture / 'result.json')
    profile = read(profile_path)
    body = read(person_path)['body']
    rows = []
    for phase in raw['phases']:
        if not phase['frames']:
            continue
        first_row = len(rows)
        for frame in phase['frames']:
            observed = frame['observedNs'] / 1e9
            spec = dict(schema='spatial-check-input.v1',
                        depth=dict(png=frame['file'], scale_m=raw['scale_m'],
                                   source=f"{capture.name}/SDK-{frame['sdkFrame']}"),
                        intrinsics=raw['intrinsics'], scope=profile['scope'],
                        camera_to_world=profile['camera_to_world'], body=body,
                        boot_id='offline-unrecorded', session_id=capture.name,
                        stage_label='固定单人几何开发核对', frame_number=frame['sdkFrame'],
                        evaluation_mode='offline_replay', age_origin='offline_injected',
                        sdk_timestamp_ms=frame['sdkDepthMs'], sdk_timestamp_domain=None,
                        frame_monotonic_s=observed, evaluation_monotonic_s=observed,
                        max_age_s=.5, max_age_source='重算时使用原观察时刻')
            result = inspect(spec, capture)
            lanes = summarize_lanes(result)
            observed_band = lanes['widest_fully_observed_band']
            rows.append(dict(sdkFrame=frame['sdkFrame'], phase=phase['name'],
                             verdict=result['verdict'], movementPermission=result['movement_permission'],
                             requiredWidthM=result['required_width_m'], checkedHeightM=result['analysis_height_m'],
                             blockedZ=result['blocked_z_m'], unknownZ=result['unknown_z_m'],
                             maxStraightObservedStripM=observed_band['width_m'] if observed_band else 0.,
                             parallelLane=lanes,
                             issues=result['corridor_issues']))
        phase_frames = [dict(file=f['file'],frame_number=f['sdkFrame'],host_monotonic_ns=f['observedNs'],
                             sdk_timestamp_ms=f['sdkDepthMs'],sdk_timestamp_domain='offline-unrecorded')
                        for f in phase['frames']]
        evidence = analyze_repeatability(capture.name, phase['name'], spec, phase_frames, capture,
                                         raw['scale_m'], raw['intrinsics'], rows[first_row:])
        for row, temporal in zip(rows[first_row:], evidence):
            row['depthEvidence'] = temporal['repeatability']
    if not rows:
        raise ValueError('没有可核对的深度帧')
    counts = Counter(row['verdict'] for row in rows)
    parallel_count = sum(row['parallelLane']['nearest_fully_observed_body_center'] is not None for row in rows)
    return dict(sourceCapture=capture.name, spatialProfile=profile['id'], body=body,
                counts=dict(counts), allFramesCandidate=all(row['verdict']=='通过候选' for row in rows),
                framesWithParallelCandidate=parallel_count,
                evidenceMeaning='原始空间判定与短时深度重复性分别记录，重复性不撤销原停步要求',
                movementPermission=False, frames=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('capture', 'profile', 'person', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    output = review(args.capture, args.profile, args.person)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf8')
    quality_counts=Counter(row['depthEvidence']['depth_status'] for row in output['frames'])
    print(json.dumps(dict(rawVerdicts=output['counts'],depthEvidence=dict(quality_counts)),ensure_ascii=False))

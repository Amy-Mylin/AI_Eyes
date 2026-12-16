"""只读已存佩戴原帧与位姿结果，列出当前圆柱绕行证书的具体缺项。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from connected_bypass_candidate import ConnectedBypassCandidate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--pose-report', required=True, type=Path)
    parser.add_argument('--chair-review', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    seqs = (3435, 3437, 3439, 3455)
    rows = [json.loads(line) for line in (args.capture / 'events.jsonl').open(encoding='utf-8')]
    source = next(row for row in rows if row.get('kind') == 'source' and row.get('sourceEpoch') == 1)
    observations = {row['seq']: row for row in rows if row.get('kind') == 'observation'
                    and row.get('seq') in seqs}
    pose_rows = {row['seq']: row for row in json.loads(args.pose_report.read_text(encoding='utf-8'))['rows']
                 if row['seq'] in seqs}
    review = json.loads(args.chair_review.read_text(encoding='utf-8'))
    recording_context_id = sha(args.capture / 'events.jsonl') + ':' + source['session']
    review_rows = {row['seq']: row for row in review['rows'] if row['seq'] in seqs}
    if any(len(items) != len(seqs) for items in (observations, pose_rows, review_rows)):
        raise ValueError('原事件、同源局部位姿或椅侧复核缺帧')
    trial_width = .497 + 2 * .05
    body_radius = math.hypot(.497 / 2 + .05, .245 / 2 + .05)
    results = []
    for seq in seqs:
        row = observations[seq]
        original = row['original']
        pose_row = pose_rows[seq]['after']
        stream_id = f'd435i-rgbd:source_epoch_{row["sourceEpoch"]}'
        spec = {
            'source_capture': args.capture.name, 'stream_id': stream_id,
            'source_epoch': row['sourceEpoch'], 'session_id': row['session'],
            'source_frame_id': str(seq), 'frame_number': original['depthFrame'],
            'frame_monotonic_s': row['observedNs'] / 1e9,
            'evaluation_monotonic_s': row['emittedNs'] / 1e9,
            'max_age_s': (row['validUntilNs'] - row['observedNs']) / 1e9,
            'sdk_timestamp_ms': original['depthTimestampMs'],
            'sdk_timestamp_domain': original['depthClock'],
            'evaluation_mode': 'offline_replay', 'age_origin': 'offline_injected',
            'boot_id': None,  # 旧采集事件未记录boot ID；不伪装成有同boot证明。
            'source_boot_id_unknown': True, 'recording_context_id': recording_context_id,
            'evaluation_session_id': row['session'],
            'depth': {'png': f'{seq:06d}.png', 'scale_m': source['depthScaleM'],
                      'source': '原62d5保存深度'},
            'intrinsics': source['depthIntrinsics'],
            'body': {'width_m': .497, 'depth_m': .245, 'height_m': 1.78,
                     'clearance_m': .05, 'source': '用户本轮固定试验人体参数'},
        }
        pose = {'tracking': pose_row['tracking'], 'T_anchor_camera': pose_row.get('T_anchor_camera'),
                'reference_epoch': pose_row['referenceEpoch'], 'frame_id': str(seq),
                'session_id': row['session'], 'source_capture': args.capture.name,
                'stream_id': stream_id, 'source_epoch': row['sourceEpoch'],
                'depth_frame_id': original['depthFrame'],
                'rgb_frame_id': original['colorFrame'], 'evidence_mode': 'offline_replay',
                'clock': original['colorClock'], 'rgb_timestamp_ms': original['colorTimestampMs'],
                'valid_until_ms': pose_row.get('validUntilMs')}
        candidate = ConnectedBypassCandidate().update(spec, args.capture, pose, {}, {}, None)
        if candidate['movement_permission'] or candidate['left']['certificate'] or candidate['right']['certificate']:
            raise AssertionError('缺佩戴几何和完整观察时不应产生绕行证书')
        rgb, depth = args.capture / f'{seq:06d}.jpg', args.capture / f'{seq:06d}.png'
        slices = review_rows[seq]['slices']
        sensitivity = []
        for part in slices:
            sensitivity.append({'z_m': part['zM'],
                                'left_max_delta_plus_error_m_from_optimistic_slice':
                                    round(part['lowerUpperM']['left'][1] / 2 - body_radius, 4),
                                'right_max_delta_plus_error_m_from_optimistic_slice':
                                    round(part['lowerUpperM']['right'][1] / 2 - body_radius, 4),
                                'meaning': '仅此固定观察带乐观宽度上界的敏感性；负值表示即使δ+ε=0也不足，非完整绕行结论'})
        results.append({'seq': seq, 'sourceEpoch': row['sourceEpoch'],
                        'sourceClock': original['depthClock'],
                        'originalDepthFrame': original['depthFrame'],
                        'originalColorFrame': original['colorFrame'],
                        'originalObservedNs': row['observedNs'],
                        'originalValidUntilNs': row['validUntilNs'],
                        'depthSha256': sha(depth), 'rgbSha256': sha(rgb),
                        'localPoseTracking': pose_row['tracking'],
                        'floorPatchOffsetDisagreementM': review_rows[seq]['offsetDisagreementM'],
                        'slices': slices, 'sliceSensitivity': sensitivity,
                        'candidate': candidate})
    report = {'schema': 'real-chair-bypass-gap.v1',
              'source': args.capture.name, 'seqs': list(seqs),
              'eventsSha256': sha(args.capture / 'events.jsonl'),
              'poseReportSha256': sha(args.pose_report),
              'chairReviewSha256': sha(args.chair_review),
              'candidateModuleSha256': sha(Path(__file__).with_name('connected_bypass_candidate.py')),
              'required_body_width_with_clearance_m': trial_width,
              'body_circumradius_m': body_radius,
              'scope': '仅已保存62d5原帧、同源位姿重算及侧向截面复核；未补充佩戴标定或身体中心偏移上界',
              'movement_permission': False, 'rows': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'source': report['source'], 'seqs': report['seqs'],
                      'requiredWidthM': trial_width,
                      'poseTracking': [item['localPoseTracking'] for item in results],
                      'missingReasons': sorted({item['reason'] for row in results
                                                for item in row['candidate']['left']['missing']}),
                      'movementPermission': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()

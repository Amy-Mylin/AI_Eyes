"""从已保存真实原始彩深连续重算近地风险，只输出隔离合同候选记录。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2

from producer import ObstacleContractPlayer, make_candidate_runtime


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--session-dir', type=Path, required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--synthetic-start-after-ns', type=int)
    parser.add_argument('--synthetic-completion-ns', type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.release.resolve()))
    import recovery_runtime
    from near_ground import TRIAL_PROFILE
    from replay_ground_recovery import ForbiddenDevice, UnsupportedRetry

    if args.first > args.last:
        raise ValueError('帧区间无效')
    source_meta = None
    observations = {}
    event_file = args.session_dir / 'events.jsonl'
    with event_file.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if row.get('kind') == 'source':
                source_meta = row
            elif row.get('kind') == 'observation' and args.first <= row.get('seq', -1) <= args.last:
                observations[row['seq']] = row
    if source_meta is None or len(observations) != args.last - args.first + 1:
        raise ValueError('连续原始会话或来源资料不完整')

    current_ns = [observations[args.first]['emittedNs']]
    source = ObstacleContractPlayer(session=source_meta['session'],
        producer_id='ground-contract-replay', clock_id='saved-box-monotonic',
        evidence_mode='replay', max_pending=128, clock=lambda: current_ns[0])
    runtime = make_candidate_runtime(sensor=ForbiddenDevice(), rs=ForbiddenDevice(),
        intrinsics=source_meta['depthIntrinsics'], scale=source_meta['depthScaleM'],
        session=source_meta['session'], epoch=source_meta['sourceEpoch'],
        record=lambda row: None, ground_profile=dict(TRIAL_PROFILE), source=source)
    messages = []
    states = Counter()
    first_risk_ns = None
    started_at_seq = None
    completion_at_seq = None
    with patch.object(recovery_runtime, 'AutoReobserveSession', UnsupportedRetry):
        for seq in range(args.first, args.last + 1):
            old = observations[seq]
            current_ns[0] = old['emittedNs']
            if (args.synthetic_start_after_ns is not None and first_risk_ns is not None
                    and started_at_seq is None
                    and current_ns[0] >= first_risk_ns + args.synthetic_start_after_ns):
                with source.lock:
                    risk_id, active = source._risk_id, source.active_key
                if risk_id and active and runtime.mark_started(risk_id, source_meta['sourceEpoch'],
                                                                 active[2]):
                    started_at_seq = seq
            if (args.synthetic_completion_ns is not None and first_risk_ns is not None
                    and completion_at_seq is None
                    and current_ns[0] >= first_risk_ns + args.synthetic_completion_ns):
                with source.lock:
                    risk_id, active = source._risk_id, source.active_key
                if risk_id and active and runtime.mark_completed(risk_id, source_meta['sourceEpoch'],
                                                                   active[2]):
                    completion_at_seq = seq
            raw = cv2.imread(str(args.session_dir / f'{seq:06d}.png'), cv2.IMREAD_UNCHANGED)
            color = cv2.imread(str(args.session_dir / f'{seq:06d}.jpg'), cv2.IMREAD_COLOR)
            if raw is None or color is None:
                raise ValueError(f'原始彩深缺失：{seq}')
            old_gap = old.get('gapEvidence')
            old_near = old_gap and old_gap.get('reason') == 'near_ground'
            prior = {'state': 'unknown' if old_near else old['state'],
                     'candidate': None if old_near else old.get('candidate'),
                     'gap_evidence': None if old_near else old_gap,
                     'metrics': old.get('metrics'),
                     'text': '当前空间未确认' if old_near else old['text']}
            with patch.object(recovery_runtime.time, 'monotonic_ns',
                              return_value=current_ns[0]):
                result = runtime.observe(raw, color, prior, seq=seq,
                    observed_ns=old['observedNs'], sdk_frame=old['original']['depthFrame'])
            status = (result.get('nearGround') or {}).get('status', 'unknown')
            states[status] += 1
            if not result['stopRequired'] or result['footSpaceConfirmed']:
                raise AssertionError(f'错误通行许可：{seq}')
            while not source.queue.empty():
                message = source.queue.get_nowait()
                messages.append(message)
                if first_risk_ns is None and message['type'] == 'scene.result':
                    first_risk_ns = message['timestamp_mono_ms'] * 1_000_000
            with source.lock:
                while source.withdrawals:
                    messages.append(source.withdrawals.popleft())
    runtime.close()
    with source.lock:
        while source.withdrawals:
            messages.append(source.withdrawals.popleft())
    risk_messages = [m for m in messages if m['type'] == 'scene.result']
    withdrawals = [m for m in messages if m['type'] == 'spatial.risk.withdrawn']
    result = {
        'schema': 'ground-contract-candidate-replay.v1', 'simulationOnly': True,
        'session': source_meta['session'], 'range': [args.first, args.last],
        'sourceEventSha256': sha256(event_file),
        'candidateSourceSha256': sha256(Path(__file__).parent / 'producer.py'),
        'releaseRecoverySha256': sha256(args.release / 'recovery_runtime.py'),
        'releaseNearGroundSha256': sha256(args.release / 'near_ground.py'),
        'statusCounts': dict(states), 'riskMessageCount': len(risk_messages),
        'withdrawalCount': len(withdrawals), 'dropped': source.dropped,
        'firstRisk': risk_messages[0] if risk_messages else None,
        'riskSegmentIds': sorted({m['data']['risk_segment_id'] for m in risk_messages}),
        'syntheticStart': None if args.synthetic_start_after_ns is None else {
            'afterNs': args.synthetic_start_after_ns, 'appliedAtSeq': started_at_seq},
        'syntheticCompletion': None if args.synthetic_completion_ns is None else {
            'afterNs': args.synthetic_completion_ns, 'appliedAtSeq': completion_at_seq},
        'messages': messages,
        'actualAudioPlayed': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'messages'},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()

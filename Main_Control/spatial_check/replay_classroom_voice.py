"""只读已算的几何frames.jsonl，按原评估时钟核语音后级；不读PNG或播放器。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from classroom_audio import VoiceSemantics
from replay_classroom_recovery import SilentVoice


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(frames_path, expected_sha, original_events_path, out):
    actual = digest(frames_path)
    if actual != expected_sha:
        raise ValueError('冻结几何frames.jsonl SHA不符，拒绝混版')
    out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in frames_path.read_text(encoding='utf-8').splitlines() if line]
    original = {row['seq']: row for line in original_events_path.read_text(encoding='utf-8').splitlines()
                if line and (row := json.loads(line)).get('kind') == 'observation'}
    player = SilentVoice()
    voice = None
    epoch = None
    for row in rows:
        if row['sourceEpoch'] != epoch:
            if voice is not None:
                player.cancel('来源epoch改变', reset_segment=True)
            epoch = row['sourceEpoch']
            voice = VoiceSemantics(player, epoch)
        observed = row['observedNs']
        source = original.get(row['seq'])
        if (source is None or source['session'] != row['session']
                or source['sourceEpoch'] != epoch or source['observedNs'] != observed):
            raise ValueError(f'帧 {row["seq"]} 与原观察来源不符')
        raw_deadline = row['originalDeadlineNs']
        proof_deadline = row['newDecisionDeadlineNs']
        now = row['evaluationNs']
        if raw_deadline != observed + 500_000_000 or proof_deadline > raw_deadline:
            raise ValueError(f'帧 {row["seq"]} 原时钟或正向期限无效')
        voice.tick(now)
        gap_evidence = row.get('gapEvidence')
        if gap_evidence is None and row['newState'] == source['state']:
            gap_evidence = source.get('gapEvidence')
        voice.observe(state=row['newState'], text=(
            source['text'] if row['newState'] == source['state'] else
            '先停一下，等待重新确认' if gap_evidence and gap_evidence.get('reason') == 'held' else
            '前方可见空隙出现新遮挡，先停一下' if row['newState'] == 'blocked'
            else '可见空隙候选，通路待确认' if row['newState'] == 'candidate'
            else '可见空隙待确认'), epoch=epoch, seq=row['seq'],
            observed_ns=observed, now_ns=now, deadline_ns=proof_deadline,
            source_deadline_ns=raw_deadline,
            recovery_trend=row.get('recoveryTrend'),
            occlusion_event=row.get('occlusionExit'),
            gap_evidence=gap_evidence)
    counts = Counter((e['kind'], e.get('phrase')) for e in player.events)
    report = {'schema': 'classroom-voice-downstream-replay.v1',
              'evidence': 'frozen_geometry_frames_original_evaluation_clock_fake_player',
              'source_frames_sha256': actual, 'frames': len(rows),
              'original_events_sha256': digest(original_events_path),
              'counts': {f'{kind}:{phrase}': count for (kind, phrase), count in counts.items()},
              'events': player.events,
              'voice_source_sha256': digest(Path(__file__).with_name('classroom_audio.py')),
              'runner_source_sha256': digest(Path(__file__).with_name('classroom_runner.py')),
              'actual_sound': False,
              'limits': '未重算Z16或空间几何，静音语义请求不证明用户听到'}
    (out/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--expected-sha', required=True)
    parser.add_argument('--original-events', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.frames, args.expected_sha, args.original_events, args.out)
    print(json.dumps({'frames': result['frames'], 'counts': result['counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

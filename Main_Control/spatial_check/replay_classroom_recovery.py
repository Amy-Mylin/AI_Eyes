"""只读已封口教室原Z16，注入原评估时钟复算恢复票；绝不打开相机/音频。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from classroom_audio import VoiceSemantics
from classroom_runner import BoxMonitor


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SilentVoice:
    """只记语义请求和撤销，不生成播放器进程或实声回执。"""

    def __init__(self):
        self.key = None
        self.events = []

    def request(self, phrase, epoch, seq, deadline_ns=None):
        key = phrase, epoch
        if key != self.key:
            self.key = key
            self.events.append({'kind': 'semantic_request_only', 'phrase': phrase,
                                'source_epoch': epoch, 'source_seq': seq,
                                'deadline_ns': deadline_ns})

    def cancel(self, reason, *, reset_segment=False):
        if self.key is not None:
            self.events.append({'kind': 'semantic_cancel_only', 'phrase': self.key[0],
                                'source_epoch': self.key[1], 'reason': reason})
        if reset_segment:
            self.key = None

    def rearm(self, phrase, epoch):
        if self.key == (phrase, epoch):
            self.key = None
        return True


def run(events_path, images, out, *, occlusion_exit_trial=False):
    rows = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line]
    observed = [row for row in rows if row.get('kind') == 'observation']
    sources = {row['sourceEpoch']: row for row in rows if row.get('kind') == 'source'}
    if not observed or any(row['mode'] != 'live' for row in observed):
        raise ValueError('仅接已封口真实live观察记录')
    session = observed[0]['session']
    if any(row['session'] != session for row in observed):
        raise ValueError('原观察跨session')
    out.mkdir(parents=True, exist_ok=False)
    player = SilentVoice()
    monitor = voice = None
    previous_epoch = None
    reference = []
    counts = Counter()
    with (out/'frames.jsonl').open('x', encoding='utf-8') as stream:
        for original in observed:
            seq, epoch = original['seq'], original['sourceEpoch']
            if epoch != previous_epoch:
                if previous_epoch is not None:
                    player.cancel('原来源epoch改变', reset_segment=True)
                if epoch not in sources:
                    raise ValueError(f'epoch {epoch} 缺原流参数')
                monitor = BoxMonitor(session, epoch,
                    recovery_mode=not occlusion_exit_trial,
                    occlusion_exit_mode=occlusion_exit_trial)
                voice = VoiceSemantics(player, epoch)
                previous_epoch = epoch
            path = images / f'{seq:06d}.png'
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.dtype != np.uint16 or raw.shape != (480, 640):
                raise ValueError(f'原深度Z16缺失或形状无效：{seq}')
            observed_ns, now_ns = original['observedNs'], original['emittedNs']
            if original['validUntilNs'] != observed_ns + 500_000_000:
                raise ValueError(f'原帧 {seq} 截止点不符')
            voice.tick(now_ns)
            result = monitor.update(raw, sources[epoch]['depthScaleM'], seq,
                                    observed_ns, now_ns=now_ns)
            decision_deadline = min(original['validUntilNs'],
                                    result.get('decision_deadline_ns', original['validUntilNs']))
            voice.observe(state=result['state'], text=result['text'], epoch=epoch,
                          seq=seq, observed_ns=observed_ns, now_ns=now_ns,
                          deadline_ns=decision_deadline,
                          source_deadline_ns=original['validUntilNs'],
                          recovery_trend=result.get('recovery_trend'),
                          occlusion_event=result.get('occlusion_exit'),
                          gap_evidence=result.get('gap_evidence'))
            if result.get('reference_quality') and not any(r['epoch'] == epoch for r in reference):
                reference.append({'epoch': epoch, **result['reference_quality']})
            counts[f"{epoch}:{result['state']}"] += 1
            line = {'session': session, 'sourceEpoch': epoch, 'seq': seq,
                    'observedNs': observed_ns, 'evaluationNs': now_ns,
                    'originalDeadlineNs': original['validUntilNs'],
                    'newDecisionDeadlineNs': decision_deadline,
                    'originalState': original['state'], 'newState': result['state'],
                    'originalMetrics': original.get('metrics'), 'rawMetrics': result['metrics'],
                    'recoveryMetrics': result.get('recovery_metrics'),
                    'recoveryTrend': result.get('recovery_trend'),
                    'occlusionExit': result.get('occlusion_exit'),
                    'decisionSources': (result.get('recovery_trend') or {}).get('held_sources', []),
                    'outputGap': (result.get('recovery_trend') or {}).get('output_gap', False),
                    'candidate': result['candidate'], 'movementPermission': False,
                    'depthSha256': digest(path)}
            if 'gap_evidence' in result:
                line['gapEvidence'] = result['gap_evidence']
            stream.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + '\n')
    summary = {'schema': 'classroom-recovery-file-replay.v1',
               'evidence': 'original_live_z16_with_injected_original_evaluation_clock',
               'session': session, 'events_sha256': digest(events_path),
               'source_frames': len(observed), 'source_epochs': sorted(sources),
               'mode': 'occlusion_exit_trial' if occlusion_exit_trial else 'recovery_votes',
               'reference_quality': reference, 'states': dict(counts),
               'semantic_requests_only': player.events,
               'source_sha256': {name: digest(Path(__file__).with_name(name)) for name in
                                 ('classroom_runner.py', 'classroom_recovery.py',
                                  'continuous_box.py', 'continuous_chairs.py',
                                  'classroom_audio.py', 'classroom_occlusion_exit.py')},
               'limits': '纯文件/原时钟静音回放；不是现场恢复、实际播音或通行许可'}
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                           allow_nan=False), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--occlusion-exit-trial', action='store_true',
                        help='显式纯文件物理退出试验；旧恢复票CLI默认行为不变')
    args = parser.parse_args()
    summary = run(args.events, args.images, args.out,
                  occlusion_exit_trial=args.occlusion_exit_trial)
    print(json.dumps({'session': summary['session'], 'source_frames': summary['source_frames'],
                      'states': summary['states']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

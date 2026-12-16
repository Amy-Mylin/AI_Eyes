"""用已真实计算的几何结果回放生产接合层；不重算像素、不接设备。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import wave

import numpy as np

from classroom_audio import VoiceSemantics
from classroom_runner import BoxMonitor


class WaveBudget:
    """只模拟语句时长及证据期限，不能当作实际声卡回执。"""

    def __init__(self, assets, latency_ms):
        self.durations = {}
        for name in ('unknown', 'blocked', 'narrow', 'restored'):
            with wave.open(str(assets / (name + '.wav'))) as sound:
                self.durations[name] = round(sound.getnframes() / sound.getframerate() * 1e9)
        self.latency = round(latency_ms * 1e6)
        self.now = 0
        self.active = None
        self.last_key = None
        self.last_seq = -1
        self.events = []

    def advance(self, now):
        self.now = now
        if self.active is None:
            return
        phrase, start, deadline = self.active
        complete = start + self.latency + self.durations[phrase]
        if complete <= now and complete < deadline:
            self.events.append({'kind': 'simulated_completed', 'phrase': phrase,
                                'at_ns': complete})
            self.active = None
        elif deadline <= now:
            self.cancel('当前语义证据到期')

    def request(self, phrase, epoch, seq, deadline=None):
        if deadline is None or self.now >= deadline:
            return
        key = phrase, epoch
        if key == self.last_key:
            if seq <= self.last_seq:
                return
            self.last_seq = seq
            if self.active:
                self.active = (phrase, self.active[1], deadline)
            return
        self.cancel('新语义抢占')
        self.last_key, self.last_seq = key, seq
        self.active = (phrase, self.now, deadline)
        self.events.append({'kind': 'simulated_started', 'phrase': phrase,
                            'seq': seq, 'at_ns': self.now})

    def cancel(self, reason, *, reset_segment=False):
        if self.active:
            self.events.append({'kind': 'simulated_cancelled', 'phrase': self.active[0],
                                'reason': reason, 'at_ns': self.now})
            self.active = None
        if reset_segment:
            self.last_key, self.last_seq = None, -1


def run(facts, baseline_path, reference_path, assets, out, latency_ms):
    data = facts.read_bytes()
    rows = [json.loads(line) for line in data.decode('utf-8').splitlines() if line]
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    first = rows[0]
    monitor = BoxMonitor(first['session'], first['epoch'], occlusion_exit_mode=True)
    monitor.baseline = np.load(baseline_path)
    monitor.roi = reference['roi']
    monitor.baseline_gap = reference['baseline_gap_px']

    class RecordedGeometry:
        current = None

        def update(self, *args, **kwargs):
            row = self.current
            assert kwargs['seq'] == row['seq']
            assert kwargs['observed_ns'] == row['observed_ns']
            assert kwargs['now_ns'] == row['evaluation_ns']
            return row

    recorded = RecordedGeometry()
    monitor.occlusion = recorded
    player = WaveBudget(assets, latency_ms)
    voice = VoiceSemantics(player, first['epoch'])
    # 占位数组不作为任何几何依据；下列三个边界只取已封口的原计算结果。
    placeholder = np.zeros((480, 640), np.uint16)
    decisions = []
    with patch('classroom_runner.visible_pair', side_effect=lambda _: recorded.current['pair']), \
         patch('classroom_runner.change_metrics', side_effect=lambda *args: recorded.current['raw_metrics']):
        for row in rows:
            recorded.current = row
            now = row['evaluation_ns']
            player.advance(now)
            voice.tick(now)
            result = monitor.update(placeholder, .001, row['seq'], row['observed_ns'], now_ns=now)
            voice.observe(state=result['state'], text=result['text'], epoch=row['epoch'],
                          seq=row['seq'], observed_ns=row['observed_ns'], now_ns=now,
                          deadline_ns=row['deadline_ns'], source_deadline_ns=row['deadline_ns'],
                          occlusion_event=result['occlusion_exit'])
            decisions.append({'seq': row['seq'], 'state': result['state'],
                              'B': result['occlusion_exit']['b_visible_gap_reappeared'],
                              'event': result['occlusion_exit']['restored_semantic_request_only']})
    player.cancel('文件结束')
    assert hashlib.sha256(facts.read_bytes()).digest() == hashlib.sha256(data).digest()
    result = {'schema': 'recorded-geometry-production-adapter-replay.v1',
              'evidence': '预计算真实几何跨组件边界回放；没有重新计算PNG像素',
              'facts_sha256': hashlib.sha256(data).hexdigest(), 'frames': len(rows),
              'placeholder_never_used_as_geometry': True,
              'box_3200_3800': dict(Counter(x['state'] for x in decisions if 3200 <= x['seq'] <= 3800)),
              'restored_event_seqs': [x['seq'] for x in decisions if x['event']],
              'wave_counts': dict(Counter(x['kind'] + ':' + x['phrase'] for x in player.events)),
              'wave_events': player.events, 'assumed_start_latency_ms': latency_ms,
              'wave_duration_ns': player.durations,
              'actual_device_sound': False, 'full_pixel_pipeline_verified': False,
              'limits': '真实盒端新整版PNG集成回放因网络中断待做；模拟完播不代表用户听到。'}
    out.mkdir(parents=True, exist_ok=False)
    (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--facts', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--latency-ms', type=float, default=200)
    args = parser.parse_args()
    report = run(args.facts, args.baseline, args.reference, args.assets, args.out, args.latency_ms)
    print(json.dumps({k: v for k, v in report.items() if k != 'wave_events'}, ensure_ascii=False))

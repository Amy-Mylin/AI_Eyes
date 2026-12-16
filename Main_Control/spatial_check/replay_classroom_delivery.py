"""用原Z16复算逐帧结果和假播放器时钟核恢复短句；不调用声卡。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import wave

from classroom_audio import VoiceSemantics


class TimedPlayer:
    def __init__(self, duration_ns, start_delay_ns):
        self.duration_ns = duration_ns
        self.start_delay_ns = start_delay_ns
        self.now = 0
        self.voice = None
        self.active = None
        self.attempted = set()
        self.events = []

    def _emit(self, state, item, at):
        phrase, epoch, seq, _, _ = item
        if phrase != 'restored':
            return
        row = {'state': state, 'phrase': phrase, 'sourceEpoch': epoch,
               'sourceSeq': seq, 'atNs': at}
        self.events.append(row)
        if self.voice is not None:
            self.voice.audio_event(row)

    def advance(self, now):
        self.now = now
        if self.active is None:
            return
        phrase, epoch, seq, deadline, start = self.active
        scheduled = getattr(self, 'scheduled', None)
        if scheduled is not None:
            if deadline <= min(now, scheduled):
                self.active = None
                self.scheduled = None
                return
            if scheduled <= now:
                self.active = (phrase, epoch, seq, deadline, scheduled)
                self.scheduled = None
                self._emit('started', self.active, scheduled)
                start = scheduled
        if start is None:
            return
        complete_at = start + self.duration_ns
        if complete_at <= now and complete_at < deadline:
            item = self.active
            self.active = None
            self._emit('completed', item, complete_at)
        elif deadline <= now:
            item = self.active
            self.active = None
            self._emit('cancelled', item, deadline)

    def request(self, phrase, epoch, seq, deadline_ns=None):
        if phrase != 'restored':
            self.cancel('状态切换')
            return
        if deadline_ns is None or self.now >= deadline_ns:
            return
        key = phrase, epoch
        if self.active is not None and self.active[:2] == key:
            self.active = (phrase, epoch, seq, deadline_ns, self.active[4])
            return
        if key in self.attempted:
            return
        self.cancel('状态切换')
        self.attempted.add(key)
        self.active = (phrase, epoch, seq, deadline_ns, None)
        self.scheduled = self.now + self.start_delay_ns

    def cancel(self, reason, *, reset_segment=False):
        if self.active is not None:
            item = self.active
            self.active = None
            self.scheduled = None
            self._emit('cancelled', item, self.now)

    def rearm(self, phrase, epoch):
        if self.active is not None and self.active[:2] == (phrase, epoch):
            return False
        self.attempted.discard((phrase, epoch))
        return True


def run(frames, wav, start_delay_ms):
    with wave.open(str(wav), 'rb') as sound:
        duration = round(sound.getnframes() / sound.getframerate() * 1e9)
    player = TimedPlayer(duration, round(start_delay_ms * 1e6))
    epoch = None
    last = None
    for line in frames.read_text(encoding='utf-8').splitlines():
        if not line:
            continue
        row = json.loads(line)
        now = row['evaluationNs']
        player.advance(now)
        if row['sourceEpoch'] != epoch:
            player.cancel('来源epoch改变')
            epoch = row['sourceEpoch']
            player.voice = VoiceSemantics(player, epoch)
        voice = player.voice
        voice.tick(now)
        voice.observe(state=row['newState'], text=(
            '先停一下，等待重新确认' if (row.get('gapEvidence') or {}).get('reason') == 'held' else
            '前方可见空隙出现新遮挡，先停一下' if row['newState'] == 'blocked'
            else '可见空隙候选，通路待确认' if row['newState'] == 'candidate'
            else '可见空隙待确认'), epoch=epoch, seq=row['seq'],
            observed_ns=row['observedNs'], now_ns=now,
            deadline_ns=row['newDecisionDeadlineNs'],
            source_deadline_ns=row['originalDeadlineNs'],
            occlusion_event=row.get('occlusionExit'),
            gap_evidence=row.get('gapEvidence'))
        last = row
    if last is not None:
        player.advance(last['evaluationNs'] + 1_000_000_000)
        player.voice.tick(player.now)
    return {'schema': 'classroom-recovery-fake-delivery.v1',
            'evidence': 'original_Z16_recomputed_states_fake_player_original_clock',
            'source_frames': sum(1 for line in frames.open(encoding='utf-8') if line.strip()),
            'wav_duration_ns': duration, 'start_delay_ms': start_delay_ms,
            'counts': dict(Counter(row['state'] for row in player.events)),
            'events': player.events, 'actual_player': False, 'user_heard': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--wav', type=Path, required=True)
    parser.add_argument('--start-delay-ms', type=float, default=200)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.frames, args.wav, args.start_delay_ms)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()

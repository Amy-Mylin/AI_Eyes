"""封口现场事件的语音语义假时钟回放；不打开相机或播放器。"""

import collections
import json
from pathlib import Path
import unittest
import wave

from classroom_audio import VoiceSemantics


SOURCE = Path(__file__).parent / 'results/audio_validation_20261112/live_6e4b/events.jsonl'
ASSETS = Path(__file__).parent / 'assets/classroom_audio'


class FakePlayer:
    def __init__(self):
        self.now = 0
        self.active = None
        self.last_key = None
        self.last_seq = -1
        self.finished = set()
        self.events = []
        with wave.open(str(ASSETS/'unknown.wav'), 'rb') as wav:
            self.unknown_duration_ns = round(wav.getnframes() / wav.getframerate() * 1e9)

    def advance(self, now):
        self.now = now
        if self.active is None:
            return
        phrase, epoch, seq, started, deadline = self.active
        complete_at = started + self.unknown_duration_ns if phrase == 'unknown' else started + 10_000_000_000
        if complete_at <= now and complete_at < deadline:
            self.events.append({'state': 'completed', 'phrase': phrase, 'boxNs': complete_at})
            self.finished.add((phrase, epoch))
            self.active = None
        elif deadline <= now:
            self.cancel('原观察到期')

    def request(self, phrase, epoch, seq, deadline=None):
        key = phrase, epoch
        if deadline is not None and self.now >= deadline:
            return
        if key == self.last_key:
            if seq <= self.last_seq:
                return
            self.last_seq = seq
            if self.active and self.active[:2] == key:
                self.active = (phrase, epoch, seq, self.active[3], deadline)
            return
        self.cancel('状态切换')
        self.last_key = key
        self.last_seq = seq
        if key in self.finished:
            return
        self.active = phrase, epoch, seq, self.now, deadline
        self.events.append({'state': 'started', 'phrase': phrase, 'boxNs': self.now})

    def cancel(self, reason, *, reset_segment=False):
        if self.active is not None:
            self.events.append({'state': 'cancelled', 'phrase': self.active[0],
                                'boxNs': self.now, 'reason': reason})
            self.active = None
        if reset_segment:
            self.last_key = None
            self.last_seq = -1


def replay():
    rows = [json.loads(line) for line in SOURCE.read_text(encoding='utf-8').splitlines() if line]
    observations = [row for row in rows if row.get('kind') == 'observation']
    player = FakePlayer()
    voice = VoiceSemantics(player, observations[0]['sourceEpoch'])
    for row in observations:
        now = row['emittedNs']
        player.advance(now)
        voice.tick(now)
        voice.observe(state=row['state'], text=row['text'], epoch=row['sourceEpoch'],
                      seq=row['seq'], observed_ns=row['observedNs'], now_ns=now,
                      deadline_ns=row['validUntilNs'],
                      gap_evidence=row.get('gapEvidence'))
    player.advance(observations[-1]['emittedNs'] + 1_000_000_000)
    voice.tick(player.now)
    return {'schema': 'classroom-voice-fake-clock-replay.v1',
            'evidence': 'sealed_real_observations_with_fake_player_and_original_monotonic_time',
            'observations': len(observations), 'unknown_wav_duration_ns': player.unknown_duration_ns,
            'audio_counts': {f'{state}:{phrase}': count for (state, phrase), count in
                             collections.Counter((e['state'], e['phrase']) for e in player.events).items()},
            'events': player.events, 'original_session': observations[0]['session'],
            'actual_audio_played': False}


class VoiceReplayTests(unittest.TestCase):
    def test_sealed_live_observations_do_not_restart_speech(self):
        result = replay()
        self.assertEqual(result['observations'], 1797)
        self.assertEqual(result['audio_counts'], {'started:unknown': 1, 'completed:unknown': 1})


if __name__ == '__main__':
    unittest.main()

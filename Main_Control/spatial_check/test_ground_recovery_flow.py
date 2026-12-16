"""真实冻结彩深帧驱动恢复运行器的语义回归；所有声音和相机操作均模拟。"""

from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import recovery_runtime
from near_ground import TRIAL_PROFILE
from recovery_runtime import RecoveryRuntime
from replay_ground_recovery import (FakePlayer, ForbiddenDevice, UnsupportedRetry,
                                    _decode, load_events, run_segment)


HERE = Path(__file__).resolve().parent
EVENTS = HERE / 'results/recovery_prepare_20261114/near_ground_batch/events.jsonl'
DEPTH = HERE / 'results/recovery_ground_20261114/ground/frozen225_z16.zip'
RGB = HERE / 'results/recovery_ground_20261114/review/frozen225_rgb.zip'


class GroundRecoveryFlowTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.frames = load_events(EVENTS)

    def _run(self, name, first, last, *, error_phrase=None):
        with ZipFile(DEPTH) as dz, ZipFile(RGB) as cz:
            def read(seq):
                return (_decode(dz.read(f'{seq:06d}.png'), cv2.IMREAD_UNCHANGED),
                        _decode(cz.read(f'{seq:06d}.jpg'), cv2.IMREAD_COLOR))
            return run_segment(name, first, last, self.source, self.frames, read,
                               error_phrase=error_phrase)

    def test_real_box_blocks_and_preempts_on_confirmation_frame(self):
        result = self._run('box', 3155, 3229)
        first = next(row for row in result['rows'] if row['nearGround'] == 'blocked')
        self.assertLessEqual(first['seq'], 3157)
        self.assertEqual(first['cueKind'], 'ground_blocked')
        self.assertEqual(first['audioAttempts'], ['ground_blocked'])
        self.assertGreaterEqual(result['counts']['ground_blocked'], 73)
        self.assertEqual(sum(r['phrase'] == 'ground_blocked'
                             for r in result['playerAttempts']), 1)
        self.assertTrue(all(row['stopRequired'] and not row['footSpaceConfirmed']
                            and not row['movementPermission'] for row in result['rows']))

    def test_real_ground_clear_is_partial_and_audio_error_does_not_flood(self):
        result = self._run('ground', 1713, 1787, error_phrase='ground_seen')
        clear = [row for row in result['rows'] if row['nearGround'] == 'clear']
        self.assertTrue(clear)
        self.assertTrue(all(row['recoveryState'] == 'partial_observation'
                            and row['stopRequired'] for row in clear))
        self.assertEqual(sum(r['phrase'] == 'ground_seen'
                             for r in result['playerAttempts']), 0)
        self.assertEqual(sum(r[0] == 'ground_seen'
                             for r in result['playerRearms']), 0)

    def test_frame_gap_motion_and_pause_revoke_old_facts(self):
        source, frames = self.source, self.frames
        player = FakePlayer()
        runtime = RecoveryRuntime(sensor=ForbiddenDevice(), rs=ForbiddenDevice(),
            intrinsics=source['depthIntrinsics'], scale=source['depthScaleM'],
            session=source['session'], epoch=source['sourceEpoch'],
            record=lambda _: None, player=player, ground_profile=dict(TRIAL_PROFILE))
        with ZipFile(DEPTH) as dz, ZipFile(RGB) as cz, patch.object(
                recovery_runtime, 'AutoReobserveSession', UnsupportedRetry):
            def drive(seq, *, shift=0):
                old = frames[seq]
                raw = _decode(dz.read(f'{seq:06d}.png'), cv2.IMREAD_UNCHANGED)
                color = _decode(cz.read(f'{seq:06d}.jpg'), cv2.IMREAD_COLOR)
                if shift:
                    color = cv2.warpAffine(color,
                        np.float32([[1, 0, shift], [0, 1, 0]]),
                        (color.shape[1], color.shape[0]))
                row = {key: old.get(key) for key in ('state', 'candidate',
                                                    'gap_evidence', 'text')}
                with patch.object(recovery_runtime.time, 'monotonic_ns',
                                  return_value=old['emittedNs']):
                    return runtime.observe(raw, color, row, seq=seq,
                        observed_ns=old['observedNs'],
                        sdk_frame=old['original']['depthFrame'])
            for seq in (3155, 3156, 3157):
                latest = drive(seq)
            self.assertEqual(latest['nearGround']['status'], 'blocked')
            gap = drive(3159)
            self.assertEqual(gap['nearGround']['status'], 'blocked')
            self.assertEqual(gap['localFacts'], [])
            moved = drive(3160, shift=12)
            self.assertTrue(moved['viewStability']['moving'])
            self.assertEqual(moved['nearGround']['status'], 'blocked')
            self.assertEqual(moved['localFacts'], [])
            paused = runtime.machine.update({
                'session': source['session'], 'epoch': source['sourceEpoch'],
                'nowNs': frames[3160]['emittedNs'], 'command': 'pause'})
            self.assertEqual(paused['cueKind'], 'paused')
            self.assertEqual(runtime.machine.update({
                'session': source['session'], 'epoch': source['sourceEpoch'],
                'nowNs': frames[3160]['emittedNs'], 'command': 'pause'})['cue'], None)
            runtime.close()


if __name__ == '__main__':
    main()

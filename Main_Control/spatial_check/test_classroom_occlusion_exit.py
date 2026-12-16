"""已见遮挡退出的小几何反例；不使用相机、声音或行动许可。"""

import unittest
from unittest.mock import patch
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from classroom_occlusion_exit import OcclusionExit
from classroom_runner import BoxMonitor, change_metrics
from classroom_audio import VoiceSemantics
from replay_classroom_occlusion_exit import run


class ExitTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((40, 40), 6000, np.float32)
        self.engine = OcclusionExit(self.base, [0, 0, 40, 40], 'fixture', 1)
        self.pair = {'gap_px': 100}

    def image(self, value=6000, footprint_value=None):
        arr = np.full((40, 40), value, np.float32)
        if footprint_value is not None:
            arr[10:26, 10:26] = footprint_value
        return arr

    def feed(self, seq, arr, *, observed=None, now=None, pair=True):
        observed = seq * 100_000_000 if observed is None else observed
        return self.engine.update(arr, seq=seq, observed_ns=observed,
            now_ns=observed if now is None else now,
            raw_metrics=change_metrics(arr, self.base, [0, 0, 40, 40]),
            pair=self.pair if pair else None, baseline_gap_px=100)

    def establish(self):
        for seq in (1, 2, 3, 4, 5):
            result = self.feed(seq, self.image(footprint_value=2000))
        self.assertGreaterEqual(result['footprint_pixels'], 64)
        self.assertFalse(result['a_local_behind_surface_visible'])

    def test_single_hand_and_missing_cannot_establish_or_recover(self):
        self.feed(1, self.image(footprint_value=2000))
        self.feed(2, self.image())
        result = self.feed(3, self.image())
        self.assertEqual(result['footprint_pixels'], 0)
        self.assertFalse(result['b_visible_gap_reappeared'])
        self.engine = OcclusionExit(self.base, [0, 0, 40, 40], 'fixture', 1)
        self.establish()
        result = self.feed(6, self.image(footprint_value=0))
        self.assertFalse(result['a_local_behind_surface_visible'])
        self.assertGreater(result['a_unknown_fraction'], .75)

    def test_local_surface_exposed_but_far_obstacle_still_vetoes_gap(self):
        self.establish()
        result = self.feed(6, self.image(value=4000))
        self.assertTrue(result['a_local_behind_surface_visible'])
        self.assertFalse(result['b_visible_gap_reappeared'])
        self.assertGreaterEqual(result['near_component_fraction'], .04)
        self.assertFalse(result['movement_permission'])

    def test_five_new_clear_then_two_seconds_only_one_request(self):
        self.establish()
        requests = []
        for seq in range(6, 40):
            result = self.feed(seq, self.image())
            if result['restored_semantic_request_only']:
                requests.append(seq)
        self.assertEqual(len(requests), 1)
        self.assertTrue(result['a_local_behind_surface_visible'])
        self.assertTrue(result['b_visible_gap_reappeared'])
        self.assertFalse(result['movement_permission'])
        with self.assertRaises(ValueError):
            self.feed(39, self.image())

    def test_exact_500ms_gap_resets_b_trend(self):
        self.establish()
        self.feed(6, self.image(), observed=600_000_000)
        result = self.feed(7, self.image(), observed=1_100_000_000)
        self.assertEqual(result['b_count'], 1)
        self.assertFalse(result['restored_semantic_request_only'])

    def test_withdrawal_requires_new_five_frames_and_two_seconds(self):
        self.establish()
        first = []
        for seq in range(6, 34):
            if self.feed(seq, self.image())['restored_semantic_request_only']:
                first.append(seq)
        self.assertEqual(len(first), 1)
        self.assertFalse(self.feed(34, self.image(value=4000))['b_visible_gap_reappeared'])
        retry = []
        for seq in range(35, 64):
            if self.feed(seq, self.image())['restored_semantic_request_only']:
                retry.append(seq)
        self.assertEqual(len(retry), 1)
        self.assertGreaterEqual(retry[0] - 35, 24)

    def test_file_entry_keeps_source_and_unknown_without_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            baseline = np.full((480, 640), 6000, np.float32)
            np.save(root/'baseline.npy', baseline)
            rows = [{'kind': 'source', 'sourceEpoch': 2, 'depthScaleM': .001}]
            for seq in (1, 2, 3):
                self.assertTrue(cv2.imwrite(str(root/f'{seq:06d}.png'),
                                            baseline.astype(np.uint16)))
                observed = seq * 100_000_000
                rows.append({'kind': 'observation', 'session': 'fixture',
                             'sourceEpoch': 2, 'seq': seq,
                             'observedNs': observed, 'emittedNs': observed,
                             'validUntilNs': observed + 500_000_000,
                             'state': 'unknown', 'original': {'depthFrame': seq}})
            (root/'events.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),
                                             encoding='utf-8')
            summary = run(root/'events.jsonl', root, root/'baseline.npy',
                          [292, 268, 411, 465], 100, 2, 1, root/'out')
            self.assertEqual(summary['source_frames'], 3)
            self.assertIsNone(summary['first_stable_surface_seq'])
            self.assertIsNone(summary['first_full_image_gap_b_seq'])
            self.assertFalse(summary['movement_permission'])

    def test_live_adapter_a_alone_never_creates_candidate_or_voice(self):
        monitor = BoxMonitor('fixture', 1, occlusion_exit_mode=True)
        monitor.baseline = np.full((480, 640), 6000, np.float32)
        monitor.roi = [200, 200, 240, 240]
        monitor.baseline_gap = 100
        class LocalOnly:
            def update(self, *args, **kwargs):
                return {'a_local_behind_surface_visible': True,
                        'b_visible_gap_reappeared': False, 'b_count': 0,
                        'restored_semantic_request_only': False}
        monitor.occlusion = LocalOnly()
        monitor.display.session = monitor.identity
        monitor.display.last_frame = 0
        monitor.display.last_observed_ns = 1
        with patch('classroom_runner.visible_pair',
                   return_value={'gap_px': 100, 'span_px': [293, 261, 426, 261]}):
            row = monitor.update(np.full((480, 640), 6000, np.uint16), .001,
                                 1, 100_000_000, now_ns=100_000_000)
        self.assertEqual(row['state'], 'unknown')
        self.assertIsNone(row['candidate'])
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(phrase)
            def cancel(self, reason, **kwargs): pass
        voice = VoiceSemantics(Sink(), 1)
        voice.observe(state=row['state'], text=row['text'], epoch=1, seq=1,
                      observed_ns=100_000_000, now_ns=100_000_000,
                      deadline_ns=600_000_000, occlusion_event=row['occlusion_exit'])
        self.assertNotIn('restored', calls)

    def test_fresh_b_event_requests_restored_without_second_two_second_gate(self):
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(phrase)
            def cancel(self, reason, **kwargs): pass
        voice = VoiceSemantics(Sink(), 2)
        for seq in (1, 2, 3):
            t = seq * 100_000_000
            voice.observe(state='unknown', text='待确认', epoch=2, seq=seq,
                          observed_ns=t, now_ns=t, deadline_ns=t + 500_000_000)
        t = 400_000_000
        voice.observe(state='candidate', text='候选', epoch=2, seq=4,
                      observed_ns=t, now_ns=t, deadline_ns=t + 500_000_000,
                      occlusion_event={'a_local_behind_surface_visible': True,
                                       'b_visible_gap_reappeared': True,
                                       'restored_semantic_request_only': True})
        self.assertEqual(calls.count('restored'), 1)
        with self.assertRaises(ValueError):
            BoxMonitor('fixture', 2, recovery_mode=True, occlusion_exit_mode=True)

    def test_cancelled_restore_retries_once_and_completed_ack_locks(self):
        calls = []
        class Sink:
            def request(self, phrase, epoch, seq, deadline):
                calls.append(('request', phrase, seq))
            def cancel(self, reason, **kwargs):
                calls.append(('cancel', reason))
            def rearm(self, phrase, epoch):
                calls.append(('rearm', phrase))
                return True
        voice = VoiceSemantics(Sink(), 1)
        event = {'b_visible_gap_reappeared': True,
                 'restored_semantic_request_only': True}
        voice.observe(state='blocked', text='新遮挡', epoch=1, seq=1,
                      observed_ns=100_000_000, now_ns=100_000_000,
                      deadline_ns=600_000_000)
        voice.observe(state='candidate', text='候选', epoch=1, seq=2,
                      observed_ns=200_000_000, now_ns=200_000_000,
                      deadline_ns=700_000_000, occlusion_event=event)
        voice.audio_event({'sourceEpoch': 1, 'phrase': 'restored',
                           'state': 'cancelled', 'sourceSeq': 2})
        voice.observe(state='unknown', text='待确认', epoch=1, seq=3,
                      observed_ns=300_000_000, now_ns=300_000_000,
                      deadline_ns=800_000_000)
        voice.observe(state='candidate', text='候选', epoch=1, seq=4,
                      observed_ns=400_000_000, now_ns=400_000_000,
                      deadline_ns=900_000_000, occlusion_event=event)
        voice.audio_event({'sourceEpoch': 1, 'phrase': 'restored',
                           'state': 'completed', 'sourceSeq': 2})
        self.assertFalse(voice.restored_completed)
        voice.audio_event({'sourceEpoch': 1, 'phrase': 'restored',
                           'state': 'completed', 'sourceSeq': 4})
        self.assertTrue(voice.restored_completed)
        voice.observe(state='candidate', text='候选', epoch=1, seq=5,
                      observed_ns=500_000_000, now_ns=500_000_000,
                      deadline_ns=1_000_000_000, occlusion_event=event)
        self.assertEqual([v for v in calls if v[:2] == ('request', 'restored')],
                         [('request', 'restored', 2), ('request', 'restored', 4)])

    def test_unknown_after_restore_reconfirms_and_survives_short_candidates(self):
        calls = []
        class Sink:
            def request(self, phrase, epoch, seq, deadline):
                calls.append((phrase, seq, deadline))
            def cancel(self, reason, **kwargs):
                pass
        voice = VoiceSemantics(Sink(), 2)
        for seq in (1, 2, 3):
            t = seq * 100_000_000
            voice.observe(state='unknown', text='待确认', epoch=2, seq=seq,
                          observed_ns=t, now_ns=t, deadline_ns=t + 500_000_000)
        event = {'b_visible_gap_reappeared': True,
                 'restored_semantic_request_only': True}
        voice.observe(state='candidate', text='候选', epoch=2, seq=4,
                      observed_ns=400_000_000, now_ns=400_000_000,
                      deadline_ns=900_000_000, occlusion_event=event)
        self.assertEqual(voice.unknown_count, 0)
        for seq in (5, 6, 7):
            t = seq * 100_000_000
            voice.observe(state='unknown', text='待确认', epoch=2, seq=seq,
                          observed_ns=t, now_ns=t, deadline_ns=t + 500_000_000)
        unknown_seqs = [seq for phrase, seq, _ in calls if phrase == 'unknown']
        self.assertEqual(unknown_seqs, [3, 7])
        event['restored_semantic_request_only'] = False
        voice.observe(state='candidate', text='短暂候选', epoch=2, seq=8,
                      observed_ns=800_000_000, now_ns=800_000_000,
                      deadline_ns=1_300_000_000, occlusion_event=event)
        self.assertEqual(calls[-1], ('unknown', 8, 1_300_000_000))
        self.assertEqual(sum(phrase == 'restored' for phrase, _, _ in calls), 1)

    def test_new_epoch_does_not_inherit_surface_or_voice_event(self):
        self.establish()
        self.assertIsNotNone(self.engine.surface_sources)
        next_monitor = BoxMonitor('fixture', 2, occlusion_exit_mode=True)
        self.assertIsNone(next_monitor.occlusion)
        calls = []
        class Sink:
            def request(self, phrase, *args): calls.append(phrase)
            def cancel(self, reason, **kwargs): pass
        voice = VoiceSemantics(Sink(), 2)
        voice.observe(state='candidate', text='旧epoch', epoch=1, seq=6,
                      observed_ns=600_000_000, now_ns=600_000_000,
                      deadline_ns=1_100_000_000,
                      occlusion_event={'b_visible_gap_reappeared': True,
                                       'restored_semantic_request_only': True})
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()

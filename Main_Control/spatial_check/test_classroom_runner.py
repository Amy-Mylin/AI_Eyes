"""只用已保存原彩深图核统一会话控制；不连接相机或声振。"""

import base64
import json
import io
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from classroom_runner import BoxMonitor, Session, visible_pair
from continuous_chairs import visible_pair as chair_visible_pair


SCRIPT = Path(__file__).with_name('classroom_runner.py')
SOURCE = Path(__file__).parent / 'results/continuous_box_20261111T135155Z_5521'
CHAIR_RECORD = Path(__file__).parent / 'results/continuous_chairs_20261111T121347Z_d126/result.json'
PAINTED_CAPTURE = Path(__file__).parent / 'results/depth_quality_20261113T040510256095Z'


class RunnerTests(unittest.TestCase):
    def test_ping_receipt_precedes_main_work_without_duplicate_reply(self):
        import classroom_runner as runner
        commands = queue.Queue()
        replies = []
        with patch.object(sys, 'stdin', io.StringIO('{"action":"ping","id":"clock"}\n')), \
                patch.object(runner, 'emit', side_effect=replies.append):
            runner.input_thread(commands, True)
        self.assertEqual(replies[0]['kind'], 'pong')
        command = commands.get()
        self.assertEqual(command['receivedNs'], replies[0]['boxNs'])
        session = object.__new__(Session)
        session.commands = queue.Queue()
        session.commands.put(command)
        session.record = lambda _: None
        with patch.object(runner, 'emit', side_effect=replies.append):
            session.handle_commands()
        self.assertEqual(len(replies), 1)

    def test_painted_wall_pair_observation_band_preserves_default(self):
        capture = json.loads((PAINTED_CAPTURE / 'result.json').read_text(encoding='utf-8'))
        gaps = []
        for frame in capture['phases'][0]['frames']:
            with self.subTest(frame=frame['sdkFrame']):
                with Image.open(PAINTED_CAPTURE / frame['file']) as image:
                    raw = np.asarray(image)
                depth_mm = raw.astype('float32') * (capture['scale_m'] * 1000)
                self.assertIsNone(chair_visible_pair(depth_mm))
                self.assertIsNone(chair_visible_pair(depth_mm, 1500, 3000))
                pair = chair_visible_pair(depth_mm, far_mm=2500)
                self.assertIsNotNone(pair)
                gaps.append(pair['gap_px'])
        self.assertEqual(len(gaps), 15)
        self.assertGreaterEqual(min(gaps), 153)
        self.assertLessEqual(max(gaps), 155)

    def test_pair_observation_band_rejects_invalid_ranges(self):
        depth_mm = np.full((480, 640), 2000, np.float32)
        for near, far in ((0, 2500), (-1, 2500), (2500, 2500),
                          (3000, 2500), (float('nan'), 2500),
                          (1500, float('inf')), (True, 2500), (1500, 2500 + 1j)):
            with self.subTest(near=near, far=far):
                with self.assertRaises(ValueError):
                    chair_visible_pair(depth_mm, near, far)

    def test_gap_reason_uses_current_confirmation_or_latched_state(self):
        monitor = BoxMonitor('synthetic-reasons', 1)
        monitor.baseline = np.full((480, 640), 2000, np.float32)
        monitor.baseline_gap = 100.0
        monitor.roi = [200, 250, 430, 465]
        wide = {'gap_px': 100.0, 'span_px': [250, 260, 351, 260]}
        narrow = {'gap_px': 60.0, 'span_px': [270, 260, 331, 260]}
        neutral = {'new_near_fraction': 0.0, 'current_valid_fraction': 1.0,
                   'reference_return_fraction': 1.0}
        near = {**neutral, 'new_near_fraction': .12}
        pairs = [wide, narrow, narrow, narrow, None, None, None, None]
        metrics = [neutral] * 5 + [near] * 3
        rows = []
        with patch('classroom_runner.visible_pair', side_effect=pairs), \
                patch('classroom_runner.change_metrics', side_effect=metrics):
            for seq in range(1, 9):
                observed = seq * 100_000_000
                rows.append(monitor.update(np.full((480, 640), 2000, np.uint16), .001,
                                           seq, observed, now_ns=observed))
        self.assertEqual([row['gap_evidence']['reason'] for row in rows],
                         ['observing', 'pending', 'pending', 'narrow',
                          'held', 'held', 'held', 'occlusion'])
        self.assertIsNone(rows[4]['gap_evidence']['currentPx'])
        self.assertIsNone(rows[4]['gap_evidence']['span'])
        self.assertEqual(rows[4]['text'], '先停一下，等待重新确认')
        self.assertEqual(rows[7]['gap_evidence']['newNearFraction'], .12)
        self.assertEqual(rows[7]['gap_evidence']['nearFrames'], 3)
        self.assertEqual(rows[7]['text'], '前方可见空隙出现新遮挡，先停一下')

    def test_recorded_depth_gap_evidence_and_frame_forwarding(self):
        """原Z16重算可见对；中性深度变化指标只隔离像素间隔判定。"""
        chair = json.loads(CHAIR_RECORD.read_text(encoding='utf-8'))
        self.assertEqual(chair['warning']['frame_index'], 752)
        self.assertEqual([chair['frames'][i]['pair']['gap_px'] for i in (750, 751, 752)],
                         [67.0, 67.0, 66.0])
        self.assertTrue(all('span_px' not in chair['frames'][i]['pair'] for i in (750, 751, 752)))
        report = json.loads((SOURCE / 'result.json').read_text(encoding='utf-8'))
        monitor = BoxMonitor('recorded-box-depth', 1)
        monitor.baseline = np.full((480, 640), 2000, np.float32)
        monitor.baseline_gap = report['baseline_gap_px']
        monitor.roi = report['roi_px']
        neutral_metrics = {'new_near_fraction': 0.0, 'current_valid_fraction': 1.0,
                           'reference_return_fraction': 1.0}
        rows = []
        with patch('classroom_runner.change_metrics', return_value=neutral_metrics):
            for index in (971, 972, 973):
                with Image.open(SOURCE / 'depth' / f'{index:04d}.png') as image:
                    raw = np.asarray(image)
                actual_pair = visible_pair(raw.astype('float32') * (report['depth_scale_m'] * 1000))
                self.assertEqual(actual_pair, report['frames'][index]['pair'])
                observed = report['frames'][index]['received_ns']
                rows.append(monitor.update(raw, report['depth_scale_m'],
                                           index, observed, now_ns=observed))
        self.assertEqual([row['gap_evidence']['reason'] for row in rows],
                         ['pending', 'pending', 'narrow'])
        self.assertEqual([row['gap_evidence']['narrowFrames'] for row in rows], [1, 2, 3])
        self.assertEqual([row['gap_evidence']['currentPx'] for row in rows], [68.0, 63.0, 56.5])
        self.assertEqual(rows[2]['gap_evidence']['sourceRef'], 'recorded-box-depth:epoch1:973')
        self.assertEqual(rows[2]['gap_evidence']['span'], report['frames'][973]['pair']['span_px'])
        self.assertEqual(rows[2]['text'], '前方可见空隙变窄，先停一下')
        self.assertEqual(rows[2]['gap_evidence']['thresholdRatio'], .65)
        self.assertEqual(rows[2]['gap_evidence']['requiredFrames'], 3)

        session = object.__new__(Session)
        session.session = 'recorded-box-depth'
        session.scale = .001
        session.seq = 973
        session.epoch = 1
        session.mode = 'replay'
        session.out = Path('record-derived-fixture')
        session.last_display_state = None
        session.last_preview = 0
        session.monitor = SimpleNamespace(display=SimpleNamespace(withdraw=lambda _: None))
        recorded = []
        emitted = []
        session.record = recorded.append
        session.audio_observation = lambda *_: None
        with patch('classroom_runner.time.monotonic_ns', side_effect=[1_100_000_000, 1_200_000_000]), \
                patch('classroom_runner.preview', return_value=('color-fixture', 'depth-fixture')), \
                patch('classroom_runner.emit', side_effect=emitted.append):
            session.frame(np.zeros((480, 640), np.uint16), np.zeros((480, 640, 3), np.uint8),
                          1_000_000_000, {'frameIndex': 973}, rows[2])
        self.assertEqual(recorded[0]['gapEvidence'], emitted[0]['gapEvidence'])
        self.assertEqual(emitted[0]['gapEvidence']['sourceRef'], 'recorded-box-depth:epoch1:973')

        # 旧挪椅记录没有原深度边界线，不能为历史行补造展示依据。
        recorded.clear()
        emitted.clear()
        session.seq = 752
        session.last_display_state = None
        old_row = {'state': 'unknown', 'text': '历史依据不足', 'candidate': None,
                   'pair': chair['frames'][752]['pair'], 'metrics': None}
        with patch('classroom_runner.time.monotonic_ns', side_effect=[1_100_000_000, 1_200_000_000]), \
                patch('classroom_runner.preview', return_value=('color-fixture', 'depth-fixture')), \
                patch('classroom_runner.emit', side_effect=emitted.append):
            session.frame(np.zeros((480, 640), np.uint16), np.zeros((480, 640, 3), np.uint8),
                          1_000_000_000, {'frameIndex': 752}, old_row)
        self.assertNotIn('gapEvidence', recorded[0])
        self.assertNotIn('gapEvidence', emitted[0])

        recorded.clear()
        emitted.clear()
        session.seq = 974
        with patch('classroom_runner.time.monotonic_ns', return_value=1_500_000_000), \
                patch('classroom_runner.emit', side_effect=emitted.append):
            session.frame(np.zeros((480, 640), np.uint16), np.zeros((480, 640, 3), np.uint8),
                          1_000_000_000, {'frameIndex': 974}, rows[2])
        self.assertNotIn('gapEvidence', recorded[0])
        self.assertFalse(emitted)

    def launch(self, ranges='936:944,2490:2495'):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        proc = subprocess.Popen([sys.executable, '-u', str(SCRIPT), '--mode', 'replay',
                                 '--start', '--out-root', temp.name,
                                 '--replay-source', str(SOURCE), '--replay-ranges', ranges],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1)
        messages = queue.Queue()
        threading.Thread(target=lambda: [messages.put(json.loads(line)) for line in proc.stdout],
                         daemon=True).start()
        def close():
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=4)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if not stream.closed:
                    stream.close()
        self.addCleanup(close)
        return proc, messages, Path(temp.name)

    def send(self, proc, action, ident):
        proc.stdin.write(json.dumps({'action': action, 'id': ident}) + '\n')
        proc.stdin.flush()

    def until(self, messages, predicate, seconds=5):
        limit = time.monotonic() + seconds
        while time.monotonic() < limit:
            try:
                value = messages.get(timeout=.2)
            except queue.Empty:
                continue
            if predicate(value):
                return value
        self.fail('未收到预期NDJSON消息')

    def test_pause_resume_fast_forward_and_original_identity(self):
        proc, messages, root = self.launch()
        self.send(proc, 'ping', 'p1')
        pong = self.until(messages, lambda v: v['kind'] == 'pong')
        self.assertEqual(pong['id'], 'p1')
        first = self.until(messages, lambda v: v['kind'] == 'frame')
        self.assertEqual(first['mode'], 'replay')
        self.assertEqual(first['original']['frameIndex'], 936)
        self.assertEqual(first['sourceEpoch'], 1)
        self.assertGreater(first['validUntilNs'], first['observedNs'])
        self.assertTrue(base64.b64decode(first['color']).startswith(b'\xff\xd8'))
        self.assertTrue(base64.b64decode(first['depth']).startswith(b'\xff\xd8'))
        self.send(proc, 'pause', 'pause1')
        paused = self.until(messages, lambda v: v['kind'] == 'status' and v['state'] == 'paused')
        self.assertEqual(paused['session'], first['session'])
        self.send(proc, 'ping', 'paused-ping')
        self.until(messages, lambda v: v['kind'] == 'pong' and v['id'] == 'paused-ping')
        time.sleep(.25)
        self.assertFalse(any(v.get('kind') == 'frame' for v in list(messages.queue)))
        self.send(proc, 'resume', 'resume1')
        resumed = self.until(messages, lambda v: v['kind'] == 'frame' and v['sourceEpoch'] == 2)
        self.assertIsNone(resumed['candidate'])
        self.send(proc, 'stop', 'stop1')
        self.until(messages, lambda v: v['kind'] == 'status' and v['state'] == 'ended')
        self.assertEqual(proc.wait(timeout=4), 0)
        log = next(root.iterdir()) / 'events.jsonl'
        rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
        self.assertTrue(any(v['kind'] == 'control' and v['action'] == 'pause' for v in rows))
        self.assertTrue(any(v['kind'] == 'control' and v['action'] == 'resume' for v in rows))
        self.assertTrue(any(v['kind'] == 'end' for v in rows))

    def test_eof_closes_session(self):
        proc, messages, root = self.launch('936:940')
        self.send(proc, 'ping', 'eof-ping')
        self.until(messages, lambda v: v['kind'] == 'pong' and v['id'] == 'eof-ping')
        proc.stdin.close()
        ended = self.until(messages, lambda v: v['kind'] == 'status' and v['state'] == 'ended')
        self.assertIn('连接断开', ended['message'])
        self.assertEqual(proc.wait(timeout=4), 0)

    def test_sparse_source_fast_forward(self):
        proc, messages, root = self.launch('936:937,2490:2492')
        self.send(proc, 'ping', 'gap-ping')
        self.until(messages, lambda v: v['kind'] == 'status' and v['state'] == 'ended')
        self.assertEqual(proc.wait(timeout=4), 0)
        rows = [json.loads(line) for line in (next(root.iterdir())/'events.jsonl').read_text(encoding='utf-8').splitlines()]
        jumps = [v for v in rows if v['kind'] == 'fast_forward']
        self.assertEqual(len(jumps), 1)
        self.assertEqual((jumps[0]['fromFrameIndex'], jumps[0]['toFrameIndex']), (937, 2490))
        obs = [v for v in rows if v['kind'] == 'observation']
        self.assertEqual([v['original']['frameIndex'] for v in obs], [936, 937, 2490, 2491, 2492])

    def test_late_processing_does_not_renew_same_segment(self):
        report = json.loads((SOURCE/'result.json').read_text(encoding='utf-8'))
        received = report['frames'][936]['received_ns']
        next_received = report['frames'][937]['received_ns']
        target = 1_000_000_000
        session = object.__new__(Session)
        session.replay_rows = [(937, report['frames'][937], SOURCE/'depth/0937.png', SOURCE/'rgb/0937.jpg')]
        session.replay_pos = 0
        session.replay_previous_original_ns = received
        session.replay_target_ns = target
        session.replay_pending = False
        session.replay_calibration = 10
        session.seq = 0
        session.epoch = 1
        session.session = 'late-fixture'
        session.original_session = report['session']
        session.state = 'running'
        session.record = lambda row: None
        seen = []
        session.frame = lambda raw, color, observed, original, row: seen.append(observed)
        with patch('classroom_runner.time.monotonic_ns', return_value=2_000_000_000):
            self.assertTrue(session.next_replay())
        self.assertEqual(seen, [target + next_received - received])
        self.assertLess(seen[0] + 500_000_000, 2_000_000_000)

    def test_start_reference_waits_for_stable_depth_window(self):
        monitor = BoxMonitor('synthetic-reference', 1)
        pair = {'gap_px': 100, 'span_px': [293, 261, 426, 261]}
        with patch('classroom_runner.visible_pair', return_value=pair):
            for n in range(1, 17):
                value = 2_000 if n % 2 else 2_600
                raw = np.full((480, 640), value, dtype=np.uint16)
                monitor.update(raw, .001, n, n * 100_000_000)
            self.assertIsNone(monitor.baseline)
            for n in range(17, 21):
                raw = np.full((480, 640), 2_000, dtype=np.uint16)
                monitor.update(raw, .001, n, n * 100_000_000)
            self.assertIsNone(monitor.baseline)
            for n in range(21, 32):
                raw = np.full((480, 640), 2_000, dtype=np.uint16)
                monitor.update(raw, .001, n, n * 100_000_000)
            self.assertIsNotNone(monitor.baseline)

    def test_occlusion_initial_model_records_scene_without_background_return(self):
        base = np.full((480, 640), 2000, np.float32)
        sample = base.copy()
        sample[200:240, 200:216] = 2220  # 40%不在原180mm内，但不是新增近物。
        pair = {'gap_px': 100}
        ok, reason = BoxMonitor._occlusion_reference_frame(
            sample, base, [200, 200, 240, 240], pair, 100)
        self.assertTrue(ok, reason)

    def test_occlusion_initialization_rejects_duplicate_and_fails_at_15s(self):
        raw = np.full((480, 640), 2000, np.uint16)
        monitor = BoxMonitor('fixture', 1, occlusion_exit_mode=True)
        monitor.set_source_start(0, 'live_pipe_start')
        with patch('classroom_runner.visible_pair', return_value=None):
            monitor.update(raw, .001, 1, 100_000_000, now_ns=100_000_000)
            with self.assertRaisesRegex(ValueError, '同帧重读'):
                monitor.update(raw, .001, 1, 100_000_000, now_ns=100_000_000)
            with self.assertRaisesRegex(TimeoutError, '15秒未建立初始对照'):
                monitor.update(raw, .001, 2, 15_000_000_000, now_ns=15_000_000_000)


if __name__ == '__main__':
    unittest.main()

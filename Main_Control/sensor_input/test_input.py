import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import cv2

from input import DoorDepthReplay, FrameGate, RecordedReplay, RecordWriter, ReplayClock, SceneCaptureReplay, SharedInput, evaluate_packet, make_packet
from calibrate import solve


class InputTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((2, 3, 3), np.uint8)
        self.depth = np.ones((2, 3), np.uint16) * 1000
        intr = {'size_hw': [2, 3], 'fx': 2.0, 'fy': 2.0, 'cx': 1.0, 'cy': 1.0,
                'coeffs': [0]*5}
        self.cal = {'batch_id': 's1', 'source_run_id': 'r', 'version': 'v1', 'depth_scale_m': .001,
                    'intrinsics': {'rgb': intr, 'depth': intr},
                    'cross_pixel': {'status': 'unverified'}}

    def packet(self, n, ts, gate, sid='s1', clocks=('system', 'system'), received=1_000_000_000,
               rgb_frame=None, depth_frame=None):
        return make_packet(run_id='r', session_id=sid, sequence=n,
                           rgb_bgr=self.rgb, depth_z16=self.depth,
                           timestamps={'rgb_ms': ts, 'depth_ms': ts + 10,
                                       'rgb_clock': clocks[0], 'depth_clock': clocks[1]},
                           calibration={**self.cal, 'batch_id': sid},
                           source={'kind': 'test', 'rgb_time_origin': 'same-device',
                                                         'depth_time_origin': 'same-device',
                                                         'rgb_frame': rgb_frame, 'depth_frame': depth_frame},
                           received_monotonic_ns=received, gate=gate)

    def test_failure_then_new_frame_recovers_without_renewal(self):
        gate = FrameGate()
        a = self.packet(0, 100, gate)
        duplicate = self.packet(0, 100, gate)
        gap = self.packet(1, 2500, gate)
        recovered = self.packet(2, 2530, gate)
        wrong_domain = self.packet(3, 2560, gate, clocks=('system', 'hardware'))
        new_session = self.packet(0, 10, gate, sid='s2')
        self.assertTrue(a.spatial_ready())
        self.assertFalse(duplicate.spatial_ready())
        self.assertFalse(gap.spatial_ready())
        self.assertTrue(recovered.spatial_ready())
        self.assertFalse(wrong_domain.spatial_ready())
        self.assertTrue(new_session.spatial_ready())
        self.assertFalse(a.spatial_ready(cross_pixel=True))
        self.assertIsNone(a.depth_to_rgb_pixel(1, 1))

    def test_shared_record_eof(self):
        pkt = self.packet(0, 100, FrameGate())
        seen = [[], []]
        bus = SharedInput(iter([pkt]))
        statuses = []
        bus.subscribe_status(statuses.append)
        for sink in seen:
            bus.subscribe(sink.append)
        self.assertEqual(bus.run()['state'], 'eof')
        self.assertEqual(statuses, [{'state': 'eof', 'last_frame_reused': False}])
        self.assertIsNot(seen[0][0], seen[1][0])
        self.assertIsNot(seen[0][0].meta, seen[1][0].meta)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
            writer = RecordWriter(Path(root) / 'record')
            writer.write(pkt)
            writer.close()
            loaded = list(RecordedReplay(Path(root) / 'record'))
            self.assertEqual(loaded[0].meta['timestamps'], pkt.meta['timestamps'])
            self.assertEqual(loaded[0].meta['source']['kind'], 'recorded_replay')
            self.assertFalse(loaded[0].meta['validity']['live_actionable'])
            np.testing.assert_array_equal(loaded[0].depth_z16, pkt.depth_z16)
            writer2 = RecordWriter(Path(root) / 'sessions')
            writer2.write(pkt)
            writer2.write(self.packet(0, 10, FrameGate(), sid='s2'))
            writer2.close()
            self.assertEqual(len(list(RecordedReplay(Path(root) / 'sessions'))), 2)
            frame_file = Path(root) / 'record' / 'frames.ndjson'
            line = frame_file.read_text(encoding='utf8')
            with frame_file.open('a', encoding='utf8') as stream:
                stream.write(line)
            self.assertFalse(list(RecordedReplay(Path(root) / 'record'))[1].meta['validity']['temporal'])
            (Path(root) / 'record' / '000000.depth.png').write_bytes(b'bad')
            with self.assertRaises(IOError):
                list(RecordedReplay(Path(root) / 'record'))
            (Path(root) / 'sessions' / '000001.depth.png').unlink()
            with self.assertRaises(IOError):
                list(RecordedReplay(Path(root) / 'sessions'))

    def test_replay_clock_pause_duplicate_seek_and_decode_speed(self):
        source = [self.packet(i, 100 + 534*i, FrameGate(), received=None) for i in range(2)]
        outputs = []
        for delay in (0, .02):
            clock = ReplayClock()
            a = clock.observe(source[0])
            if delay:
                import time
                time.sleep(delay)
            b = clock.observe(source[1])
            outputs.append((clock.now_ms, clock.fresh(a, 300), clock.fresh(b, 300)))
            clock.advance(301)
            self.assertFalse(clock.fresh(b, 300))
            self.assertFalse(clock.fresh(clock.observe(source[1]), 300))
            clock.seek(100)
            self.assertFalse(clock.fresh(b, 300))
        self.assertEqual(outputs[0], outputs[1])
        external = [0.0]
        clock = ReplayClock(lambda: external[0])
        clock.observe(source[0])
        external[0] = 1600.0
        late = clock.observe(source[1])
        self.assertEqual(late.meta['replay_clock']['observed_ms'], 534.0)
        self.assertEqual(late.meta['replay_clock']['decode_lag_ms'], 1066.0)
        self.assertFalse(clock.fresh(late, 300))
        with self.assertRaises(ValueError):
            clock.observe(self.packet(0, 10, FrameGate(), sid='s2'))
        clock.seek(20)
        self.assertFalse(clock.fresh(late, 300))
        self.assertTrue(clock.fresh(clock.observe(self.packet(0, 10, FrameGate(), sid='s2')), 300))

    def test_real_scene_capture(self):
        folder = Path(__file__).resolve().parents[2] / 'Scene_Capture' / 'captures' / '20261109_165408'
        if not folder.exists():
            self.skipTest('真实批次不在本机')
        first = next(iter(SceneCaptureReplay(folder)))
        self.assertTrue(first.spatial_ready())
        self.assertEqual(first.depth_z16.shape, (480, 640))
        self.assertIsNone(first.depth_to_rgb_pixel(320, 240))
        self.assertEqual(first.meta['imu_status'], 'missing')
        self.assertIsNone(first.meta['received_monotonic_ns'])
        self.assertFalse(first.meta['validity']['live_actionable'])
        original = json.loads((folder / 'capture.json').read_text(encoding='utf8'))
        self.assertEqual(first.meta['calibration']['depth_to_color_device_report'], original['depth_to_color'])
        self.assertEqual(first.meta['calibration']['depth_to_color_rotation_layout'], 'realsense_column_major')
        self.assertEqual(first.meta['source']['depth_frame'], original['samples'][0]['depth_frame'])
        self.assertEqual(first.meta['source']['rgb_frame'], original['samples'][0]['rgb_frame'])
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
            bad = Path(root) / 'matches.json'
            bad.write_text(json.dumps({'batch_id': first.meta['calibration']['batch_id'],
                                       'matches': []}), encoding='utf8')
            with self.assertRaises(ValueError):
                solve(str(folder), str(bad))

    def test_synthetic_calibration_solver_only(self):
        # 人工合成的同坐标点只验证求解器，不是任何真实设备外参证据。
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
            folder = Path(root)
            (folder / 'rgb').mkdir()
            (folder / 'depth').mkdir()
            k = {'width': 640, 'height': 480, 'fx': 400.0, 'fy': 400.0,
                 'ppx': 320.0, 'ppy': 240.0, 'model': 'distortion.none', 'coeffs': [0]*5}
            samples, matches = [], []
            points = [(u, v) for u in (100, 200, 300, 400, 500) for v in (100, 380)]
            for i in range(5):
                key = f'f{i:05d}'
                depth = np.full((480, 640), 1000 + 200*i, np.uint16)
                cv2.imwrite(str(folder / 'depth' / f'{key}.png'), depth)
                cv2.imwrite(str(folder / 'rgb' / f'{key}.png'), np.zeros((480, 640, 3), np.uint8))
                samples.append({'id': key, 'rgb_timestamp_ms': 1000 + i*500,
                                'depth_timestamp_ms': 1010 + i*500,
                                'rgb_clock': 'timestamp_domain.system_time',
                                'depth_clock': 'timestamp_domain.system_time'})
                matches.extend({'sample_id': key, 'depth_uv': [u, v], 'rgb_uv': [u, v]}
                               for u, v in points)
            (folder / 'capture.json').write_text(json.dumps({'devices': [{'camera_info.serial_number': 'synthetic'}],
                'depth': k, 'color': k, 'depth_scale_m': .001, 'samples': samples}), encoding='utf8')
            source = SceneCaptureReplay(folder)
            batch = next(iter(source)).meta['calibration']['batch_id']
            obs = folder / 'synthetic_matches.json'
            obs.write_text(json.dumps({'batch_id': batch, 'matches': matches}), encoding='utf8')
            result = solve(str(folder), str(obs))
            self.assertEqual(result['status'], 'verified')
            self.assertLess(result['reprojection_p95_px'], 3)

    def test_real_door_depth_is_not_rgb_pair(self):
        folder = Path(__file__).resolve().parent / 'evidence' / 'door-source' / '20261109-122952'
        if not folder.exists():
            self.skipTest('盒端只读样本不在本机')
        first = next(iter(DoorDepthReplay(folder)))
        self.assertIsNone(first.rgb_bgr)
        self.assertTrue(first.meta['validity']['depth'])
        self.assertFalse(first.spatial_ready())
        self.assertEqual(first.meta['source']['rgb_raw_available'], False)
        self.assertEqual(first.meta['calibration']['scale_provenance'], 'earlier_d435i_scale_json')

    def test_late_and_clock_change(self):
        gate = FrameGate()
        self.assertTrue(self.packet(0, 100, gate, received=1_000_000_000).spatial_ready())
        self.assertFalse(self.packet(1, 130, gate, received=1_500_000_000).spatial_ready())
        self.assertTrue(self.packet(2, 160, gate, received=1_530_000_000).spatial_ready())
        self.assertFalse(self.packet(3, 190, gate, clocks=('other', 'other'),
                                     received=1_560_000_000).spatial_ready())
        self.assertFalse(self.packet(4, 220, gate, clocks=('other', 'other'),
                                     received=1_590_000_000).spatial_ready())

    def test_underlying_frame_ids_must_increase(self):
        gate = FrameGate()
        self.assertTrue(self.packet(0, 100, gate, rgb_frame=8, depth_frame=9).spatial_ready())
        self.assertFalse(self.packet(1, 130, gate, rgb_frame=8, depth_frame=10).spatial_ready())
        self.assertFalse(self.packet(2, 160, gate, rgb_frame=9, depth_frame=9).spatial_ready())
        self.assertTrue(self.packet(3, 190, gate, rgb_frame=10, depth_frame=11).spatial_ready())

    def test_bad_numeric_and_missing_identity_do_not_advance_baseline(self):
        gate = FrameGate()
        self.assertTrue(self.packet(0, 100, gate, rgb_frame=1, depth_frame=1).spatial_ready())
        for bad in (float('nan'), float('inf')):
            packet = self.packet(1, bad, gate, rgb_frame=2, depth_frame=2)
            self.assertFalse(packet.spatial_ready())
            json.dumps(packet.meta, allow_nan=False)
        self.assertFalse(self.packet(1, 130, gate, received=-1, rgb_frame=2, depth_frame=2).spatial_ready())
        missing = self.packet(1, 130, gate)
        self.assertFalse(missing.spatial_ready())
        self.assertEqual(missing.meta['validity']['frame_identity'], 'missing_after_known')
        self.assertTrue(self.packet(1, 130, gate, rgb_frame=2, depth_frame=2).spatial_ready())
        self.assertFalse(ReplayClock().fresh(self.packet(2, 160, FrameGate()), float('nan')))
        clock = ReplayClock()
        for bad in (float('nan'), float('inf'), -1):
            with self.assertRaises(ValueError):
                clock.advance(bad)
            with self.assertRaises(ValueError):
                clock.seek(bad)
        with self.assertRaises(ValueError):
            clock.observe(self.packet(2, float('nan'), FrameGate()))

    def test_foreign_batch_blocks_depth_geometry(self):
        cal = {**self.cal, 'batch_id': 'another'}
        packet = make_packet(run_id='r', session_id='s1', sequence=0,
            rgb_bgr=self.rgb, depth_z16=self.depth,
            timestamps={'rgb_ms': 100, 'depth_ms': 110, 'rgb_clock': 'system', 'depth_clock': 'system'},
            calibration=cal, source={'kind': 'test', 'rgb_time_origin': 'dev',
                'depth_time_origin': 'dev'}, gate=FrameGate())
        self.assertTrue(packet.meta['validity']['depth'])
        self.assertFalse(packet.meta['validity']['depth_geometry'])
        self.assertIsNone(packet.depth_pixel_to_optical_m(1, 1))

    def test_live_freshness_requires_evaluation(self):
        packet = make_packet(run_id='r', session_id='s1', sequence=0,
            rgb_bgr=self.rgb, depth_z16=self.depth,
            timestamps={'rgb_ms': 100, 'depth_ms': 110, 'rgb_clock': 'system', 'depth_clock': 'system'},
            calibration=self.cal, source={'kind': 'realsense_live', 'rgb_time_origin': 'dev',
                'depth_time_origin': 'dev', 'receive_timebase_id': 'boot-a'},
            received_monotonic_ns=1_000_000_000, gate=FrameGate())
        self.assertFalse(packet.meta['validity']['live_actionable'])
        self.assertTrue(evaluate_packet(packet, now_monotonic_ns=1_100_000_000,
                                        timebase_id='boot-a', max_age_ms=300)['current'])
        self.assertFalse(evaluate_packet(packet, now_monotonic_ns=1_100_000_000,
                                         timebase_id='boot-b', max_age_ms=300)['current'])
        self.assertFalse(evaluate_packet(packet, now_monotonic_ns=1_400_000_000,
                                         timebase_id='boot-a', max_age_ms=300)['current'])
        bad_imu = make_packet(run_id='r', session_id='s1', sequence=1,
            rgb_bgr=self.rgb, depth_z16=self.depth,
            timestamps={'rgb_ms': 130, 'depth_ms': 140, 'rgb_clock': 'system', 'depth_clock': 'system'},
            calibration=self.cal, source={'kind': 'realsense_live', 'rgb_time_origin': 'dev',
                'depth_time_origin': 'dev'}, received_monotonic_ns=1_030_000_000, gate=FrameGate(),
            imu=[{'xyz': [0, float('nan'), 0], 'timestamp_ms': 140, 'clock': 'system',
                  'device_serial': 'dev', 'unit': 'rad/s'}])
        self.assertEqual(bad_imu.meta['imu_status'], 'invalid')
        self.assertEqual(bad_imu.meta['imu'], [])

    def test_foreign_calibration_run_rejected(self):
        cal = dict(self.cal)
        cal['source_run_id'] = 'other-run'
        cal['cross_pixel'] = {'status': 'verified', 'batch_id': 's1', 'intrinsics_version': 'v1',
            'rotation_row_major': np.eye(3).reshape(-1).tolist(), 'translation_m': [0, 0, 0],
            'valid_depth_m': [.2, 2], 'valid_depth_roi_xyxy': [0, 0, 2, 1],
            'reprojection_p95_px': 1}
        packet = make_packet(run_id='r', session_id='s1', sequence=0,
            rgb_bgr=self.rgb, depth_z16=self.depth,
            timestamps={'rgb_ms': 100, 'depth_ms': 110, 'rgb_clock': 'system', 'depth_clock': 'system'},
            calibration=cal, source={'kind': 'test', 'rgb_time_origin': 'dev',
                'depth_time_origin': 'dev'}, gate=FrameGate())
        self.assertFalse(packet.spatial_ready(cross_pixel=True))

    def test_two_devices_need_explicit_host_pair_basis(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
            folder = Path(root)
            (folder / 'rgb').mkdir(); (folder / 'depth').mkdir()
            k = {'width': 3, 'height': 2, 'fx': 2, 'fy': 2, 'ppx': 1, 'ppy': 1, 'coeffs': [0]*5}
            cv2.imwrite(str(folder / 'rgb' / 'f00000.png'), self.rgb)
            cv2.imwrite(str(folder / 'depth' / 'f00000.png'), self.depth)
            m = {'devices': [{'camera_info.serial_number': 'rgb-dev'}, {'camera_info.serial_number': 'depth-dev'}],
                 'color': k, 'depth': k, 'depth_scale_m': .001,
                 'samples': [{'id': 'f00000', 'rgb_timestamp_ms': 100, 'depth_timestamp_ms': 110,
                              'rgb_clock': 'hardware_clock', 'depth_clock': 'hardware_clock'}]}
            path = folder / 'capture.json'
            path.write_text(json.dumps(m), encoding='utf8')
            self.assertFalse(next(iter(SceneCaptureReplay(folder))).meta['validity']['temporal'])
            m['streams'] = {'rgb': {'device_serial': 'rgb-dev', 'host_timebase_id': 'same-host-run'},
                            'depth': {'device_serial': 'depth-dev', 'host_timebase_id': 'same-host-run'}}
            m['samples'][0].update(rgb_host_arrival_ms=1000, depth_host_arrival_ms=1010)
            path.write_text(json.dumps(m), encoding='utf8')
            good = next(iter(SceneCaptureReplay(folder)))
            self.assertTrue(good.meta['validity']['temporal'])
            self.assertEqual(ReplayClock().observe(good).meta['replay_clock']['source_basis'], 'host_arrival')


if __name__ == '__main__':
    unittest.main()

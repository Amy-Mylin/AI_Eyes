import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from input import RECEIVE_TIMEBASE_ID, RecordWriter, RecordedReplay, SharedInput, evaluate_packet
from owner_hook import DualOwnerHook
from producer import ProducerAdapter, from_scene_capture, nearest_host_pairs


class ProducerTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((2, 3, 3), np.uint8)
        self.depth = np.full((2, 3), 1000, np.uint16)
        self.k = {'size_hw': [2, 3], 'fx': 2., 'fy': 2., 'cx': 1., 'cy': 1., 'coeffs': [0]*5}

    def profiles(self, *, host=RECEIVE_TIMEBASE_ID, scale=.001, scale_source='synthetic',
                 rgb_k=None):
        return {'run_id': 'run', 'session_id': 'session',
            'rgb': {'device_id': 'csi0-imx708', 'identity_kind': 'sensor_port',
                    'size_hw': [2, 3], 'intrinsics': rgb_k, 'host_timebase_id': host,
                    'fps': 20, 'format': 'BGR8',
                    'processing_chain': 'synthetic_2304x1296_to_3x2',
                    'profile_provenance': 'synthetic'},
            'depth': {'device_id': 'd435i-serial', 'identity_kind': 'serial',
                      'size_hw': [2, 3], 'intrinsics': self.k,
                      'host_timebase_id': host, 'depth_scale_m': scale,
                      'scale_provenance': scale_source, 'fps': 15, 'format': 'Z16',
                      'processing_chain': 'synthetic_z16', 'profile_provenance': 'synthetic'}}

    def pair(self, profiles, rgb_ns, depth_ns, *, rgb_id=None, depth_id=None):
        def sample(stream, pixels, host_ns, frame_id):
            p = profiles[stream]
            return {'pixels': pixels, 'host_arrival_ns': host_ns, 'frame_id': frame_id,
                'timestamp_ms': None, 'clock': None, 'run_id': 'run',
                'session_id': 'session', 'device_id': p['device_id'],
                'identity_kind': p['identity_kind'],
                'host_timebase_id': p['host_timebase_id']}
        return {'rgb': sample('rgb', self.rgb, rgb_ns, rgb_id),
                'depth': sample('depth', self.depth, depth_ns, depth_id)}

    def test_file_real_rgbd_no_hardware_side_effects(self):
        folder = Path(__file__).resolve().parents[2] / 'Scene_Capture' / 'captures' / '20261109_165408'
        if not folder.exists():
            self.skipTest('真实 Scene Capture 批次不在本机')
        focus_before = 'imx708_focus' in sys.modules
        with patch('cv2.VideoCapture', side_effect=AssertionError('不能开相机')) as video, \
             patch.object(subprocess, 'Popen', side_effect=AssertionError('不能起子进程')) as process:
            adapter = from_scene_capture(folder)
            calls, seen = [], []
            bus = SharedInput(adapter)
            bus.subscribe(lambda packet: calls.append(packet.meta['sequence']))
            bus.subscribe(lambda packet: seen.append(packet))
            self.assertEqual(bus.run()['state'], 'eof')
            video.assert_not_called()
            process.assert_not_called()
        self.assertEqual('imx708_focus' in sys.modules, focus_before)
        self.assertEqual(len(calls), 112)
        self.assertEqual(calls, list(range(112)))
        source = json.loads((folder / 'capture.json').read_text(encoding='utf8'))
        self.assertEqual(seen[0].meta['source']['rgb_frame'], source['samples'][0]['rgb_frame'])
        self.assertEqual(seen[0].meta['source']['sample_id'], source['samples'][0]['id'])
        self.assertTrue(Path(seen[0].meta['source']['rgb_path']).is_file())
        self.assertEqual(seen[0].meta['timestamps']['depth_ms'], source['samples'][0]['depth_timestamp_ms'])
        self.assertEqual(seen[0].meta['source']['rgb_host_arrival_ns'], None)
        self.assertEqual(seen[0].meta['source']['stream_profiles']['rgb']['size_hw'], [480, 640])
        self.assertEqual(seen[0].meta['source']['stream_profiles']['rgb']['format'], 'BGR8')
        self.assertTrue(all(packet.spatial_ready() for packet in seen))
        self.assertFalse(any(packet.spatial_ready(cross_pixel=True) for packet in seen))

    def test_two_device_missing_sc_intrinsics_record_roundtrip_and_isolation(self):
        profiles = self.profiles()
        pair = self.pair(profiles, 1_000_000_000, 1_010_000_000)
        count = []
        def provider():
            count.append(1)
            return iter([pair])
        bus = SharedInput(ProducerAdapter(run_id='run', session_id='session', mode='synthetic',
                                          profiles=profiles, pairs_provider=provider))
        first, second = [], []
        def mutate(packet):
            packet.meta['source']['rgb_device_id'] = 'changed-by-consumer'
            first.append(packet)
        bus.subscribe(mutate)
        bus.subscribe(second.append)
        bus.run()
        self.assertEqual(count, [1])
        self.assertEqual(second[0].meta['source']['rgb_device_id'], 'csi0-imx708')
        self.assertIsNot(first[0].rgb_bgr, second[0].rgb_bgr)
        self.assertTrue(second[0].spatial_ready())
        self.assertFalse(second[0].spatial_ready(cross_pixel=True))
        self.assertIsNotNone(second[0].rgb_bgr)
        self.assertIsNone(second[0].meta['calibration']['intrinsics']['rgb'])
        self.assertEqual(second[0].meta['source']['stream_profiles']['rgb']['processing_chain'],
                         'synthetic_2304x1296_to_3x2')
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
            writer = RecordWriter(Path(root) / 'record')
            writer.write(second[0]); writer.close()
            restored = next(iter(RecordedReplay(Path(root) / 'record')))
            np.testing.assert_array_equal(restored.rgb_bgr, self.rgb)
            self.assertIsNone(restored.meta['calibration']['intrinsics']['rgb'])

    def test_host_pair_identity_scale_and_recovery(self):
        profiles = self.profiles()
        pairs = [self.pair(profiles, 1_000_000_000 + i*30_000_000,
                           1_010_000_000 + i*30_000_000, rgb_id=i, depth_id=i)
                 for i in (0, 1, 60, 61)]
        packets = list(ProducerAdapter(run_id='run', session_id='session', mode='synthetic',
                        profiles=profiles, pairs_provider=lambda: iter(pairs)))
        self.assertEqual([p.meta['validity']['temporal'] for p in packets], [True, True, False, True])
        self.assertEqual(packets[0].meta['timestamps']['rgb_ms'], None)
        self.assertEqual(packets[0].meta['timestamps']['pair_basis'], 'host_arrival')
        self.assertEqual(packets[0].meta['source']['rgb_identity_kind'], 'sensor_port')
        mismatch = self.profiles(host='host-a')
        mismatch['depth']['host_timebase_id'] = 'host-b'
        wrong = self.pair(mismatch, 1_000_000_000, 1_010_000_000)
        self.assertFalse(next(iter(ProducerAdapter(run_id='run', session_id='session', mode='synthetic',
            profiles=mismatch, pairs_provider=lambda: iter([wrong])))).meta['validity']['temporal'])
        foreign = self.pair(profiles, 1_000_000_000, 1_010_000_000)
        foreign['rgb']['device_id'] = 'other-sc'
        foreign_pkt = next(iter(ProducerAdapter(run_id='run', session_id='session', mode='synthetic',
            profiles=profiles, pairs_provider=lambda: iter([foreign]))))
        self.assertFalse(foreign_pkt.meta['validity']['temporal'])
        self.assertEqual(foreign_pkt.meta['source']['observed_sample_context']['rgb']['device_id'], 'other-sc')
        self.assertEqual(foreign_pkt.meta['source']['stream_profiles']['rgb']['device_id'], 'csi0-imx708')
        old_scale = self.profiles(scale_source='earlier_d435i_scale_json')
        pkt = next(iter(ProducerAdapter(run_id='run', session_id='session', mode='synthetic',
            profiles=old_scale, pairs_provider=lambda: iter([self.pair(old_scale, 1_000_000_000, 1_010_000_000)]))))
        self.assertIsNone(pkt.meta['calibration']['depth_scale_m'])
        self.assertFalse(pkt.meta['validity']['depth_geometry'])

    def test_streaming_hook_immediate_and_age(self):
        profiles = self.profiles(scale_source='current_profile')
        hook = DualOwnerHook(run_id='run', session_id='session', profiles=profiles, allow_device=True)
        event = threading.Event()
        seen = []
        def consume(packet):
            seen.append(packet)
            event.set()
        hook.start([consume])
        base = time.monotonic_ns() - 10_000_000
        hook.on_color_read(True, self.rgb, host_arrival_ns=base)
        hook.on_depth_bytes(self.depth.tobytes(), width=3, height=2,
                            host_arrival_ns=base + 5_000_000)
        self.assertTrue(event.wait(1), '第一对帧应在 stop 前分发')
        self.assertEqual(hook.stop()['state'], 'eof')
        pkt = seen[0]
        self.assertEqual(pkt.meta['received_monotonic_ns'], base)
        self.assertEqual(pkt.meta['source']['rgb_host_arrival_ns'], base)
        self.assertEqual(pkt.meta['source']['depth_host_arrival_ns'], base + 5_000_000)
        self.assertTrue(evaluate_packet(pkt, now_monotonic_ns=time.monotonic_ns(),
            timebase_id=RECEIVE_TIMEBASE_ID, max_age_ms=300)['current'])
        with self.assertRaises(ValueError):
            DualOwnerHook(run_id='run', session_id='session', profiles=profiles)
        stale = self.pair(profiles, 1_000_000_000, 1_010_000_000)
        late = next(iter(ProducerAdapter(run_id='run', session_id='session', mode='device',
            profiles=profiles, pairs_provider=lambda: iter([stale]), allow_device=True)))
        self.assertIn('delivery_after_max_lag', late.meta['validity']['reasons'])
        self.assertFalse(late.spatial_ready())

    def test_one_to_one_pairing_and_format(self):
        profiles = self.profiles()
        one = self.pair(profiles, 1_000_000_000, 1_010_000_000)
        second_depth = dict(one['depth'], host_arrival_ns=1_030_000_000)
        paired = list(nearest_host_pairs([one['rgb']], [one['depth'], second_depth]))
        self.assertEqual(sum(p['rgb'] is not None for p in paired), 1)
        bad = self.pair(profiles, 1_000_000_000, 1_010_000_000)
        bad['rgb']['pixels'] = np.zeros((2, 3, 3), np.float32)
        with self.assertRaises(ValueError):
            list(ProducerAdapter(run_id='run', session_id='session', mode='synthetic',
                profiles=profiles, pairs_provider=lambda: iter([bad])))

    def test_hook_failure_timeout_and_new_session(self):
        profiles = self.profiles(scale_source='current_profile')
        statuses = []
        error_seen = threading.Event()
        def status(row):
            statuses.append(row)
            error_seen.set()
        hook = DualOwnerHook(run_id='run', session_id='session', profiles=profiles,
                             allow_device=True, stream_timeout_s=.2)
        hook.start([], status_consumers=[status])
        with self.assertRaises(ValueError):
            hook.on_color_read(False, self.rgb, host_arrival_ns=time.monotonic_ns())
        self.assertTrue(error_seen.wait(1))
        self.assertEqual(statuses[0]['state'], 'error')
        with self.assertRaises(ValueError):
            hook.stop()

        timeout_status = []
        timeout_event = threading.Event()
        silent = DualOwnerHook(run_id='run', session_id='session', profiles=profiles,
                               allow_device=True, stream_timeout_s=.05)
        silent.start([], status_consumers=[lambda row: (timeout_status.append(row), timeout_event.set())])
        self.assertTrue(timeout_event.wait(1))
        self.assertEqual(timeout_status[0]['reason'], 'TimeoutError')
        with self.assertRaises(TimeoutError):
            silent.stop()

        recovered_profiles = self.profiles(scale_source='current_profile')
        recovered_profiles['run_id'] = 'run2'
        recovered_profiles['session_id'] = 'session2'
        fresh = DualOwnerHook(run_id='run2', session_id='session2',
                              profiles=recovered_profiles, allow_device=True)
        got, ready = [], threading.Event()
        fresh.start([lambda packet: (got.append(packet), ready.set())])
        now = time.monotonic_ns() - 10_000_000
        fresh.on_color_read(True, self.rgb, host_arrival_ns=now)
        fresh.on_depth_bytes(self.depth.tobytes(), width=3, height=2,
                             host_arrival_ns=now + 5_000_000)
        self.assertTrue(ready.wait(1))
        self.assertTrue(got[0].meta['validity']['temporal'])
        self.assertEqual(got[0].meta['session_id'], 'session2')
        self.assertEqual(fresh.stop()['state'], 'eof')


if __name__ == '__main__':
    unittest.main()

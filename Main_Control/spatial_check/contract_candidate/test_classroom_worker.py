"""模拟SDK组验证采集线程与单一快位姿/慢规划串行worker分离。"""

import asyncio
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classroom_guidance_runtime import ClassroomGuidanceRuntime
from producer import ObstacleContractPlayer


class SdkFrame:
    def __init__(self, number, timestamp):
        self.number, self.timestamp = number, timestamp

    def get_frame_number(self):
        return self.number

    def get_timestamp(self):
        return self.timestamp

    def get_frame_timestamp_domain(self):
        return 'timestamp_domain.global_time'


class Group:
    def __init__(self, number, timestamp):
        self.depth = SdkFrame(number, timestamp)
        self.color = SdkFrame(number, timestamp)

    def get_depth_frame(self):
        return self.depth

    def get_color_frame(self):
        return self.color


class ClassroomWorkerTest(unittest.TestCase):
    def test_completed_short_stop_releases_playback_right_but_keeps_same_surface_memory(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                class Capture:
                    session = 'walk'
                    epoch = 1
                    scale = .001
                    capture_boot_id = 'boot'
                    guidance_config_path = None
                    out = Path(temporary)
                source = ObstacleContractPlayer(session='walk', producer_id='main',
                    clock_id='clock', evidence_mode='live', clock=time.monotonic_ns)
                runtime = ClassroomGuidanceRuntime(Capture(), source,
                    config={'obstacle_detection': {'min_blocked_cells': 3,
                        'stable_overlap_iou': .25}}, loop=asyncio.get_running_loop())
                source.epoch = 1
                source._risk_id = 'risk-a'
                source.active_key = ('front_surface', 1, 4,
                    time.monotonic_ns() + 500_000_000, 1)
                source.active_text = '停下。'
                self.assertTrue(runtime.mark_completed('risk-a', 1, 4))
                self.assertEqual(source.completed_independent['front_surface'], 'risk-a')
                self.assertIsNone(source.active_key)
                self.assertEqual(source.withdrawals[-1]['risk_id'], 'risk-a')
                runtime.close()
        asyncio.run(run())

    def test_capture_does_not_wait_for_pose_and_latest_frame_replaces_pending(self):
        async def run():
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                class Capture:
                    session = 'walk'
                    epoch = 1
                    scale = .001
                    capture_boot_id = 'boot'
                    guidance_config_path = None
                    out = root
                    tracker_calibration = {'device_serial': 'd435i',
                        'depth_scale_m': .001, 'session_id': 'walk',
                        'depth': {'fx': 600., 'fy': 600., 'cx': 320., 'cy': 240.},
                        'color': {'fx': 600., 'fy': 600., 'cx': 320., 'cy': 240.},
                        'depth_to_color_matrix': np.eye(4).tolist()}
                    seq = 0
                    def __init__(self):
                        self.pipe = type('Pipe', (), {'selected': None})()
                        self.rows = []
                    def record(self, row):
                        self.rows.append(row)
                capture = Capture()
                source = ObstacleContractPlayer(session='walk', producer_id='main',
                    clock_id='clock', evidence_mode='live', clock=time.monotonic_ns)
                runtime = ClassroomGuidanceRuntime(capture, source,
                    config={'schema': 'classroom-guidance-candidate.v1',
                            'obstacle_detection': {'min_blocked_cells': 3,
                                                   'stable_overlap_iou': .25}},
                    loop=asyncio.get_running_loop())
                runtime._submit = lambda job: None
                def slow_pose(frame, now_ms):
                    time.sleep(.12)
                    return {'tracking': 'tracking', 'source_epoch': 1,
                        'reference_epoch': 1, 'frame_id': frame.frame_id,
                        'T_anchor_camera': np.eye(4).tolist()}
                runtime.fast_tracker.update = slow_pose
                runtime.head_approach.observe = lambda *args, **kwargs: {
                    'status': 'approaching_near_surface', 'imminent': True}
                runtime.front.observe = lambda *args, **kwargs: {
                    'status': 'blocked', 'session': 'walk', 'sourceEpoch': 1,
                    'sourceRef': f'walk:epoch1:{kwargs["seq"]}',
                    'seq': kwargs['seq'], 'observedNs': kwargs['observed_ns'],
                    'deadlineNs': kwargs['observed_ns'] + 500_000_000,
                    'movementPermission': False, 'clearConfirmed': False}
                raw = np.full((480, 640), 1000, dtype=np.uint16)
                color = np.zeros((480, 640, 3), dtype=np.uint8)
                elapsed = []
                for seq in (1, 2, 3):
                    stamp = time.monotonic_ns()
                    wall_ms = time.time_ns() / 1e6
                    capture.pipe.selected = (Group(seq, wall_ms - 10),
                        {'host_wall_at_receive_ms': wall_ms,
                         'host_mono_at_receive_ns': stamp,
                         'wall_mono_sample_skew_ns': 0})
                    start = time.perf_counter()
                    runtime.observe(raw, color, {}, seq=seq,
                        observed_ns=stamp, sdk_frame=seq)
                    elapsed.append(time.perf_counter() - start)
                await asyncio.sleep(.30)
                self.assertLess(max(elapsed), .08)
                self.assertGreaterEqual(runtime.dropped_fast, 1)
                risk = [item for item in list(source.queue.queue)
                        if item.get('type') == 'scene.result']
                self.assertTrue(risk)
                self.assertEqual(risk[-1]['data']['source_epoch'], 1)
                runtime.close()
        asyncio.run(run())


if __name__ == '__main__':
    unittest.main()

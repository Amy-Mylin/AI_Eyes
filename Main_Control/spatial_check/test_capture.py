"""假设备验证采集中断留证；不会访问真实 D435i。"""

import json
import itertools
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import capture


class FakeFrame:
    def __init__(self, number):
        self.number = number

    def get_data(self):
        return np.full((4, 4), 1000, dtype=np.uint16)

    def get_frame_number(self):
        return self.number

    def get_timestamp(self):
        return float(self.number)

    def get_frame_timestamp_domain(self):
        return 'fake-hardware'


class FakeColorFrame(FakeFrame):
    def get_data(self):
        return np.full((4, 4, 3), 80, dtype=np.uint8)

    def get_timestamp(self):
        return float(self.number) + 0.25

    def get_frame_timestamp_domain(self):
        return 'fake-color-clock'


class FakeFrames:
    def __init__(self, number):
        self.number = number

    def get_depth_frame(self):
        return FakeFrame(self.number)

    def get_color_frame(self):
        return FakeColorFrame(self.number + 100)


class FakeProfile:
    def as_video_stream_profile(self):
        return self

    def get_intrinsics(self):
        return types.SimpleNamespace(width=4, height=4, fx=2.0, fy=2.0, ppx=2.0, ppy=2.0,
                                     model='distortion.none', coeffs=[0] * 5)

    def get_stream(self, _):
        return self

    def get_device(self):
        return self

    def first_depth_sensor(self):
        return self

    def get_depth_scale(self):
        return 0.001

    def get_info(self, _):
        return 'fake-serial'


class FakePipeline:
    def __init__(self, interrupt_on_8=True):
        self.calls = 0
        self.poll_calls = 0
        self.stopped = False
        self.interrupt_on_8 = interrupt_on_8

    def start(self, _):
        return FakeProfile()

    def wait_for_frames(self, timeout_ms):
        self.calls += 1
        if self.interrupt_on_8 and self.calls == 8:
            raise KeyboardInterrupt('fake interruption')
        return FakeFrames(self.calls)

    def poll_for_frames(self):
        self.poll_calls += 1
        return FakeFrames(6) if self.poll_calls == 1 else None

    def stop(self):
        self.stopped = True


class CaptureTests(unittest.TestCase):
    def test_selected_stage_without_measurement_records_color_clock(self):
        self.assertEqual(capture.select_stages(('恢复', '空地')), ('空地', '恢复'))
        for invalid in (('空地', '空地'), ('新阶段',), ()):
            with self.assertRaises(ValueError):
                capture.select_stages(invalid)
        setup = {
            'camera_mount': {'source': 'synthetic', 'height_m': 0.85,
                             'orientation': 'synthetic', 'fixation': 'synthetic'},
            'body': {'source': 'synthetic', 'width_m': None, 'height_m': None,
                     'depth_m': None, 'clearance_m': None,
                     'width_source': 'pending', 'height_source': 'pending',
                     'depth_source': 'pending', 'clearance_source': 'pending'},
            'ruler': {'source': 'not measured', 'instrument': None},
            'scene': {'source': 'synthetic', 'fixed_forward': 'synthetic'},
            'operator': {'source': 'synthetic'},
        }
        fake_pipeline = FakePipeline(interrupt_on_8=False)
        fake_sdk = types.SimpleNamespace(
            pipeline=lambda: fake_pipeline,
            config=lambda: types.SimpleNamespace(enable_stream=lambda *a: None),
            stream=types.SimpleNamespace(depth='depth', color='color'),
            format=types.SimpleNamespace(z16='z16', rgb8='rgb8'),
            camera_info=types.SimpleNamespace(serial_number='serial'))
        ticks = itertools.count(start=200_000, step=200_000)
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            setup_path = base / 'setup.json'
            setup_path.write_text(json.dumps(setup), encoding='utf-8')
            with self.assertRaises(ValueError):
                capture.load_setup(setup_path)
            validated = capture.load_setup(setup_path, skip_measurements=True)
            out = base / 'session'
            with patch.dict('sys.modules', {'pyrealsense2': fake_sdk}), \
                    patch.object(capture, 'boot_id', return_value='fake-boot'), \
                    patch.object(capture.time, 'monotonic_ns', side_effect=lambda: next(ticks)), \
                    patch('builtins.input', side_effect=['恢复']):
                capture.capture(out, validated, None, 0.001, 15, 4, 4, True,
                                stages=('恢复',), skip_measurements=True)
            manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['status'], 'completed')
            self.assertEqual(len(manifest['stages']), 1)
            stage = manifest['stages'][0]
            self.assertEqual(stage['label'], '恢复')
            self.assertIsNone(stage['ruler_clearance_m'])
            self.assertEqual(stage['ruler_source'], '本轮未量尺，仅记录几何')
            self.assertEqual(stage['operator_note'], '')
            frame = stage['frames'][0]
            self.assertEqual(frame['frame_number'], 7)
            self.assertEqual(frame['d435i_rgb_frame_number'], 107)
            self.assertEqual(frame['d435i_rgb_sdk_timestamp_ms'], 107.25)
            self.assertEqual(frame['d435i_rgb_sdk_timestamp_domain'], 'fake-color-clock')
            self.assertTrue((out / '00_恢复' / frame['d435i_rgb_file']).is_file())
            self.assertTrue(fake_pipeline.stopped)

    def test_interruption_keeps_first_frame_and_failure(self):
        fake_pipeline = FakePipeline()
        fake_sdk = types.SimpleNamespace(
            pipeline=lambda: fake_pipeline, config=lambda: types.SimpleNamespace(enable_stream=lambda *a: None),
            stream=types.SimpleNamespace(depth='depth'), format=types.SimpleNamespace(z16='z16'),
            camera_info=types.SimpleNamespace(serial_number='serial'))
        setup = {'ruler': {'source': 'synthetic'}}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'session'
            with patch.dict('sys.modules', {'pyrealsense2': fake_sdk}), patch.object(capture, 'boot_id', return_value='fake-boot'), patch('builtins.input', return_value='空地'):
                with self.assertRaises(KeyboardInterrupt):
                    capture.capture(out, setup, None, 1, 15, 4, 4, False)
            manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(len(manifest['warmup']), 5)
            stage = manifest['stages'][0]
            self.assertEqual(stage['status'], 'failed')
            self.assertEqual(len(stage['frames']), 1)
            self.assertEqual(stage['discarded_pre_stage_frames'], 1)
            self.assertEqual(stage['discarded_old_frames'], 1)
            self.assertEqual(stage['frames'][0]['frame_number'], 7)
            self.assertTrue((out / '00_空地' / stage['frames'][0]['file']).is_file())
            self.assertIn('KeyboardInterrupt', stage['failure'])
            self.assertTrue(fake_pipeline.stopped)


if __name__ == '__main__':
    unittest.main()

"""旧原片保持离线身份；缺佩戴标定时报告缺口而非伪造通行。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'route_navigation'))
from navigation import load_capture_frame
from classroom_guidance_provider import (ClassroomGuidanceProvider,
    load_candidate_config, wall_mono_now_ms)


class ClassroomGuidanceProviderTest(unittest.TestCase):
    def test_invalid_hot_reload_revokes_once_and_restoring_same_config_recovers(self):
        config = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'candidate.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            provider = ClassroomGuidanceProvider(config, config_path=path)
            frame = type('FrameStub', (), {'session_id': 's', 'frame_id': 'f1',
                'calibration': {'device_serial': 'serial',
                    'depth_intrinsics_sha256': 'd',
                    'color_intrinsics_sha256': 'c'}})()
            path.write_text('{invalid', encoding='utf-8')
            self.assertTrue(provider.config_changed_on_disk())
            self.assertTrue(provider._reload_config(frame=frame, epoch=1,
                pose={'reference_epoch': 1}, boot_id='boot'))
            self.assertFalse(provider.config_changed_on_disk())
            self.assertIn('candidate_config_invalid', provider.config_error)
            path.write_text(json.dumps(config), encoding='utf-8')
            self.assertTrue(provider._reload_config(frame=frame, epoch=1,
                pose={'reference_epoch': 1}, boot_id='boot'))
            self.assertIsNone(provider.config_error)

    def test_sdk_global_time_uses_same_boot_wall_mono_bridge(self):
        frame = load_capture_frame(Path('Scene_Capture/captures/20261109_165408'), 0)
        frame.clock = frame.depth_clock = 'timestamp_domain.global_time'
        frame.rgb_timestamp_ms = 1_000_000.
        frame.depth_timestamp_ms = 1_000_005.
        frame.frame_id = 'same-frame'
        bridge = {'boot_id': 'boot-a', 'session_id': frame.session_id,
            'source_epoch': 1, 'source_frame_id': frame.frame_id,
            'rgb_sdk_timestamp_ms': frame.rgb_timestamp_ms,
            'depth_sdk_timestamp_ms': frame.depth_timestamp_ms,
            'host_wall_at_receive_ms': 1_000_100.,
            'host_mono_at_receive_ns': 9_000_000_000,
            'wall_mono_sample_skew_ns': 1_000_000}
        self.assertAlmostEqual(wall_mono_now_ms(frame, bridge,
            observed_ns=9_010_000_000, now_ns=9_100_000_000,
            boot_id='boot-a', session=frame.session_id, epoch=1),
            1_000_200.)
        for change in ({'boot_id':'old-boot'},
                       {'host_wall_at_receive_ms': 1_000_900.},
                       {'wall_mono_sample_skew_ns': 30_000_000}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                wall_mono_now_ms(frame, {**bridge, **change},
                    observed_ns=9_010_000_000, now_ns=9_100_000_000,
                    boot_id='boot-a', session=frame.session_id, epoch=1)

    def test_saved_real_rgbd_without_live_bridge_or_site_geometry_is_unknown(self):
        config = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
        provider = ClassroomGuidanceProvider(config)
        capture = Path('Scene_Capture/captures/20261109_165408')
        frame = load_capture_frame(capture, 0)
        depth_path = capture / 'depth' / f'{frame.frame_id}.png'
        result = provider.process(frame, depth_path,
            observed_ns=10_000_000_000, now_ns=10_010_000_000,
            boot_id='current-boot-not-in-record', source_epoch=1,
            bridge={}, clock_id='test-clock')
        self.assertFalse(result['movement_permission'])
        self.assertEqual(result['bypass']['status'], 'unknown')
        self.assertIn('global_time_host_bridge_missing_or_invalid', result['missing'])
        self.assertIn('wearable_ground_transform_missing', result['missing'])
        self.assertIn('camera_foot_to_body_center_bound_missing', result['missing'])
        self.assertIn('locked_task_axis_missing', result['missing'])
        self.assertFalse(result['policy_fact']['authorization']['approved'])


if __name__ == '__main__':
    unittest.main()

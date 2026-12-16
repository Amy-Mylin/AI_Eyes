"""坏固定配置持续拒绝，只有重新读到有效内容才恢复。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from classroom_guidance_provider import ClassroomGuidanceProvider, load_candidate_config


HERE = Path(__file__).resolve().parent


class ProviderConfigGuardTest(unittest.TestCase):
    def test_invalid_json_is_sticky_and_valid_config_recovers(self):
        original = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
        body = json.loads((HERE.parent / 'fixed_person_trial.json').read_text('utf-8'))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'classroom-guidance-candidate.json'
            path.write_text(json.dumps(original), encoding='utf-8')
            provider = ClassroomGuidanceProvider(original, body_profile=body,
                                                 config_path=path)
            frame = SimpleNamespace(session_id='current', calibration={})
            pose = {'reference_epoch': 1}
            path.write_text('{broken', encoding='utf-8')
            self.assertTrue(provider._reload_config(frame=frame, epoch=1,
                pose=pose, boot_id='boot'))
            self.assertTrue(provider.config_error.startswith('candidate_config_invalid:'))
            self.assertTrue(provider.config_changed_on_disk())
            self.assertTrue(provider._reload_config(frame=frame, epoch=1,
                pose=pose, boot_id='boot'))
            self.assertTrue(provider.config_error.startswith('candidate_config_invalid:'))
            path.write_text(json.dumps(original), encoding='utf-8')
            self.assertTrue(provider._reload_config(frame=frame, epoch=1,
                pose=pose, boot_id='boot'))
            self.assertIsNone(provider.config_error)

    def test_later_scene_confirmation_keeps_ground_and_adds_ttl(self):
        original = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
        body = json.loads((HERE.parent / 'fixed_person_trial.json').read_text('utf-8'))
        identity = {'session_id': 'current', 'source_epoch': 1,
                    'reference_epoch': 1, 'boot_id': 'boot',
                    'device_serial': 'device',
                    'depth_intrinsics_sha256': 'depth',
                    'color_intrinsics_sha256': 'color'}
        floor = {**identity, 'status': 'verified', 'version': 'first-start-G'}
        axis = {**identity, 'status': 'confirmed_startup_alignment',
                'task_forward_anchor': [0, 0, 1]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'classroom-guidance-candidate.json'
            path.write_text(json.dumps(original), encoding='utf-8')
            provider = ClassroomGuidanceProvider(original, body_profile=body,
                                                 config_path=path)
            provider.auto_floor_candidate = {'floor_reference': floor,
                                             'task_axis': axis}
            updated = json.loads(json.dumps(original))
            updated['scene_control']['status'] = 'verified'
            updated['scene_static_limits'] = {
                'status': 'verified', 'static_free_ttl_s': 20,
                'static_free_ttl_source': '本轮现场受控声明',
                'static_structure_ttl_s': 20,
                'static_structure_ttl_source': '本轮现场受控声明'}
            path.write_text(json.dumps(updated), encoding='utf-8')
            frame = SimpleNamespace(session_id='current', calibration={
                'device_serial': 'device', 'depth_intrinsics_sha256': 'depth',
                'color_intrinsics_sha256': 'color'})
            self.assertTrue(provider._reload_config(frame=frame, epoch=1,
                pose={'reference_epoch': 1}, boot_id='boot'))
            self.assertEqual(provider.config['floor_reference']['version'], 'first-start-G')
            self.assertEqual(provider.config['task_axis']['task_forward_anchor'], [0, 0, 1])
            self.assertEqual(provider.config['floor_reference']['static_floor_ttl_s'], 20)
            self.assertEqual(provider.config['floor_reference']['static_floor_ttl_source'],
                             '本轮现场受控声明')
            self.assertIsNotNone(provider.auto_floor_candidate)

    def test_site_click_binds_only_fresh_matching_run_and_safe_inner_domain(self):
        config = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
        body = json.loads((HERE.parent / 'fixed_person_trial.json').read_text('utf-8'))
        provider = ClassroomGuidanceProvider(config, body_profile=body)
        floor = {'status': 'verified', 'session_id': 'current', 'source_epoch': 2,
            'reference_epoch': 3, 'boot_id': 'boot', 'device_serial': 'device',
            'depth_intrinsics_sha256': 'depth', 'color_intrinsics_sha256': 'color'}
        provider.config['floor_reference'] = floor
        provider.auto_floor_candidate = {'floor_reference': floor,
            'work_domain': {'start_foot_G_xz_m': [0, 0],
                            'start_forward_G_xz': [0, 1],
                            'start_left_G_xz': [1, 0],
                            'bounds_xz_m': [-1, 1, 0.5, 3]}}
        with self.assertRaisesRegex(ValueError, '当前G原帧绑定缺失'):
            provider.confirm_controlled_scene(no_other_movers=True,
                chair_stationary=True, now_ns=1_100_000_000)
        context = {'session_id': 'current', 'source_epoch': 2,
            'reference_epoch': 3, 'boot_id': 'boot', 'device_serial': 'device',
            'depth_intrinsics_sha256': 'depth', 'color_intrinsics_sha256': 'color',
            'source_frame_id': 'f7', 'observed_ns': 1_000_000_000,
            'valid_until_ns': 1_500_000_000}
        provider.last_live_context = context
        with self.assertRaises(ValueError):
            provider.confirm_controlled_scene(no_other_movers=True,
                chair_stationary=True, now_ns=1_500_000_000)
        provider.last_live_context = {**context, 'boot_id': 'old-boot'}
        with self.assertRaises(ValueError):
            provider.confirm_controlled_scene(no_other_movers=True,
                chair_stationary=True, now_ns=1_100_000_000)
        provider.last_live_context = context
        provider.config_error = 'candidate_config_invalid:broken'
        with self.assertRaises(ValueError):
            provider.confirm_controlled_scene(no_other_movers=True,
                chair_stationary=True, now_ns=1_100_000_000)
        provider.config_error = None
        with self.assertRaises(ValueError):
            provider.confirm_controlled_scene(no_other_movers=False,
                chair_stationary=True, now_ns=1_100_000_000)
        result = provider.confirm_controlled_scene(no_other_movers=True,
            chair_stationary=True, now_ns=1_100_000_000)
        self.assertEqual(result['bounds_xz_m'], [-2, 2, -0.4, 6.1])
        self.assertEqual(len(result['bounds_polygon_G_xz_m']), 4)
        self.assertEqual(provider.config['scene_control']['session_id'], 'current')
        self.assertEqual(provider.config['scene_control']['boot_id'], 'boot')
        self.assertEqual(provider.config['scene_control']['source_epoch'], 2)
        self.assertEqual(provider.config['floor_reference']['static_floor_ttl_s'], 10.)
        spec = {'session_id': 'current', 'source_epoch': 2, 'boot_id': 'boot'}
        provider._scene_control(spec, 1.2)
        provider.confirmed_scene_id = None
        with self.assertRaisesRegex(ValueError, 'polygon_or_bounds_invalid'):
            provider._scene_control(spec, 1.2)
        provider.confirmed_scene_id = result['scene_id']
        provider.config['scene_control']['bounds_xz_m'] = [-1, 1, 0, 4]
        with self.assertRaisesRegex(ValueError, 'polygon_or_bounds_invalid'):
            provider._scene_control(spec, 1.2)


if __name__ == '__main__':
    unittest.main()

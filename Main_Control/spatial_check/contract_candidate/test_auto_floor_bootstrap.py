"""仅软件接线：独立原Z16可自动填地面/轴，体心界仍不生成。"""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from classroom_guidance_provider import ClassroomGuidanceProvider
from connected_bypass_candidate import _wearable_ground_binding_valid
from bootstrap_floor_candidate import derive_auto_floor_and_axis
from navigation import Frame
from replay_provider_physical import make_config, profile_intrinsics


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'Main_Control/integration/results/classroom_guidance_20261115/review/x0_d435i_34x26_straight'
PROFILE = ROOT / 'Scene_Capture/evidence/online4h_20261115/measured/shared-real/source-calibration.json'


class AutoFloorBootstrapTest(unittest.TestCase):
    def test_bad_first_floor_view_does_not_replace_start_direction(self):
        records = [json.loads(line) for line in
                   (SOURCE/'frames.jsonl').read_text(encoding='utf8').splitlines()[:3]]
        profile = json.loads(PROFILE.read_text(encoding='utf8'))
        config, depth, color = make_config(records[0], profile, SOURCE, normal_scope=True)
        config['mode'] = 'live'
        config['floor_reference'] = {'status': 'pending_site_measurement'}
        config['task_axis'] = {'status': 'pending_start_confirmation'}
        provider = ClassroomGuidanceProvider(config)
        calibration = {'session_id': records[0]['spec']['session_id'],
            'device_serial': profile['serial'], 'depth': depth, 'color': color,
            'depth_to_color_matrix': records[0]['spec']['rgb_from_depth']['matrix'],
            'depth_scale_m': profile['depth_scale_m'],
            'depth_intrinsics_sha256': config['center_bound']['depth_intrinsics_sha256'],
            'color_intrinsics_sha256': config['center_bound']['color_intrinsics_sha256']}
        calls = [0]
        def one_bad_first(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                raise ValueError('首地面ROI无回波')
            return derive_auto_floor_and_axis(*args, **kwargs)
        with patch('classroom_guidance_provider.derive_auto_floor_and_axis',
                   side_effect=one_bad_first):
            for index, record in enumerate(records):
                source, pose = record['spec'], copy.deepcopy(record['pose'])
                pose['evidence_mode'] = 'live'
                frame = Frame(source_capture=source['source_capture'],
                    run_id='synthetic-software-only', session_id=source['session_id'],
                    stream_id=source['stream_id'], frame_id=source['source_frame_id'],
                    rgb_frame_id=pose['rgb_frame_id'],
                    depth_frame_id=pose['depth_frame_id'],
                    rgb_timestamp_ms=pose['rgb_timestamp_ms'],
                    depth_timestamp_ms=source['sdk_timestamp_ms'],
                    clock=source['sdk_timestamp_domain'],
                    depth_clock=source['sdk_timestamp_domain'],
                    rgb=np.zeros((480,640,3),np.uint8),
                    depth=np.zeros((480,640),np.uint16), calibration=calibration)
                provider._try_auto_bootstrap(frame, SOURCE/record['png'], pose,
                    epoch=1, boot_id=source['boot_id'], startup_confirmed=True,
                    now_s=source['frame_monotonic_s'] + (0.5 if index == 2 else 0.))
        self.assertEqual(calls[0], 2)
        self.assertEqual(provider.config['floor_reference']['status'], 'verified')
        self.assertEqual(provider.config['task_axis']['start_source_frame_id'],
                         records[0]['spec']['source_frame_id'])
        self.assertEqual(provider.config['floor_reference']['source_capture'],
                         records[1]['spec']['source_capture'])

    def test_renaming_one_raw_png_cannot_count_as_second_view(self):
        record = json.loads((SOURCE/'frames.jsonl').read_text(encoding='utf8').splitlines()[0])
        profile = json.loads(PROFILE.read_text(encoding='utf8'))
        with self.assertRaisesRegex(ValueError, '同一原深度PNG'):
            derive_auto_floor_and_axis(SOURCE/record['png'], SOURCE/record['png'],
                depth_intrinsics=profile_intrinsics(profile['depth']),
                color_intrinsics=profile_intrinsics(profile['color']),
                scale_m=profile['depth_scale_m'],
                T_anchor_rgb_first=record['pose']['T_anchor_camera'],
                T_anchor_rgb_second=record['pose']['T_anchor_camera'],
                T_rgb_depth=record['spec']['rgb_from_depth']['matrix'],
                context={'session_id':'synthetic-only','source_epoch':1,
                    'reference_epoch':1,'boot_id':None,
                    'recording_context_id':'synthetic-source-hash',
                    'source_boot_id_unknown':True,
                    'device_serial':profile['serial'],
                    'first_frame_id':'a','second_frame_id':'b',
                    'source_capture':'software','evidence_mode':'saved_depth'})

    def test_saved_files_cannot_claim_live_without_each_frame_pose_binding(self):
        rows = [json.loads(line) for line in
                (SOURCE/'frames.jsonl').read_text(encoding='utf8').splitlines()[:2]]
        profile = json.loads(PROFILE.read_text(encoding='utf8'))
        with self.assertRaisesRegex(ValueError, '原帧与位姿绑定'):
            derive_auto_floor_and_axis(SOURCE/rows[0]['png'], SOURCE/rows[1]['png'],
                depth_intrinsics=profile_intrinsics(profile['depth']),
                color_intrinsics=profile_intrinsics(profile['color']),
                scale_m=profile['depth_scale_m'],
                T_anchor_rgb_first=rows[0]['pose']['T_anchor_camera'],
                T_anchor_rgb_second=rows[1]['pose']['T_anchor_camera'],
                T_rgb_depth=rows[0]['spec']['rgb_from_depth']['matrix'],
                context={'session_id':'software-only','source_epoch':1,
                    'reference_epoch':1,'boot_id':'fake-boot',
                    'device_serial':profile['serial'],
                    'first_frame_id':'f1','second_frame_id':'f2',
                    'source_capture':'software','evidence_mode':'live'})

    def test_saved_synthetic_depth_software_wiring_leaves_center_bound_separate(self):
        records = [json.loads(line) for line in
                   (SOURCE/'frames.jsonl').read_text(encoding='utf8').splitlines()[:2]]
        profile = json.loads(PROFILE.read_text(encoding='utf8'))
        config, depth, color = make_config(records[0], profile, SOURCE, normal_scope=True)
        config['mode'] = 'live'
        config['floor_reference'] = {'status': 'pending_site_measurement'}
        config['task_axis'] = {'status': 'pending_start_confirmation'}
        config['scene_control']['bounds_coordinate_frame'] = 'fixed_ground_G_xz_m'
        provider = ClassroomGuidanceProvider(config)
        calibration = {'session_id': records[0]['spec']['session_id'],
            'device_serial': profile['serial'], 'depth': depth, 'color': color,
            'depth_to_color_matrix': records[0]['spec']['rgb_from_depth']['matrix'],
            'depth_scale_m': profile['depth_scale_m'],
            'depth_intrinsics_sha256': config['center_bound']['depth_intrinsics_sha256'],
            'color_intrinsics_sha256': config['center_bound']['color_intrinsics_sha256']}
        for record in records:
            source, pose = record['spec'], copy.deepcopy(record['pose'])
            pose['evidence_mode'] = 'live'
            frame = Frame(source_capture=source['source_capture'], run_id='synthetic-software-only',
                session_id=source['session_id'], stream_id=source['stream_id'],
                frame_id=source['source_frame_id'], rgb_frame_id=pose['rgb_frame_id'],
                depth_frame_id=pose['depth_frame_id'],
                rgb_timestamp_ms=pose['rgb_timestamp_ms'],
                depth_timestamp_ms=source['sdk_timestamp_ms'],
                clock=source['sdk_timestamp_domain'], depth_clock=source['sdk_timestamp_domain'],
                rgb=np.zeros((480,640,3),np.uint8), depth=np.zeros((480,640),np.uint16),
                calibration=calibration)
            provider._try_auto_bootstrap(frame, SOURCE/record['png'], pose,
                epoch=1, boot_id=source['boot_id'], startup_confirmed=True,
                now_s=source['frame_monotonic_s'])
        self.assertEqual(provider.config['floor_reference']['status'], 'verified',
                         provider.auto_bootstrap_error)
        self.assertEqual(provider.config['task_axis']['status'],
                         'confirmed_startup_alignment')
        self.assertEqual(provider.config['center_bound'], config['center_bound'])
        self.assertIsNone(provider.config['floor_reference']['height_tape_m'])
        self.assertIsNone(provider._binding_error(provider.config, frame, 1,
                                                  pose, source['boot_id']))
        spec = provider._spec(frame, SOURCE/records[1]['png'],
            observed_ns=10_000_000_000, now_ns=10_010_000_000,
            boot_id=source['boot_id'], source_epoch=1, bridge={}, fixture=False)
        self.assertTrue(_wearable_ground_binding_valid(
            spec['camera_to_world'], spec, pose))


if __name__ == '__main__':
    unittest.main()

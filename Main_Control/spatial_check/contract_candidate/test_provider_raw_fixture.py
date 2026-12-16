"""物理生成Z16经正常Provider几何路径；始终标合成，缺格不得授权。"""

import asyncio
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / 'route_navigation'))
from classroom_guidance_provider import ClassroomGuidanceProvider, load_candidate_config
from connected_bypass_candidate import intrinsics_fingerprint
from navigation import Frame
from prepare_wearable_floor import derive_floor_reference
from offline_policy_recorder import OfflinePolicyRecorder


class RawFixtureProviderTest(unittest.TestCase):
    def test_original_synthetic_z16_runs_check_without_live_identity_or_fake_certificate(self):
        intr = {'width': 640, 'height': 480, 'fx': 600., 'fy': 600.,
            'cx': 320., 'cy': 240., 'ppx': 320., 'ppy': 240.,
            'distortion_model': 'none', 'coefficients': [0., 0., 0., 0., 0.],
            'source': 'explicit_synthetic_profile'}
        y = np.arange(480, dtype=float)[:, None]
        z = 1.5 / (.9 * (y - 240.) / 600. + .43)
        raw = np.broadcast_to(np.rint(z * 1000), (480, 640)).astype(np.uint16).copy()
        raw[180:285, 300:340] = 1600
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'depth.png'
            Image.fromarray(raw).save(path)
            context = {'session_id': 'fixture-walk', 'source_epoch': 1,
                'source_frame_id': 'fixture-walk:epoch1:1', 'reference_epoch': 1,
                'boot_id': 'fixture-boot', 'device_serial': 'synthetic-sensor',
                'depth_intrinsics_sha256': intrinsics_fingerprint(intr),
                'color_intrinsics_sha256': intrinsics_fingerprint(intr),
                'T_anchor_rgb': np.eye(4).tolist(),
                'T_rgb_depth': np.eye(4).tolist(),
                'depth_file': str(path), 'evidence_mode': 'synthetic'}
            floor = derive_floor_reference(path, intr, .001, 1.5, context,
                ground_source='合成原平面', measurement_source='合成1.5米')
            floor['status'] = 'verified'
            config = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
            config['mode'] = 'synthetic_fixture'
            config['recording_context_id'] = 'raw-fixture-one'
            config['floor_reference'] = floor
            config['center_bound'] = {'status': 'verified',
                'source_kind': 'synthetic_fixture', 'version': 'synthetic-bound-v1',
                'source': '合成体心范围',
                'session_id': 'fixture-walk', 'source_epoch': 1,
                'reference_epoch': 1, 'boot_id': 'fixture-boot',
                'device_serial': 'synthetic-sensor',
                'depth_intrinsics_sha256': intrinsics_fingerprint(intr),
                'color_intrinsics_sha256': intrinsics_fingerprint(intr),
                'max_offset_m': .05, 'geometry_error_m': .02,
                'valid_until_s': 10.5, 'valid_scope': 'explicit synthetic scope'}
            config['task_axis'] = {'status': 'confirmed_startup_alignment',
                'confirmation_source': '合成起步轴',
                'task_forward_anchor': [0., 0., 1.],
                'session_id': 'fixture-walk', 'source_epoch': 1,
                'reference_epoch': 1, 'boot_id': 'fixture-boot',
                'device_serial': 'synthetic-sensor',
                'depth_intrinsics_sha256': intrinsics_fingerprint(intr),
                'color_intrinsics_sha256': intrinsics_fingerprint(intr)}
            calibration = {'session_id': 'fixture-walk',
                'device_serial': 'synthetic-sensor', 'depth': intr, 'color': intr,
                'depth_to_color': {'rotation': [1.,0.,0.,0.,1.,0.,0.,0.,1.],
                                   'translation': [0.,0.,0.]},
                'depth_to_color_matrix': np.eye(4).tolist(),
                'depth_scale_m': .001,
                'depth_intrinsics_sha256': intrinsics_fingerprint(intr),
                'color_intrinsics_sha256': intrinsics_fingerprint(intr)}
            frame = Frame(source_capture='synthetic-z16', run_id='fixture-run',
                session_id='fixture-walk', stream_id='synthetic-stream',
                frame_id='fixture-walk:epoch1:1', rgb_frame_id=1,
                depth_frame_id=1, rgb_timestamp_ms=1000.,
                depth_timestamp_ms=1000., clock='timestamp_domain.global_time',
                depth_clock='timestamp_domain.global_time',
                rgb=np.zeros((480,640,3),dtype=np.uint8), depth=raw,
                calibration=calibration)
            pose = {'tracking': 'tracking', 'evidence_mode': 'offline_replay',
                'session_id': frame.session_id, 'stream_id': frame.stream_id,
                'source_capture': frame.source_capture, 'source_epoch': 1,
                'frame_id': frame.frame_id, 'rgb_frame_id': 1, 'depth_frame_id': 1,
                'clock': frame.clock, 'rgb_timestamp_ms': 1000.,
                'reference_epoch': 1, 'valid_until_ms': 1700.,
                'T_anchor_camera': np.eye(4).tolist(),
                'quality': {'source': 'explicit synthetic pose'}}
            provider = ClassroomGuidanceProvider(config)
            result = provider.process(frame, path, observed_ns=10_000_000_000,
                now_ns=10_010_000_000, boot_id='fixture-boot',
                source_epoch=1, bridge={}, clock_id='fixture-clock',
                fixture=True, pose_override=pose)
            self.assertTrue(result['checked'], result['missing'])
            self.assertEqual(result['bypass'].get('evidence_type'), 'synthetic_fixture',
                             (result['bypass'], result['missing']))
            self.assertEqual(result['policy_fact']['deadline_clock_domain'],
                             'recorded_monotonic_context')
            self.assertFalse(result['movement_permission'])
            async def check_record():
                recorder = OfflinePolicyRecorder(session_id='fixture-walk',
                                                 clock_id='fixture-clock')
                await recorder.start(before_first_observed_ms=9900)
                published = await recorder.accept_provider_result(result)
                self.assertEqual(published, [])
                self.assertEqual(recorder.records[-1]['policy_fact'],
                                 result['policy_fact'])
            asyncio.run(check_record())


if __name__ == '__main__':
    unittest.main()

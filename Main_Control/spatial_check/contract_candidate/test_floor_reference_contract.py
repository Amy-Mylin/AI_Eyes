"""直接用佩戴地面工具产物核候选Provider的合同适配字段。"""

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from connected_bypass_candidate import intrinsics_fingerprint
from prepare_wearable_floor import derive_floor_reference
from classroom_guidance_provider import ClassroomGuidanceProvider, load_candidate_config


class FloorReferenceContractTest(unittest.TestCase):
    def test_real_floor_helper_shape_is_adapted_without_changing_matrix_or_identity(self):
        intr = {'width': 640, 'height': 480, 'fx': 600., 'fy': 600.,
            'cx': 320., 'cy': 240., 'distortion_model': 'none',
            'coefficients': [0., 0., 0., 0., 0.], 'source': '同帧SDK内参'}
        y = np.arange(480, dtype=float)[:, None]
        direction_y = (y - intr['cy']) / intr['fy']
        plane_z = 1.5 / (.9 * direction_y + .43)
        raw = np.broadcast_to(np.rint(plane_z * 1000), (480, 640)).astype(np.uint16)
        with tempfile.TemporaryDirectory() as temporary:
            depth = Path(temporary) / '000001.png'
            Image.fromarray(raw).save(depth)
            context = {'session_id': 'walk', 'source_epoch': 1,
                'source_frame_id': 'walk:epoch1:1', 'reference_epoch': 1,
                'boot_id': 'boot', 'device_serial': 'serial',
                'depth_intrinsics_sha256': intrinsics_fingerprint(intr),
                'color_intrinsics_sha256': 'c' * 64,
                'T_anchor_rgb': np.eye(4).tolist(),
                'T_rgb_depth': np.eye(4).tolist(),
                'depth_file': str(depth), 'evidence_mode': 'live'}
            floor = derive_floor_reference(depth, intr, .001, 1.5, context,
                ground_source='本测试原深度平面', measurement_source='本测试高度')
            self.assertEqual(floor['status'], 'verified')
            config = load_candidate_config(HERE / 'classroom-guidance-candidate.json')
            config['floor_reference'] = floor
            provider = ClassroomGuidanceProvider(config)
            calibration = {'depth': intr, 'color': intr,
                'depth_to_color_matrix': np.eye(4).tolist(),
                'depth_scale_m': .001, 'device_serial': 'serial',
                'depth_intrinsics_sha256': intrinsics_fingerprint(intr),
                'color_intrinsics_sha256': 'c' * 64}
            frame = type('FrameStub', (), {'calibration': calibration,
                'source_capture': 'd435i:serial', 'stream_id': 'd435i-rgbd:epoch1',
                'frame_id': 'walk:epoch1:1', 'depth_frame_id': 1,
                'session_id': 'walk', 'depth_timestamp_ms': 1000.,
                'depth_clock': 'timestamp_domain.global_time'})()
            spec = provider._spec(frame, depth, observed_ns=1_000_000_000,
                now_ns=1_010_000_000, boot_id='boot', source_epoch=1, bridge={})
            adapted = spec['camera_to_world']
            self.assertEqual(adapted['matrix'], floor['camera_to_world']['matrix'])
            self.assertEqual(adapted['anchor_ground_matrix'], floor['T_anchor_ground'])
            self.assertEqual(adapted['ground_validity'], floor['ground_validity'])
            self.assertEqual(adapted['verification_status'], 'verified')
            self.assertEqual(adapted['source_epoch'], floor['source_epoch'])
            self.assertEqual(adapted['depth_sha256'], floor['depth_sha256'])


if __name__ == '__main__':
    unittest.main()

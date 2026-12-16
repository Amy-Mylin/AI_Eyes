"""唯一相机 owner 的彩深接线；本文件不会打开设备或导入旧采集脚本。"""
from __future__ import annotations

import json
import time
import copy
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

try:
    from .input import FrameGate, _fingerprint, _frame_index, _intrinsics, make_packet
except ImportError:
    from input import FrameGate, _fingerprint, _frame_index, _intrinsics, make_packet


def nearest_host_pairs(rgb_samples: Iterable[dict], depth_samples: Iterable[dict],
                       *, max_pair_ms: float = 40) -> Iterable[dict]:
    """旧 owner 两个列表的一对一最近到帧匹配；无彩色匹配时不复用旧 RGB。"""
    colors, depths = list(rgb_samples), list(depth_samples)
    if any(not _frame_index(x.get('host_arrival_ns')) for x in colors + depths):
        raise ValueError('配对样本缺合法的原主机到帧时间')
    colors.sort(key=lambda x: x['host_arrival_ns'])
    depths.sort(key=lambda x: x['host_arrival_ns'])
    used: set[int] = set()
    for depth in depths:
        candidates = [(abs(color['host_arrival_ns'] - depth['host_arrival_ns']), i)
                      for i, color in enumerate(colors) if i not in used]
        if not candidates:
            yield {'rgb': None, 'depth': depth}
            continue
        delta, index = min(candidates)
        if delta > max_pair_ms * 1_000_000:
            yield {'rgb': None, 'depth': depth}
        else:
            used.add(index)
            yield {'rgb': colors[index], 'depth': depth}


class ProducerAdapter:
    """消费 owner 已取到的帧对；device 模式只在显式授权后调用注入的 provider。"""

    def __init__(self, *, run_id: str, session_id: str, mode: str, profiles: dict,
                 pairs_provider: Callable[[], Iterable[dict]], allow_device: bool = False,
                 max_delivery_lag_ms: float = 300):
        if mode not in ('file', 'device', 'synthetic'):
            raise ValueError('mode 只能是 file、device 或 synthetic')
        if mode == 'device' and not allow_device:
            raise ValueError('device 模式必须显式 allow_device=True')
        if profiles.get('run_id') != run_id or profiles.get('session_id') != session_id:
            raise ValueError('profile 必须属于本轮 run/session')
        self.run_id, self.session_id, self.mode = run_id, session_id, mode
        self.profiles, self.pairs_provider = profiles, pairs_provider
        self.max_delivery_lag_ms = max_delivery_lag_ms
        self.gate = FrameGate()

    def __iter__(self):
        p = self.profiles
        color, depth = p.get('rgb', {}), p.get('depth', {})
        identity_ok = (bool(color.get('device_id')) and bool(depth.get('device_id')) and
                       bool(color.get('identity_kind')) and bool(depth.get('identity_kind')))
        same_device = (identity_ok and
                       color.get('device_id') == depth.get('device_id') and
                       color.get('identity_kind') == depth.get('identity_kind'))
        common_host = (bool(color.get('host_timebase_id')) and
                       color.get('host_timebase_id') == depth.get('host_timebase_id'))
        scale_source = depth.get('scale_provenance')
        allowed_scale = {'file': 'this_capture_manifest', 'device': 'current_profile',
                         'synthetic': 'synthetic'}[self.mode]
        scale = depth.get('depth_scale_m') if scale_source == allowed_scale else None
        calibration = {'batch_id': self.session_id, 'source_run_id': self.run_id,
            'version': _fingerprint({'rgb': color, 'depth': depth, 'cross_pixel': p.get('cross_pixel')}),
            'intrinsics': {'rgb': color.get('intrinsics'), 'depth': depth.get('intrinsics')},
            'depth_scale_m': scale, 'scale_provenance': scale_source or 'missing',
            'depth_to_color_device_report': p.get('depth_to_color_device_report'),
            'depth_to_color_rotation_layout': p.get('depth_to_color_rotation_layout'),
            'cross_pixel': p.get('cross_pixel') or {'status': 'missing',
                'reason': 'same_session_rgb_depth_extrinsic_not_verified'}}
        def profile_view(profile: dict) -> dict:
            view = copy.deepcopy(profile)
            for key in ('intrinsics', 'fps', 'format', 'processing_chain', 'profile_provenance'):
                view.setdefault(key, None)
            return view

        def sample_context(sample: dict) -> dict | None:
            if not sample:
                return None
            return {key: sample.get(key) for key in ('run_id', 'session_id', 'device_id',
                'identity_kind', 'host_timebase_id', 'frame_id', 'timestamp_ms',
                'clock', 'host_arrival_ns')}
        for seq, pair in enumerate(self.pairs_provider()):
            rgb_sample, depth_sample = pair.get('rgb'), pair.get('depth')
            rgb_sample, depth_sample = rgb_sample or {}, depth_sample or {}
            rgb_host, depth_host = rgb_sample.get('host_arrival_ns'), depth_sample.get('host_arrival_ns')
            samples_match = all(sample.get('run_id') == self.run_id and
                sample.get('session_id') == self.session_id and
                sample.get('device_id') == profile.get('device_id') and
                sample.get('identity_kind') == profile.get('identity_kind') and
                sample.get('host_timebase_id') == profile.get('host_timebase_id')
                for sample, profile in ((rgb_sample, color), (depth_sample, depth)) if sample)
            host_pair = bool(not same_device and identity_ok and samples_match and common_host and
                             _frame_index(rgb_host) and _frame_index(depth_host))
            for sample, profile, label in ((rgb_sample, color, 'RGB'), (depth_sample, depth, 'Z16')):
                pixels = sample.get('pixels')
                if pixels is None:
                    continue
                size = profile.get('size_hw') or (profile.get('intrinsics') or {}).get('size_hw')
                if (not isinstance(pixels, np.ndarray) or not size or
                    pixels.shape[:2] != tuple(size) or
                    (label == 'RGB' and (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3)) or
                    (label == 'Z16' and (pixels.dtype != np.uint16 or pixels.ndim != 2))):
                    raise ValueError(label + ' 原始帧类型或尺寸与 profile 不符')
            # 同一 D435i 的文件批次可用原设备 system_time；双设备必须用同一主机到帧时基。
            origin = (f"{color.get('identity_kind')}:{color.get('device_id')}" if same_device and samples_match else
                      color.get('host_timebase_id') if host_pair else None)
            timestamps = {'rgb_ms': rgb_sample.get('timestamp_ms'),
                'depth_ms': depth_sample.get('timestamp_ms'),
                'rgb_clock': rgb_sample.get('clock'), 'depth_clock': depth_sample.get('clock'),
                'pair_basis': 'host_arrival' if host_pair else 'original_clock',
                'rgb_pair_ms': rgb_host / 1e6 if host_pair else None,
                'depth_pair_ms': depth_host / 1e6 if host_pair else None,
                'rgb_host_arrival_ns': rgb_host, 'depth_host_arrival_ns': depth_host}
            oldest = min(rgb_host, depth_host) if host_pair else None
            delivered = time.monotonic_ns()
            source = {'kind': {'file': 'owner_file', 'device': 'dual_live',
                               'synthetic': 'owner_synthetic'}[self.mode],
                'rgb_time_origin': origin, 'depth_time_origin': origin,
                'rgb_device_id': color.get('device_id'), 'depth_device_id': depth.get('device_id'),
                'rgb_identity_kind': color.get('identity_kind'),
                'depth_identity_kind': depth.get('identity_kind'),
                'rgb_frame': rgb_sample.get('frame_id'), 'depth_frame': depth_sample.get('frame_id'),
                'rgb_host_arrival_ns': rgb_host, 'depth_host_arrival_ns': depth_host,
                'receive_timebase_id': color.get('host_timebase_id') if host_pair and self.mode == 'device' else None,
                'delivery_monotonic_ns': delivered,
                'sample_identity_status': 'matched' if samples_match and identity_ok else 'missing_or_mismatch',
                'stream_profiles': {'rgb': profile_view(color), 'depth': profile_view(depth)},
                'observed_sample_context': {'rgb': sample_context(rgb_sample),
                                            'depth': sample_context(depth_sample)},
                'evidence': pair.get('evidence') or self.mode}
            evidence = pair.get('evidence') or {}
            if self.mode == 'file' and isinstance(evidence, dict):
                source.update({key: evidence.get(key) for key in ('sample_id', 'rgb_path', 'depth_path')})
            packet = make_packet(run_id=self.run_id, session_id=self.session_id, sequence=seq,
                rgb_bgr=rgb_sample.get('pixels'), depth_z16=depth_sample.get('pixels'),
                timestamps=timestamps, calibration=calibration, source=source,
                received_monotonic_ns=oldest if self.mode == 'device' else None,
                gate=self.gate)
            if self.mode == 'device' and oldest is not None and \
                    delivered - oldest > self.max_delivery_lag_ms * 1_000_000:
                packet.meta['validity']['temporal'] = False
                packet.meta['validity']['cross_pixel'] = False
                packet.meta['validity']['reasons'].append('delivery_after_max_lag')
            yield packet


def from_scene_capture(folder: str | Path) -> ProducerAdapter:
    """真实 D435i 原始 PNG 文件路径；不调用 SDK、摄像头或焦点函数。"""
    folder = Path(folder)
    manifest = json.loads((folder / 'capture.json').read_text(encoding='utf8'))
    devices = manifest.get('devices') or []
    if len(devices) != 1:
        raise ValueError('文件示例只接受一台 D435i，双设备需显式 profiles')
    serial = devices[0].get('camera_info.serial_number')
    if not serial:
        raise ValueError('采集记录缺设备序列号')
    run_id = folder.name
    session_id = f'{folder.name}:{_fingerprint(manifest)}'
    profiles = {'run_id': run_id, 'session_id': session_id,
        'rgb': {'device_id': serial, 'identity_kind': 'serial',
                'intrinsics': _intrinsics(manifest.get('color')),
                'size_hw': [manifest['color']['height'], manifest['color']['width']],
                'fps': 15, 'format': 'BGR8', 'processing_chain': 'D435i_color_capture_png',
                'profile_provenance': 'capture_windows.py_config_and_this_capture_manifest',
                'host_timebase_id': None},
        'depth': {'device_id': serial, 'identity_kind': 'serial',
                  'intrinsics': _intrinsics(manifest.get('depth')),
                  'size_hw': [manifest['depth']['height'], manifest['depth']['width']],
                  'fps': 15, 'format': 'Z16', 'processing_chain': 'D435i_depth_capture_png',
                  'profile_provenance': 'capture_windows.py_config_and_this_capture_manifest',
                  'host_timebase_id': None, 'depth_scale_m': manifest.get('depth_scale_m'),
                  'scale_provenance': 'this_capture_manifest'},
        'depth_to_color_device_report': manifest.get('depth_to_color'),
        'depth_to_color_rotation_layout': 'realsense_column_major'}

    def pairs():
        for row in manifest['samples']:
            key = row['id']
            yield {'rgb': {'pixels': cv2.imread(str(folder / 'rgb' / f'{key}.png'), cv2.IMREAD_COLOR),
                           'frame_id': row.get('rgb_frame'), 'timestamp_ms': row.get('rgb_timestamp_ms'),
                           'clock': row.get('rgb_clock'), 'host_arrival_ns': None,
                           'run_id': run_id, 'session_id': session_id,
                           'device_id': serial, 'identity_kind': 'serial', 'host_timebase_id': None},
                   'depth': {'pixels': cv2.imread(str(folder / 'depth' / f'{key}.png'), cv2.IMREAD_UNCHANGED),
                             'frame_id': row.get('depth_frame'), 'timestamp_ms': row.get('depth_timestamp_ms'),
                             'clock': row.get('depth_clock'), 'host_arrival_ns': None,
                             'run_id': run_id, 'session_id': session_id,
                             'device_id': serial, 'identity_kind': 'serial', 'host_timebase_id': None},
                   'evidence': {'kind': 'scene_capture_png', 'sample_id': key,
                                'rgb_path': str(folder / 'rgb' / f'{key}.png'),
                                'depth_path': str(folder / 'depth' / f'{key}.png')}}

    return ProducerAdapter(run_id=run_id, session_id=session_id, mode='file',
                           profiles=profiles, pairs_provider=pairs)

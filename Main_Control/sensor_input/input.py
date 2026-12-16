"""同源 RGB、深度与可选 IMU 的单入口；回放不刷新原观察时间。"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import time
import uuid
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np


RECEIVE_TIMEBASE_ID = 'process-monotonic:' + str(uuid.uuid4())


def _finite_number(value, *, nonnegative: bool = True) -> bool:
    return (isinstance(value, numbers.Real) and not isinstance(value, bool) and
            math.isfinite(value) and (not nonnegative or value >= 0))


def _frame_index(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 0


def _json_safe(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, numbers.Real) and not isinstance(value, bool) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _valid_intrinsics(k: dict | None) -> bool:
    try:
        h, w = k['size_hw']
        values = [h, w, k['fx'], k['fy'], k['cx'], k['cy'], *k.get('coeffs', [])]
        return (all(np.isfinite(values)) and h > 0 and w > 0 and k['fx'] > 0 and k['fy'] > 0 and
                0 <= k['cx'] < w and 0 <= k['cy'] < h)
    except (TypeError, KeyError, ValueError):
        return False


def _verified_cross(cross: dict, calibration: dict) -> bool:
    try:
        if cross['status'] != 'verified' or cross['batch_id'] != calibration['batch_id'] or \
                cross['intrinsics_version'] != calibration['version']:
            return False
        r = np.asarray(cross['rotation_row_major'], np.float64).reshape(3, 3)
        t = np.asarray(cross['translation_m'], np.float64)
        lo, hi = cross['valid_depth_m']
        roi = cross['valid_depth_roi_xyxy']
        p95 = cross['reprojection_p95_px']
        vals = [r, t, np.asarray([lo, hi, p95, *roi, calibration['depth_scale_m']])]
        for k in calibration['intrinsics'].values():
            vals.append(np.asarray([k['fx'], k['fy'], k['cx'], k['cy']], np.float64))
            if k['fx'] <= 0 or k['fy'] <= 0:
                return False
        return (all(np.isfinite(v).all() for v in vals) and t.shape == (3,) and
                np.allclose(r.T @ r, np.eye(3), atol=.01) and abs(np.linalg.det(r)-1) < .01 and
                0 < lo < hi and 0 <= p95 <= 3 and calibration['depth_scale_m'] > 0 and
                0 <= roi[0] < roi[2] < calibration['intrinsics']['depth']['size_hw'][1] and
                0 <= roi[1] < roi[3] < calibration['intrinsics']['depth']['size_hw'][0])
    except (KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class FramePacket:
    meta: dict
    rgb_bgr: np.ndarray | None = None
    depth_z16: np.ndarray | None = None

    def spatial_ready(self, *, cross_pixel: bool = False) -> bool:
        v = self.meta['validity']
        return v['temporal'] and v['depth_geometry'] and (not cross_pixel or v['cross_pixel'])

    def depth_to_rgb_pixel(self, u: int, v: int) -> tuple[float, float] | None:
        """只有同批验证外参且深度落在验证范围内才做跨相机投影。"""
        if not self.spatial_ready(cross_pixel=True) or self.depth_z16 is None:
            return None
        if not (0 <= v < self.depth_z16.shape[0] and 0 <= u < self.depth_z16.shape[1]):
            return None
        c = self.meta['calibration']
        roi = c['cross_pixel']['valid_depth_roi_xyxy']
        if not (roi[0] <= u <= roi[2] and roi[1] <= v <= roi[3]):
            return None
        z = int(self.depth_z16[v, u]) * c['depth_scale_m']
        lo, hi = c['cross_pixel']['valid_depth_m']
        if int(self.depth_z16[v, u]) in (0, 65535) or not lo <= z <= hi:
            return None
        d, rgb = c['intrinsics']['depth'], c['intrinsics']['rgb']
        xyz = np.array([(u-d['cx']) / d['fx'] * z, (v-d['cy']) / d['fy'] * z, z])
        xyz = np.asarray(c['cross_pixel']['rotation_row_major']).reshape(3, 3) @ xyz + \
              np.asarray(c['cross_pixel']['translation_m'])
        if xyz[2] <= 0:
            return None
        camera = np.array([[rgb['fx'], 0, rgb['cx']], [0, rgb['fy'], rgb['cy']], [0, 0, 1]])
        pixel, _ = cv2.projectPoints(xyz.reshape(1, 3), np.zeros(3), np.zeros(3),
                                     camera, np.asarray(rgb['coeffs'], np.float64))
        ru, rv = pixel.reshape(2)
        if not (0 <= ru < rgb['size_hw'][1] and 0 <= rv < rgb['size_hw'][0]):
            return None
        return float(ru), float(rv)

    def depth_pixel_to_optical_m(self, u: int, v: int) -> tuple[float, float, float] | None:
        """深度原像素到光学轴：x 右、y 下、z 前；不含安装姿态。"""
        if not self.spatial_ready() or self.depth_z16 is None:
            return None
        if not (0 <= v < self.depth_z16.shape[0] and 0 <= u < self.depth_z16.shape[1]):
            return None
        c = self.meta['calibration']
        k = c['intrinsics']['depth']
        if k is None:
            return None
        if any(abs(x) > 1e-9 for x in k.get('coeffs', [])):
            return None
        raw = int(self.depth_z16[v, u])
        if raw in (0, 65535):
            return None
        z = raw * c['depth_scale_m']
        return ((u-k['cx']) * z / k['fx'], (v-k['cy']) * z / k['fy'], z)


def optical_to_nominal_left_up_forward(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    """仅轴约定变换：x 左、y 上、z 前；世界坐标仍需安装外参。"""
    x, y, z = xyz
    return -x, -y, z


def evaluate_packet(packet: FramePacket, *, now_monotonic_ns: int,
                    timebase_id: str, max_age_ms: float) -> dict:
    """仅实时输入可按接收时钟做时效门；原采集时刻未知则接收时刻是乐观下界。"""
    received = packet.meta.get('received_monotonic_ns')
    same_clock = (bool(timebase_id) and
                  packet.meta['source'].get('receive_timebase_id') == timebase_id)
    numeric_ok = (_frame_index(now_monotonic_ns) and _finite_number(max_age_ms) and
                  (received is None or _frame_index(received)))
    age = ((now_monotonic_ns - received) / 1e6 if numeric_ok and same_clock and
           received is not None else None)
    valid = (packet.meta['source'].get('kind') in ('realsense_live', 'dual_live') and
             packet.meta['validity']['temporal'] and packet.meta['validity']['depth_geometry'] and
             age is not None and 0 <= age <= max_age_ms)
    return {'current': valid, 'age_ms_from_receive': age,
            'age_basis': packet.meta['validity'].get('age_basis'),
            'reason': None if valid else 'not_live_or_clock_mismatch_or_invalid_or_expired'}


class ReplayClock:
    """回放独立时钟；解码耗时不改变源事件，暂停/快进由调用方推进。"""

    def __init__(self, now_ms: Callable[[], float] | None = None):
        self._external = now_ms
        self._virtual_ms = 0.0
        self.epoch = str(uuid.uuid4())
        self._source_anchor: float | None = None
        self._session_id: str | None = None
        self._seen: dict[tuple, float] = {}

    @property
    def now_ms(self) -> float:
        value = float(self._external()) if self._external else self._virtual_ms
        if not _finite_number(value):
            raise ValueError('回放评估时钟无效')
        return value

    def advance(self, delta_ms: float):
        if self._external or not _finite_number(delta_ms):
            raise ValueError('外部时钟自行推进；内部时钟只接受非负增量')
        self._virtual_ms += delta_ms

    def observe(self, packet: FramePacket) -> FramePacket:
        stamps = packet.meta['timestamps']
        basis = 'host_arrival' if stamps.get('pair_basis') == 'host_arrival' else 'depth_source'
        source_ms = stamps.get('depth_pair_ms') if basis == 'host_arrival' else stamps.get('depth_ms')
        if not _finite_number(source_ms):
            raise ValueError('回放帧没有原始深度时间')
        if self._session_id is None:
            self._session_id = packet.meta['session_id']
        elif self._session_id != packet.meta['session_id']:
            raise ValueError('新 session 必须先 seek，以更新回放 epoch 和时间锚点')
        if self._source_anchor is None:
            self._source_anchor = source_ms - self.now_ms
        mapped_ms = source_ms - self._source_anchor
        if not self._external:
            self._virtual_ms = max(self._virtual_ms, mapped_ms)
        key = (packet.meta['session_id'], packet.meta['sequence'], source_ms)
        observed = self._seen.setdefault(key, mapped_ms)
        meta = copy.deepcopy(packet.meta)
        meta['replay_clock'] = {'epoch': self.epoch, 'observed_ms': observed,
                                'evaluation_ms': self.now_ms,
                                'decode_lag_ms': self.now_ms - observed, 'source_basis': basis}
        return FramePacket(meta, packet.rgb_bgr, packet.depth_z16)

    def fresh(self, packet: FramePacket, max_age_ms: float) -> bool:
        info = packet.meta.get('replay_clock') or {}
        return (_finite_number(max_age_ms) and info.get('epoch') == self.epoch and
                packet.meta['validity']['temporal'] and
                _finite_number(info.get('observed_ms')) and
                0 <= self.now_ms - info['observed_ms'] <= max_age_ms)

    def seek(self, source_ms: float):
        if not _finite_number(source_ms):
            raise ValueError('回放跳转源时间无效')
        self.epoch = str(uuid.uuid4())
        self._seen.clear()
        self._session_id = None
        self._source_anchor = source_ms - self.now_ms


class FrameGate:
    """序号、原时间和接收间隔分别检查；新 session 才允许重新起算。"""

    def __init__(self, max_pair_ms: float = 40, max_gap_ms: float = 1000,
                 max_lag_ms: float = 300):
        self.max_pair_ms, self.max_gap_ms, self.max_lag_ms = max_pair_ms, max_gap_ms, max_lag_ms
        self.last: dict[str, tuple[int, float, float | None, str, int | None, int | None, float | None]] = {}

    def check(self, meta: dict) -> dict:
        sid = meta['session_id']
        seq = meta['sequence']
        ts = meta['timestamps']
        source = meta['source']
        reasons = []
        pair_ms = None
        numeric_fields = [seq, ts.get('rgb_ms'), ts.get('depth_ms'),
                          ts.get('rgb_pair_ms'), ts.get('depth_pair_ms'),
                          meta.get('received_monotonic_ns')]
        bad_numeric = (not _frame_index(seq) or
                       any(v is not None and not _finite_number(v) for v in numeric_fields[1:-1]) or
                       (numeric_fields[-1] is not None and not _frame_index(numeric_fields[-1])) or
                       any(source.get(k) is not None and not _frame_index(source[k])
                           for k in ('rgb_frame', 'depth_frame')))
        if bad_numeric:
            meta['pair_error_ms'] = None
            return {'temporal': False, 'reasons': ['invalid_numeric_or_frame_id'],
                    'frame_identity': 'invalid'}
        if not (isinstance(sid, str) and sid and isinstance(meta.get('run_id'), str) and meta['run_id']):
            reasons.append('run_or_session_missing')
        if not (isinstance(source.get('rgb_time_origin'), str) and source['rgb_time_origin']) or \
                source.get('rgb_time_origin') != source.get('depth_time_origin'):
            reasons.append('time_origin_missing_or_mismatch')
        host_basis = ts.get('pair_basis') == 'host_arrival'
        rgb_pair = ts.get('rgb_pair_ms') if host_basis else ts.get('rgb_ms')
        depth_pair = ts.get('depth_pair_ms') if host_basis else ts.get('depth_ms')
        if not host_basis and (not ts.get('rgb_clock') or not ts.get('depth_clock') or
                               ts['rgb_clock'] != ts['depth_clock']):
            reasons.append('time_domain_missing_or_mismatch')
        if rgb_pair is None or depth_pair is None:
            reasons.append('source_timestamp_missing')
        else:
            pair_ms = abs(rgb_pair - depth_pair)
            if pair_ms > self.max_pair_ms:
                reasons.append('pair_too_far')
        source_ms = depth_pair
        received = None if meta['received_monotonic_ns'] is None else meta['received_monotonic_ns'] / 1e6
        last = self.last.get(sid)
        frame_order_ok = True
        identity = ('known' if source.get('rgb_frame') is not None and source.get('depth_frame') is not None
                    else 'unknown')
        if last:
            source_clock = 'host_arrival:' + source['depth_time_origin'] if host_basis and source.get('depth_time_origin') else ts.get('depth_clock')
            if source_clock != last[3]:
                reasons.append('clock_domain_changed_in_session')
            if seq <= last[0] or (source_ms is not None and source_ms <= last[1]):
                reasons.append('duplicate_or_out_of_order')
            if rgb_pair is not None and last[6] is not None and rgb_pair <= last[6]:
                reasons.append('rgb_source_time_duplicate_or_out_of_order')
            for field, old in (('rgb_frame', last[4]), ('depth_frame', last[5])):
                current = source.get(field)
                if old is not None and current is None:
                    reasons.append(field + '_missing_after_known')
                    identity = 'missing_after_known'
                    frame_order_ok = False
                if current is not None and old is not None and current <= old:
                    reasons.append(field + '_duplicate_or_out_of_order')
                    frame_order_ok = False
            if source_ms is not None and source_ms - last[1] > self.max_gap_ms:
                reasons.append('source_gap')
            if received is not None and last[2] is not None:
                if received - last[2] > self.max_gap_ms:
                    reasons.append('receive_gap')
                if source_ms is not None and received - last[2] - (source_ms - last[1]) > self.max_lag_ms:
                    reasons.append('late_arrival')
        # 错帧不续期；下一张独立新帧可恢复。
        source_clock = 'host_arrival:' + source['depth_time_origin'] if host_basis and source.get('depth_time_origin') else ts.get('depth_clock')
        structural_bad = any(r in reasons for r in ('run_or_session_missing', 'time_origin_missing_or_mismatch',
            'time_domain_missing_or_mismatch', 'source_timestamp_missing', 'pair_too_far',
            'duplicate_or_out_of_order', 'rgb_source_time_duplicate_or_out_of_order',
            'clock_domain_changed_in_session')) or not frame_order_ok
        if source_ms is not None and not structural_bad and (last is None or
            (seq > last[0] and source_ms > last[1] and source_clock == last[3])):
            self.last[sid] = (seq, source_ms, received, source_clock,
                              source.get('rgb_frame') if source.get('rgb_frame') is not None else (last[4] if last else None),
                              source.get('depth_frame') if source.get('depth_frame') is not None else (last[5] if last else None),
                              rgb_pair)
        meta['pair_error_ms'] = pair_ms
        return {'temporal': not reasons, 'reasons': reasons, 'frame_identity': identity}


def make_packet(*, run_id: str, session_id: str, sequence: int, rgb_bgr: np.ndarray | None,
                depth_z16: np.ndarray | None, timestamps: dict, calibration: dict,
                source: dict | None = None, imu: list | None = None,
                received_monotonic_ns: int | None = None, gate: FrameGate | None = None) -> FramePacket:
    source = source or {}
    received = (received_monotonic_ns if received_monotonic_ns is not None else
                time.monotonic_ns() if source.get('kind') == 'realsense_live' else None)
    batch = calibration.get('batch_id')
    batch_ok = (isinstance(session_id, str) and bool(session_id) and
                isinstance(run_id, str) and bool(run_id) and batch == session_id and
                calibration.get('source_run_id') == run_id and
                isinstance(calibration.get('version'), str) and bool(calibration['version']))
    intr = calibration.get('intrinsics', {})
    scale = calibration.get('depth_scale_m')
    rgb_ok = (rgb_bgr is not None and _valid_intrinsics(intr.get('rgb')) and
              rgb_bgr.shape[:2] == tuple(intr['rgb']['size_hw']))
    depth_geometry = (batch_ok and depth_z16 is not None and _valid_intrinsics(intr.get('depth')) and
                      depth_z16.shape[:2] == tuple(intr['depth']['size_hw']))
    depth_intr = intr.get('depth') or {}
    depth_ok = bool(depth_z16 is not None and depth_z16.dtype == np.uint16 and
                    np.any((depth_z16 > 0) & (depth_z16 < 65535)) and
                    _finite_number(scale) and scale > 0 and
                    not any(abs(x) > 1e-9 for x in depth_intr.get('coeffs', [])))
    reasons = []
    if not rgb_ok or not depth_geometry:
        reasons.append('image_or_intrinsics_missing_or_shape_mismatch')
    if not depth_ok:
        reasons.append('depth_or_scale_invalid')
    if not batch_ok:
        reasons.append('calibration_batch_or_run_mismatch')
    imu_samples = imu or []
    imu_status = 'missing'
    if imu_samples:
        try:
            for sample in imu_samples:
                xyz = np.asarray(sample['xyz'], np.float64)
                if (xyz.shape != (3,) or not np.isfinite(xyz).all() or
                    not np.isfinite(sample['timestamp_ms']) or not sample.get('clock') or
                    not sample.get('device_serial') or sample.get('unit') not in ('rad/s', 'm/s²')):
                    raise ValueError('invalid motion sample')
            imu_status = 'present'
        except (KeyError, TypeError, ValueError):
            imu_status = 'invalid'
            imu_samples = []
            reasons.append('imu_nonfinite_or_provenance_missing')
    # 外参来自同一批记录仍只是设备报告。必须另有经验证的标定结果和有效范围。
    cross = calibration.get('cross_pixel', {})
    cross_ok = bool(rgb_ok and depth_geometry and calibration.get('source_run_id') == run_id and
                    _verified_cross(cross, calibration))
    if not cross_ok:
        reasons.append('cross_pixel_calibration_unverified')
    meta = {'schema': 'sensor-frame.v1', 'run_id': run_id, 'session_id': session_id,
            'sequence': sequence, 'received_monotonic_ns': received,
            'timestamps': timestamps, 'calibration': calibration, 'source': source,
            'imu': imu_samples, 'imu_status': imu_status,
            'coordinate': {'rgb': 'original_color_pixel', 'depth': 'original_depth_pixel'},
            'validity': {}}
    temporal = (gate or FrameGate()).check(meta)
    reasons = temporal['reasons'] + reasons
    meta['validity'] = {'temporal': temporal['temporal'], 'depth': depth_ok,
                        'depth_geometry': depth_ok and depth_geometry,
                        'cross_pixel': cross_ok and temporal['temporal'],
                        'frame_identity': temporal['frame_identity'],
                        'live_actionable': False,
                        'age_basis': 'oldest_constituent_host_arrival' if source.get('kind') == 'dual_live' else
                                     'receive_monotonic_lower_bound' if source.get('kind') == 'realsense_live' else 'replay_source_time',
                        'reasons': reasons}
    return FramePacket(_json_safe(meta), rgb_bgr, depth_z16)


def _intrinsics(raw: dict | None) -> dict | None:
    if not raw:
        return None
    return {'size_hw': [raw['height'], raw['width']], 'fx': raw['fx'], 'fy': raw['fy'],
            'cx': raw['ppx'], 'cy': raw['ppy'], 'model': raw.get('model'),
            'coeffs': raw.get('coeffs', [])}


class SceneCaptureReplay:
    """按每批自身元数据读取，绝不借用另一批内参或单位。"""

    def __init__(self, folder: str | Path, *, gate: FrameGate | None = None,
                 verified_calibration: str | Path | None = None):
        self.folder = Path(folder)
        self.gate = gate or FrameGate()
        if (self.folder / 'capture.json').exists():
            self.kind = 'capture'
            self.manifest = json.loads((self.folder / 'capture.json').read_text(encoding='utf8'))
        elif (self.folder / 'result.json').exists() and (self.folder / 'samples').is_dir():
            self.kind = 'dynamic'
            self.manifest = json.loads((self.folder / 'result.json').read_text(encoding='utf8'))
        else:
            raise ValueError('不是支持的 Scene_Capture 批次')
        self.run_id = self.folder.name
        self.session_id = f'{self.folder.name}:{_fingerprint(self.manifest)}'
        self.verified = None
        if verified_calibration:
            self.verified = json.loads(Path(verified_calibration).read_text(encoding='utf8'))

    def _attach_verified(self, calibration: dict):
        v = self.verified
        if v and v.get('status') == 'verified' and v.get('batch_id') == calibration['batch_id'] and \
                v.get('intrinsics_version') == calibration['version']:
            calibration['cross_pixel'] = v

    def __iter__(self):
        if self.kind == 'capture':
            yield from self._capture()
        else:
            yield from self._dynamic()

    def _capture(self):
        m = self.manifest
        calibration = {'batch_id': self.session_id,
                       'source_run_id': self.run_id,
                       'version': _fingerprint({k: m.get(k) for k in ('depth', 'color', 'depth_scale_m', 'depth_to_color')}),
                       'intrinsics': {'rgb': _intrinsics(m.get('color')), 'depth': _intrinsics(m.get('depth'))},
                       'depth_scale_m': m.get('depth_scale_m'),
                       'depth_to_color_device_report': m.get('depth_to_color'),
                       'depth_to_color_rotation_layout': 'realsense_column_major',
                       'cross_pixel': {'status': 'unverified', 'reason': 'factory_extrinsic_not_scene_verified'}}
        self._attach_verified(calibration)
        devices = m.get('devices') or []
        device = devices[0].get('camera_info.serial_number') if len(devices) == 1 else None
        streams = m.get('streams') or {}
        rgb_info, depth_info = streams.get('rgb') or {}, streams.get('depth') or {}
        known_serials = {d.get('camera_info.serial_number') for d in devices}
        multi_ok = (len(devices) > 1 and rgb_info.get('device_serial') in known_serials and
                    depth_info.get('device_serial') in known_serials and
                    rgb_info.get('host_timebase_id') and
                    rgb_info.get('host_timebase_id') == depth_info.get('host_timebase_id'))
        rgb_origin = device if device else (rgb_info['host_timebase_id'] if multi_ok else None)
        depth_origin = device if device else (depth_info['host_timebase_id'] if multi_ok else None)
        for seq, row in enumerate(m['samples']):
            key = row['id']
            rgb = cv2.imread(str(self.folder / 'rgb' / f'{key}.png'), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(self.folder / 'depth' / f'{key}.png'), cv2.IMREAD_UNCHANGED)
            host_pair = bool(multi_ok and row.get('rgb_host_arrival_ms') is not None and
                             row.get('depth_host_arrival_ms') is not None)
            yield make_packet(run_id=self.run_id, session_id=self.session_id, sequence=seq,
                rgb_bgr=rgb, depth_z16=depth,
                timestamps={'rgb_ms': row.get('rgb_timestamp_ms'), 'depth_ms': row.get('depth_timestamp_ms'),
                            'rgb_clock': row.get('rgb_clock'), 'depth_clock': row.get('depth_clock'),
                            'pair_basis': 'host_arrival' if host_pair else 'original_clock',
                            'rgb_pair_ms': row.get('rgb_host_arrival_ms') if host_pair else None,
                            'depth_pair_ms': row.get('depth_host_arrival_ms') if host_pair else None},
                calibration=calibration, source={'kind': 'scene_capture', 'sample_id': key,
                    'rgb_time_origin': rgb_origin if device or host_pair else None,
                    'depth_time_origin': depth_origin if device or host_pair else None,
                    'rgb_device_serial': rgb_info.get('device_serial', device),
                    'depth_device_serial': depth_info.get('device_serial', device),
                    'devices': m.get('devices'), 'rgb_frame': row.get('rgb_frame'),
                    'depth_frame': row.get('depth_frame'),
                    'rgb_path': str(self.folder / 'rgb' / f'{key}.png'),
                    'depth_path': str(self.folder / 'depth' / f'{key}.png'),
                    'elapsed_s': row.get('elapsed_s')}, gate=self.gate)

    def _dynamic(self):
        m = self.manifest
        k = m.get('intrinsics')
        # 这批的 depth 是经 rs.align(color) 处理的像素，不是原始深度像素。
        calibration = {'batch_id': self.session_id,
                       'source_run_id': self.run_id,
                       'version': _fingerprint({'intrinsics': k, 'depth_scale': m.get('depth_scale')}),
                       'intrinsics': {'rgb': _intrinsics(k), 'depth': _intrinsics(k)},
                       'depth_scale_m': m.get('depth_scale'),
                       'cross_pixel': {'status': 'unverified', 'reason': 'alignment_provenance_incomplete'}}
        rows = {f"f{r['version']:05d}": r for r in m.get('frames', [])}
        for seq, path in enumerate(sorted((self.folder / 'samples').glob('*.npz'))):
            key = path.stem
            row = rows.get(key, {})
            with np.load(path) as data:
                depth = data['depth'].copy() if 'depth' in data else None
            rgb = cv2.imread(str(path.with_suffix('.jpg')), cv2.IMREAD_COLOR)
            pkt = make_packet(run_id=self.run_id, session_id=self.session_id, sequence=seq,
                rgb_bgr=rgb, depth_z16=depth,
                timestamps={'rgb_ms': row.get('rgb_timestamp_ms'), 'depth_ms': row.get('depth_timestamp_ms'),
                            'rgb_clock': None, 'depth_clock': None}, calibration=calibration,
                source={'kind': 'scene_dynamic', 'sample_id': key,
                        'rgb_time_origin': None, 'depth_time_origin': None,
                        'rgb_path': str(path.with_suffix('.jpg')), 'depth_npz_path': str(path),
                        'depth_alignment': 'color_pixel'}, gate=self.gate)
            pkt.meta['coordinate']['depth'] = 'aligned_color_pixel'
            yield pkt


class RealSenseInput:
    """显式启动时独占一次 D435i；IMU 仅在实际返回 motion frame 时解码。"""

    def __init__(self, *, serial: str | None = None, motion: bool = False, timeout_ms: int = 1000):
        self.serial, self.motion, self.timeout_ms = serial, motion, timeout_ms

    def __iter__(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError('实时入口需要 pyrealsense2，回放不需要') from exc
        pipeline, config = rs.pipeline(), rs.config()
        if self.serial:
            config.enable_device(self.serial)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
        if self.motion:
            config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f)
            config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f)
        lock_path = Path(__file__).with_name('.realsense-live.lock')
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            try:
                owner = int(lock_path.read_text(encoding='ascii').strip())
                os.kill(owner, 0)
                state = 'PID 仍存在，检查占用进程'
            except ProcessLookupError:
                state = 'PID 已不存在，核对后人工清除遗留锁'
            except (ValueError, OSError):
                owner, state = '未知', '锁状态无法确认，核对后人工处理'
            raise RuntimeError(f'RealSense 入口锁存在：{lock_path}，PID={owner}；{state}') from exc
        os.write(lock_fd, str(os.getpid()).encode())
        os.close(lock_fd)
        started = False
        gate, pending_imu = FrameGate(), []
        pending_imu_dropped = 0
        try:
            profile = pipeline.start(config)
            started = True
            run_id, session_id = str(uuid.uuid4()), str(uuid.uuid4())
            device_serial = profile.get_device().get_info(rs.camera_info.serial_number)
            dp = profile.get_stream(rs.stream.depth)
            cp = profile.get_stream(rs.stream.color)
            ext = dp.get_extrinsics_to(cp)
            raw = lambda p: p.as_video_stream_profile().get_intrinsics()
            def intr(p):
                x = raw(p)
                return {'size_hw': [x.height, x.width], 'fx': x.fx, 'fy': x.fy,
                        'cx': x.ppx, 'cy': x.ppy, 'model': str(x.model), 'coeffs': list(x.coeffs)}
            calibration = {'batch_id': session_id, 'source_run_id': run_id,
                           'intrinsics': {'rgb': intr(cp), 'depth': intr(dp)},
                           'depth_scale_m': profile.get_device().first_depth_sensor().get_depth_scale(),
                           'depth_to_color_device_report': {'rotation': list(ext.rotation),
                                                            'translation': list(ext.translation)},
                           'depth_to_color_rotation_layout': 'realsense_column_major',
                           'cross_pixel': {'status': 'unverified', 'reason': 'factory_extrinsic_not_scene_verified'}}
            calibration['version'] = _fingerprint(calibration)
            seq = 0
            last_complete_ns = time.monotonic_ns()
            while True:
                try:
                    frames = pipeline.wait_for_frames(self.timeout_ms)
                except RuntimeError as exc:
                    # 断流不能将先前帧再次输出为新帧。
                    raise TimeoutError('RealSense 输入断流') from exc
                for frame in frames:
                    if frame.is_motion_frame():
                        motion = frame.as_motion_frame().get_motion_data()
                        stream = str(frame.get_profile().stream_type())
                        pending_imu.append({'stream': stream,
                            'xyz': [motion.x, motion.y, motion.z], 'timestamp_ms': frame.get_timestamp(),
                            'clock': str(frame.get_frame_timestamp_domain()),
                            'frame': frame.get_frame_number(), 'device_serial': device_serial,
                            'coordinate': 'device_motion_axes_not_camera_aligned',
                            'unit': 'rad/s' if 'gyro' in stream else 'm/s²',
                            'rgb_synchronized': False})
                        if len(pending_imu) > 512:
                            pending_imu.pop(0)
                            pending_imu_dropped += 1
                depth, rgb = frames.get_depth_frame(), frames.get_color_frame()
                if not depth or not rgb:
                    if time.monotonic_ns() - last_complete_ns > self.timeout_ms * 1_000_000:
                        raise TimeoutError('RGB-D 断流；仅有运动样本不能维持视觉有效性')
                    continue
                last_complete_ns = time.monotonic_ns()
                pkt = make_packet(run_id=run_id, session_id=session_id, sequence=seq,
                    rgb_bgr=np.asanyarray(rgb.get_data()).copy(),
                    depth_z16=np.asanyarray(depth.get_data()).copy(),
                    timestamps={'rgb_ms': rgb.get_timestamp(), 'depth_ms': depth.get_timestamp(),
                                'rgb_clock': str(rgb.get_frame_timestamp_domain()),
                                'depth_clock': str(depth.get_frame_timestamp_domain())},
                    calibration=calibration,
                    source={'kind': 'realsense_live', 'rgb_frame': rgb.get_frame_number(),
                            'rgb_time_origin': device_serial, 'depth_time_origin': device_serial,
                            'receive_timebase_id': RECEIVE_TIMEBASE_ID,
                            'depth_frame': depth.get_frame_number(),
                            'imu_buffer_dropped': pending_imu_dropped}, imu=pending_imu, gate=gate)
                pending_imu = []
                pending_imu_dropped = 0
                seq += 1
                yield pkt
        finally:
            try:
                if started:
                    pipeline.stop()
            finally:
                lock_path.unlink(missing_ok=True)


class DoorDepthReplay:
    """盒端双机并采的稀疏 Z16 样本；合成 pair.jpg 不能冒充原始 RGB。"""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / 'result.json').read_text(encoding='utf8'))
        self.session_id = f'{self.folder.name}:{_fingerprint(self.manifest)}'
        self.gate = FrameGate()

    def __iter__(self):
        rows = {r['index']: r for r in self.manifest['pairs']}
        for seq, path in enumerate(sorted(self.folder.glob('depth-*.png'))):
            index = int(path.stem.split('-')[-1])
            row = rows[index]
            depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            # 仅保留真实字段。scale 来自先前 scale.json，非本轮实时查询。
            calibration = {'batch_id': self.session_id, 'source_run_id': self.folder.name,
                'version': 'door_depth_reference_scale',
                'intrinsics': {'rgb': None, 'depth': None},
                'depth_scale_m': self.manifest['summary']['scale_m'],
                'scale_provenance': 'earlier_d435i_scale_json',
                'cross_pixel': {'status': 'missing', 'reason': 'SC0874_to_D435i_extrinsic_missing'}}
            yield make_packet(run_id=self.folder.name, session_id=self.session_id, sequence=seq,
                rgb_bgr=None, depth_z16=depth,
                timestamps={'rgb_ms': None, 'depth_ms': row['t'] * 1000,
                    'rgb_clock': None, 'depth_clock': 'host_monotonic'}, calibration=calibration,
                source={'kind': 'door_depth_sample', 'depth_index': index,
                        'rgb_time_origin': None, 'depth_time_origin': 'd435i_host_capture',
                        'nearest_arrival_gap_ms': row['arrival_gap_ms'],
                        'depth_path': str(path),
                        'pair_visualization_jpg': str(self.folder / f'pair-{index:03d}.jpg'),
                        'rgb_raw_available': False}, gate=self.gate)


class SharedInput:
    """只迭代一次源；同一 FramePacket 对象交给所有同步消费者。"""

    def __init__(self, source: Iterable[FramePacket]):
        self.source = source
        self.consumers: list[Callable[[FramePacket], None]] = []
        self.status_consumers: list[Callable[[dict], None]] = []

    def subscribe(self, consumer: Callable[[FramePacket], None]):
        self.consumers.append(consumer)

    def subscribe_status(self, consumer: Callable[[dict], None]):
        self.status_consumers.append(consumer)

    def run(self):
        iterator = iter(self.source)
        try:
            for packet in iterator:
                for consumer in tuple(self.consumers):
                    # 每个消费者独立快照，禁止修改同源数组污染其他模块。
                    rgb = None if packet.rgb_bgr is None else packet.rgb_bgr.copy()
                    depth = None if packet.depth_z16 is None else packet.depth_z16.copy()
                    if rgb is not None:
                        rgb.setflags(write=False)
                    if depth is not None:
                        depth.setflags(write=False)
                    consumer(FramePacket(copy.deepcopy(packet.meta), rgb, depth))
            status = {'state': 'eof', 'last_frame_reused': False}
        except Exception as exc:
            status = {'state': 'error', 'reason': type(exc).__name__, 'last_frame_reused': False}
            for consumer in self.status_consumers:
                consumer(status)
            raise
        finally:
            if hasattr(iterator, 'close'):
                iterator.close()
        for consumer in self.status_consumers:
            consumer(status)
        return status


class RecordWriter:
    """按帧原样保存图像与 JSONL；缺帧也记录元数据。"""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.stream = (self.folder / 'frames.ndjson').open('w', encoding='utf8')
        self.count = 0

    def write(self, packet: FramePacket):
        key = f'{self.count:06d}'
        files = {}
        if packet.rgb_bgr is not None:
            path = self.folder / f'{key}.rgb.png'
            if not cv2.imwrite(str(path), packet.rgb_bgr):
                raise IOError('RGB 写入失败')
            files['rgb'] = {'name': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            'shape': list(packet.rgb_bgr.shape), 'dtype': str(packet.rgb_bgr.dtype)}
        if packet.depth_z16 is not None:
            path = self.folder / f'{key}.depth.png'
            if not cv2.imwrite(str(path), packet.depth_z16):
                raise IOError('深度写入失败')
            files['depth'] = {'name': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'shape': list(packet.depth_z16.shape), 'dtype': str(packet.depth_z16.dtype)}
        encoded_meta = json.dumps(packet.meta, ensure_ascii=False, sort_keys=True,
                                  allow_nan=False).encode('utf8')
        self.stream.write(json.dumps({'record_index': self.count, 'meta': packet.meta,
                                      'meta_sha256': hashlib.sha256(encoded_meta).hexdigest(),
                                      'files': files}, ensure_ascii=False, allow_nan=False) + '\n')
        self.stream.flush()
        self.count += 1

    def close(self):
        self.stream.close()


class RecordedReplay:
    """读取标准记录；接收时间与有效性原样保留。"""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def __iter__(self):
        gate = FrameGate()
        with (self.folder / 'frames.ndjson').open(encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                meta = row['meta']
                encoded_meta = json.dumps(meta, ensure_ascii=False, sort_keys=True,
                                          allow_nan=False).encode('utf8')
                if hashlib.sha256(encoded_meta).hexdigest() != row.get('meta_sha256'):
                    raise IOError('记录元数据校验失败')
                images = {}
                for stream_name, info in row['files'].items():
                    path = self.folder / info['name']
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
                        raise IOError(f'记录文件缺失或校验失败：{path.name}')
                    image = cv2.imread(str(path), cv2.IMREAD_COLOR if stream_name == 'rgb' else cv2.IMREAD_UNCHANGED)
                    if image is None:
                        raise IOError(f'记录图像损坏：{path.name}')
                    if list(image.shape) != info.get('shape') or str(image.dtype) != info.get('dtype'):
                        raise IOError(f'记录图像类型或尺寸与保存值不符：{path.name}')
                    images[stream_name] = image
                rgb, depth = images.get('rgb'), images.get('depth')
                if meta['validity'].get('depth') and depth is None:
                    raise IOError('记录声明深度有效但缺原图')
                if meta['validity'].get('cross_pixel') and rgb is None:
                    raise IOError('记录声明跨像素有效但缺 RGB 原图')
                intr = meta['calibration']['intrinsics']
                if rgb is not None and intr.get('rgb') and rgb.shape[:2] != tuple(intr['rgb']['size_hw']):
                    raise IOError('记录 RGB 尺寸与元数据不符')
                if depth is not None and (depth.dtype != np.uint16 or
                                          (intr.get('depth') and depth.shape[:2] != tuple(intr['depth']['size_hw']))):
                    raise IOError('记录深度类型或尺寸与元数据不符')
                meta = copy.deepcopy(meta)
                original_source = meta.get('source') or {}
                meta['source'] = {**original_source, 'kind': 'recorded_replay',
                                  'original_kind': original_source.get('kind'),
                                  'record_rgb_path': str(self.folder / row['files']['rgb']['name']) if rgb is not None else None,
                                  'record_depth_path': str(self.folder / row['files']['depth']['name']) if depth is not None else None}
                temporal = gate.check(meta)
                meta['validity']['temporal'] = bool(meta['validity']['temporal'] and temporal['temporal'])
                meta['validity']['frame_identity'] = temporal['frame_identity']
                if not meta['validity']['temporal']:
                    meta['validity']['cross_pixel'] = False
                meta['validity']['reasons'] = list(dict.fromkeys(meta['validity'].get('reasons', []) + temporal['reasons']))
                meta['validity']['live_actionable'] = False
                yield FramePacket(meta, rgb, depth)

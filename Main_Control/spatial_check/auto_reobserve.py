"""运行中深度 AE ROI 的一次性画质补测；不生成通行证据。"""

import time

import numpy as np


AGE_NS = 500_000_000
# 640×480 深度流的试验配置；不是实测标定值或正式设备配置。
EXPERIMENTAL_FOCUS_ROI = (200, 180, 440, 460)
EXPERIMENTAL_REQUIRED_ROIS = {
    'channel_middle': (280, 80, 368, 310),
    'lower_floor': (80, 310, 560, 420),
}


def _tuple_roi(region):
    return tuple(int(getattr(region, name)) for name in ('min_x', 'min_y', 'max_x', 'max_y'))


def _region(rs, values):
    region = rs.region_of_interest()
    for name, value in zip(('min_x', 'min_y', 'max_x', 'max_y'), values):
        setattr(region, name, int(value))
    return region


def _quality(depth, rois, scale_m):
    if depth.ndim != 2:
        raise ValueError('深度帧必须为二维数组')
    result = {}
    height, width = depth.shape
    for name, (x0, y0, x1, y1) in rois.items():
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f'{name} ROI 越界')
        patch = depth[y0:y1, x0:x1]
        valid = ((patch > 0) & (patch != 65535)
                 & (patch.astype(np.float64) * scale_m >= .1)
                 & (patch.astype(np.float64) * scale_m < 8))
        result[name] = float(valid.mean())
    return result


class AutoReobserveSession:
    """由已有采集循环逐帧驱动；start/feed/pause/end 均不自行取流。"""

    def __init__(self, sensor, rs, required_rois=None, scale_m=.001,
                 focus_roi=EXPERIMENTAL_FOCUS_ROI, baseline_frames=15,
                 warmup_frames=30, sample_frames=15, improvement=.01,
                 request_id=None, source_ref=None, max_gap_ns=500_000_000):
        self.sensor = sensor
        self.rs = rs
        self.roi_sensor = sensor.as_roi_sensor()
        self.required_rois = dict(required_rois or EXPERIMENTAL_REQUIRED_ROIS)
        self.scale_m = float(scale_m)
        self.focus_roi = tuple(focus_roi)
        self.baseline_frames = int(baseline_frames)
        self.warmup_frames = int(warmup_frames)
        self.sample_frames = int(sample_frames)
        self.improvement = float(improvement)
        self.request_id = request_id
        self.source_ref = source_ref
        self.max_gap_ns = int(max_gap_ns)
        if (not self.required_rois or self.scale_m <= 0 or min(
                self.baseline_frames, self.warmup_frames, self.sample_frames) < 1):
            raise ValueError('补测参数无效')
        self.state = 'idle'
        self.original_roi = None
        self.original_ae = None
        self.mutated = False
        self.before = []
        self.after = []
        self.frames = {'before': [], 'after': []}
        self.last_source_id = None
        self.seen_source_ids = set()
        self.last_observed_ns = None
        self.last_source_sequence = None
        self.result = None

    def _read(self):
        option = self.rs.option.enable_auto_exposure
        if not self.sensor.supports(option):
            raise RuntimeError('深度传感器不支持 AE 状态读回')
        return _tuple_roi(self.roi_sensor.get_region_of_interest()), float(self.sensor.get_option(option))

    def _set_roi_and_ae(self, roi, ae):
        """ROI 写入可能改变 AE；逐项设置并复读两项。"""
        self.mutated = True
        self.roi_sensor.set_region_of_interest(_region(self.rs, roi))
        self.sensor.set_option(self.rs.option.enable_auto_exposure, ae)
        actual_roi, actual_ae = self._read()
        if actual_roi != tuple(roi) or abs(actual_ae - ae) > .01:
            raise RuntimeError(f'ROI/AE 写后复读不符: {actual_roi}, {actual_ae}')

    def _restore(self):
        """即使某一项失败，也继续尝试另一项，最后逐项复读。"""
        errors = []
        if self.original_roi is None:
            return {'ok': True, 'errors': [], 'roi': None, 'ae': None}
        if self.mutated:
            try:
                self.roi_sensor.set_region_of_interest(_region(self.rs, self.original_roi))
            except Exception as exc:
                errors.append('恢复 ROI: ' + str(exc))
            try:
                self.sensor.set_option(self.rs.option.enable_auto_exposure, self.original_ae)
            except Exception as exc:
                errors.append('恢复 AE: ' + str(exc))
        roi = ae = None
        try:
            roi, ae = self._read()
            if roi != self.original_roi:
                errors.append(f'ROI 复读不符: {roi} != {self.original_roi}')
            if abs(ae - self.original_ae) > .01:
                errors.append(f'AE 复读不符: {ae} != {self.original_ae}')
        except Exception as exc:
            errors.append('恢复复读: ' + str(exc))
        if not errors:
            self.mutated = False
        return {'ok': not errors, 'errors': errors, 'roi': roi, 'ae': ae}

    def start(self):
        if self.state != 'idle':
            raise RuntimeError('该补测会话只能启动一次')
        self.original_roi, self.original_ae = self._read()
        if self.original_ae < .5 or self.original_roi == self.focus_roi:
            self.state = 'unsupported'
            return {'status': 'unsupported', 'attemptResult': 'unsupported',
                    'requestId': self.request_id,
                    'sourceRef': self.source_ref,
                    'reason': ('AE 原来关闭' if self.original_ae < .5 else '目标 ROI 与原 ROI 相同'),
                    'original_roi': self.original_roi, 'original_ae': self.original_ae}
        self.state = 'baseline'
        return {'status': 'started', 'requestId': self.request_id,
                'sourceRef': self.source_ref, 'original_roi': self.original_roi,
                'original_ae': self.original_ae, 'focus_roi': self.focus_roi,
                'focus_roi_status': 'experimental'}

    @staticmethod
    def _summary(samples):
        return {name: sum(row[name] for row in samples) / len(samples)
                for name in samples[0]}

    def feed(self, depth_raw, *, source_frame_id, observed_ns, now_ns=None,
             source_sequence=None):
        """仅接纳当前、不同源帧；返回事件不含 positive 通行结论。"""
        if self.state not in ('baseline', 'warmup', 'sampling'):
            return None
        now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        observed_ns = int(observed_ns)
        if (source_frame_id is None or source_frame_id in self.seen_source_ids
                or not 0 <= now_ns - observed_ns < AGE_NS):
            return None
        if self.last_observed_ns is not None and (
                observed_ns <= self.last_observed_ns
                or observed_ns - self.last_observed_ns > self.max_gap_ns
                or source_sequence is not None and self.last_source_sequence is not None
                and int(source_sequence) <= self.last_source_sequence):
            return self.abort('源帧时间断档或序号回退')
        self.last_source_id = source_frame_id
        self.seen_source_ids.add(source_frame_id)
        self.last_observed_ns = observed_ns
        if source_sequence is not None:
            self.last_source_sequence = int(source_sequence)
        try:
            if self.state == 'warmup':
                self.warmup_remaining -= 1
                if self.warmup_remaining == 0:
                    self.state = 'sampling'
                return None
            values = _quality(np.asarray(depth_raw), self.required_rois, self.scale_m)
            if self.state == 'baseline':
                self.before.append(values)
                self.frames['before'].append({'source_frame_id': source_frame_id,
                                              'observed_ns': observed_ns})
                if len(self.before) == self.baseline_frames:
                    self._set_roi_and_ae(self.focus_roi, self.original_ae)
                    self.warmup_remaining = self.warmup_frames
                    self.state = 'warmup'
                    return {'status': 'focus_applied', 'requestId': self.request_id,
                            'sourceRef': self.source_ref, 'frame_count': len(self.before),
                            'sourceFrameId': source_frame_id,
                            'observedNs': observed_ns, 'nowNs': now_ns}
                return None
            self.after.append(values)
            self.frames['after'].append({'source_frame_id': source_frame_id,
                                         'observed_ns': observed_ns})
            if len(self.after) < self.sample_frames:
                return None
            before, after = self._summary(self.before), self._summary(self.after)
            changes = {name: after[name] - before[name] for name in before}
            accept = all(delta >= 0 for delta in changes.values()) and any(
                delta >= self.improvement for delta in changes.values())
            self.state = 'accepted' if accept else 'rejected'
            self.result = {'status': 'quality_improved' if accept else 'request_reobserve',
                           'attemptResult': 'accepted' if accept else 'reverted',
                           'requestId': self.request_id, 'sourceRef': self.source_ref,
                           'sourceFrameId': source_frame_id,
                           'observedNs': observed_ns, 'nowNs': now_ns,
                           'before_valid_fraction': before, 'after_valid_fraction': after,
                           'changes': changes, 'capture_only': True,
                           'source_frames': self.frames.copy()}
            if not accept:
                self.result['restoration'] = self._restore()
                if not self.result['restoration']['ok']:
                    self.state = 'restore_failed'
            return self.result
        except Exception as exc:
            self.state = 'failed'
            self.result = {'status': 'request_reobserve', 'attemptResult': 'failed',
                           'error': str(exc),
                           'requestId': self.request_id, 'sourceRef': self.source_ref,
                           'sourceFrameId': source_frame_id,
                           'observedNs': observed_ns, 'nowNs': now_ns,
                           'capture_only': True, 'restoration': self._restore()}
            if not self.result['restoration']['ok']:
                self.state = 'restore_failed'
            return self.result

    def end(self):
        restoration = self._restore()
        self.state = 'ended' if restoration['ok'] else 'restore_failed'
        return {'status': self.state, 'requestId': self.request_id,
                'sourceRef': self.source_ref, 'restoration': restoration}

    def pause(self):
        return self.end()

    def abort(self, reason='视角或任务改变', now_ns=None):
        """上层检测到转头、视角变化或断流时立即撤销本轮对照。"""
        restoration = self._restore()
        self.state = 'aborted' if restoration['ok'] else 'restore_failed'
        self.result = {'status': 'request_reobserve', 'attemptResult': 'aborted',
                       'requestId': self.request_id,
                       'sourceRef': self.source_ref, 'reason': reason,
                       'sourceFrameId': self.last_source_id,
                       'observedNs': self.last_observed_ns,
                       'nowNs': time.monotonic_ns() if now_ns is None else int(now_ns),
                       'capture_only': True, 'restoration': restoration}
        return self.result

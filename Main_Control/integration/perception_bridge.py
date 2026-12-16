"""把同源RGB帧送现有预测器和ObjectFeed；二维观测不推算距离或通路。"""

import hashlib
from pathlib import Path
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Moxing/perception_lab/app'))
from object_feed_v1 import ObjectFeed  # noqa: E402
from input import RECEIVE_TIMEBASE_ID  # noqa: E402


class PerceptionBridge:
    def __init__(self, predictor, to_candidates, *, max_age_ms=300, clock_ns=time.monotonic_ns,
                 live_timebase_id=RECEIVE_TIMEBASE_ID):
        self.predictor = predictor
        self.to_candidates = to_candidates
        self.clock_ns = clock_ns
        self.feed = ObjectFeed(max_age_ms=max_age_ms, clock_ns=clock_ns)
        self.max_age_ms = max_age_ms
        self.live_timebase_id = live_timebase_id
        self.run_id = None
        self.session_id = None
        self.first_rgb_ms = None
        self.replay_epoch = None

    def _end(self, reason):
        if self.run_id is not None:
            self.feed.finish(self.run_id, 'stopped' if reason == 'source_eof' else 'error', reason)
        self.run_id = None
        self.session_id = None
        self.first_rgb_ms = None
        self.replay_epoch = None

    def status(self, reason):
        self._end(reason)
        return {'schema': 'object-observations.v1', 'available': False,
                'state': 'stopped' if reason == 'source_eof' else 'error',
                'reason': reason, 'candidate_count': None, 'candidates': None}

    def process(self, packet, display_frame_id, task_id):
        meta = packet.meta
        source, stamps = meta['source'], meta['timestamps']
        rgb_number = source.get('rgb_frame')
        rgb_ms = stamps.get('rgb_ms')
        rgb_clock = stamps.get('rgb_clock')
        image = packet.rgb_bgr
        if (not isinstance(display_frame_id, str) or not display_frame_id
                or type(rgb_number) is not int or rgb_number < 0
                or not isinstance(rgb_ms, (int, float)) or not np.isfinite(rgb_ms)
                or not isinstance(rgb_clock, str) or not rgb_clock
                or not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3):
            return self.status('rgb_frame_or_source_invalid'), None
        original_path = source.get('rgb_path')
        if original_path:
            path = Path(original_path)
            original = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
            if original is None or not np.array_equal(original, image):
                return self.status('rgb_original_file_mismatch'), None
            image_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            image_sha = hashlib.sha256(image.tobytes()).hexdigest()
        if self.session_id is not None and self.session_id != meta['session_id']:
            return self.status('source_session_changed'), None
        if self.session_id is None:
            self.session_id = meta['session_id']
            self.first_rgb_ms = rgb_ms
        now_ns = self.clock_ns()
        origin_kind = source.get('kind')
        if origin_kind in ('realsense_live', 'dual_live'):
            if source.get('receive_timebase_id') != self.live_timebase_id:
                return self.status('live_rgb_timebase_unverified'), None
            received_ns = (source.get('rgb_host_arrival_ns') if origin_kind == 'dual_live'
                           else meta.get('received_monotonic_ns'))
            if type(received_ns) is not int:
                return self.status('live_rgb_arrival_missing'), None
        else:
            mapped = meta.get('replay_clock') or {}
            if not mapped.get('epoch') or not isinstance(mapped.get('observed_ms'), (int, float)):
                return self.status('replay_rgb_timebase_missing'), None
            if self.replay_epoch is not None and mapped['epoch'] != self.replay_epoch:
                return self.status('replay_epoch_changed'), None
            self.replay_epoch = mapped['epoch']
            depth_ms = stamps.get('depth_ms')
            if (mapped.get('source_basis') == 'rgb_source'
                    and mapped.get('source_frame_id') == display_frame_id
                    and mapped.get('original_rgb_timestamp_ms') == rgb_ms
                    and mapped.get('source_clock') == rgb_clock):
                received_ns = round(mapped['observed_ms'] * 1_000_000)
            elif (isinstance(depth_ms, (int, float)) and np.isfinite(depth_ms)
                  and stamps.get('depth_clock') == rgb_clock):
                received_ns = round((mapped['observed_ms'] + rgb_ms - depth_ms) * 1_000_000)
            else:
                return self.status('replay_rgb_time_mapping_missing'), None
        if received_ns < 0 or received_ns > now_ns:
            return self.status('rgb_arrival_clock_invalid'), None
        age_before_ms = (now_ns - received_ns) / 1e6
        if age_before_ms >= self.max_age_ms:
            return {'schema': 'object-observations.v1', 'available': False,
                    'state': 'stale', 'reason': 'original_rgb_age_exceeded_before_model',
                    'age_ms': age_before_ms, 'candidate_count': None, 'candidates': None}, None
        if self.run_id is None:
            self.run_id = f"{meta['run_id']}:{self.session_id}:objects"
            self.feed.begin_run(self.run_id)
        source_pts_s = (rgb_ms - self.first_rgb_ms) / 1000
        if source_pts_s < 0:
            return self.status('rgb_source_time_reordered'), None
        try:
            model_started = time.perf_counter()
            predicted = self.predictor(image)[0]
            model_ms = (time.perf_counter() - model_started) * 1000
            candidates = self.to_candidates(predicted, image.shape[:2])
            selection = {'source_capture': meta['run_id'], 'source_session': meta['session_id'],
                         'display_frame_id': display_frame_id, 'rgb_frame_number': rgb_number,
                         'original_rgb_timestamp_ms': rgb_ms, 'original_rgb_clock': rgb_clock,
                         'source_pts_mapping': 'seconds_since_first_rgb_timestamp_of_this_replay',
                         'original_image_sha256': image_sha,
                         'original_received_ns': received_ns,
                         'receive_timebase_id': (self.live_timebase_id if origin_kind in
                                                 ('realsense_live', 'dual_live') else self.replay_epoch),
                         'cross_pixel_verified': meta['validity'].get('cross_pixel') is True}
            self.feed.publish(self.run_id, rgb_number, source_pts_s, image.shape[:2],
                              received_ns, candidates, selection=selection)
        except Exception:
            self.status('predict_or_publish_failed')
            raise
        view = self.feed.read()
        if not view.available or view.frame is None:
            return {'schema': 'object-observations.v1', 'available': False,
                    'state': view.state, 'reason': view.reason,
                    'age_ms': view.age_ms, 'candidate_count': None,
                    'candidates': None, 'selection': selection,
                    'model_ms': round(model_ms, 3)}, None
        frame = view.frame
        if (frame.frame_id != rgb_number or frame.run_id != self.run_id
                or frame.selection['display_frame_id'] != display_frame_id):
            return self.status('object_feed_source_mismatch'), None
        items = []
        height, width = image.shape[:2]
        track_namespace = hashlib.sha256(self.run_id.encode('utf-8')).hexdigest()[:12]
        for candidate in frame.candidates:
            x1, y1, x2, y2 = candidate['xyxy']
            items.append({'id': f"object-{track_namespace}-{candidate['track_id']}",
                          'label': candidate['name'], 'kind': 'obstacle',
                          'box': [x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height],
                          'boxPixels': [x1, y1, x2, y2],
                          'contoursPixels': [[list(point) for point in ring]
                                             for ring in candidate['contours']],
                          'classId': candidate['class_id'], 'confidence': candidate['confidence'],
                          'geometryStatus': candidate['geometry_status'],
                          'classStatus': candidate['class_status'],
                          'trackStatus': candidate['confirmation'],
                          'association': candidate['association'],
                          'observations': candidate['observations']})
        remaining = max(0, self.max_age_ms - view.age_ms)
        display = {'taskId': task_id, 'frameId': display_frame_id, 'objects': items,
                   'severity': 'uncertain' if items else 'info',
                   'summary': f'当前原RGB帧物体候选{len(items)}个；通路仍需独立空间检查',
                   'evidence': [f'原RGB设备帧{rgb_number}，{rgb_clock} {rgb_ms:.3f}毫秒',
                                'ObjectFeed来源PTS为本批首帧映射秒，不等于设备时间域'],
                   'sourceRemainingMs': remaining, 'sourceSchema': 'object-observations.v1',
                   'sourceRunId': self.run_id, 'sourceFrameNumber': rgb_number,
                   'sourcePtsS': source_pts_s, 'sourceHash': image_sha}
        report = {'schema': 'object-observations.v1', 'available': True,
                  'state': view.state, 'reason': view.reason, 'age_ms': view.age_ms,
                  'candidate_count': len(items), 'candidates': [dict(x) for x in frame.candidates],
                  'selection': selection, 'source_pts_s': source_pts_s,
                  'frame_id': display_frame_id, 'rgb_frame_number': rgb_number,
                  'original_rgb_timestamp_ms': rgb_ms, 'original_rgb_clock': rgb_clock,
                  'original_image_sha256': image_sha}
        report['model_ms'] = round(model_ms, 3)
        return report, display

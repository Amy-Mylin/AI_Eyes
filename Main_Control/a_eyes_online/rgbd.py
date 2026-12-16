"""同一份盒端彩深采集同时供看景和本地阻挡查询使用。"""
from queue import Empty
from collections import deque
import time
import uuid

import cv2

from camera_source import CameraSource
from front_surface import FrontSurface


class RgbdCamera:
    def __init__(self, source=None):
        self.source = source if source is not None else CameraSource()
        self.surface = FrontSurface()
        self.session = uuid.uuid4().hex[:12]
        self.fact = self.latest = None
        self.pairs = deque(maxlen=3)

    def start(self):
        self.source.start()

    def close(self):
        self.source.close()
        self.surface.clear()
        self.fact = self.latest = None
        self.pairs.clear()

    def _refresh(self):
        if self.source.error:
            self.surface.clear()
            self.fact = self.latest = None
            self.pairs.clear()
            return
        try:
            frame = self.source.frames.get_nowait()
        except Empty:
            return
        stamp = frame['observed_ns']
        now = time.monotonic_ns()
        self.fact = self.surface.observe(
            frame['raw'], self.source.scale, session=self.session, epoch=1,
            seq=frame['depth_frame'], sdk_frame=frame['depth_frame'],
            observed_ns=stamp, now_ns=now)
        if 'validFraction' in self.fact:
            if self.pairs and stamp - self.pairs[-1]['observed_ns'] >= 500_000_000:
                self.pairs.clear()
            self.pairs.append(frame)
        else:
            self.pairs.clear()
        if not 0 <= now - stamp < 800_000_000:
            return
        observed = stamp / 1_000_000_000
        # 深度每帧判断，预览的 JPEG 保留原先约 5 帧/秒。
        if self.latest is None or observed - self.latest[0] >= .18:
            bgr = cv2.cvtColor(frame['rgb'], cv2.COLOR_RGB2BGR)
            ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
            self.latest = (observed, jpeg.tobytes()) if ok else None

    def frame(self):
        self._refresh()
        if not self.source.error and self.latest and time.monotonic() - self.latest[0] < .8:
            return self.latest
        return None

    def target_frames(self):
        self._refresh()
        if self.source.error or not self.pairs:
            return None
        now = time.monotonic_ns()
        if not 0 <= now - self.pairs[-1]['observed_ns'] < 500_000_000:
            return None
        return self.session, tuple(self.pairs), self.source.calibration

    def obstruction(self):
        self._refresh()
        if self.source.error:
            return dict(status='unknown', reason=self.source.error)
        if not self.fact:
            return dict(status='unknown', reason='等待有效深度')
        fact = self.fact
        observed, limit = fact['observedNs'], fact['deadlineNs']
        now = time.monotonic_ns()
        result = dict(status=fact['status'], reason=fact['reason'],
                      source_ref=fact['sourceRef'], depth_seq=fact['sdkFrame'],
                      observed_ns=observed, valid_until_ns=limit,
                      valid_fraction=fact.get('validFraction'), geometry=fact.get('geometry'))
        if observed is None or limit is None or not observed <= now < limit:
            result.update(status='unknown', reason='深度已过期或时间无效')
        elif fact['status'] == 'clear' and not fact['clearConfirmed']:
            result.update(status='unknown', reason='远处背景证据不足')
        return result

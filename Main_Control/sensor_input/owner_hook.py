"""现行 dual_rgb_depth_check.py 的两处原始取帧边界调用点；导入不会访问硬件。"""
from __future__ import annotations

import threading
from collections import deque

import numpy as np

try:
    from .input import SharedInput, _frame_index
    from .producer import ProducerAdapter
except ImportError:
    from input import SharedInput, _frame_index
    from producer import ProducerAdapter


class DualOwnerHook:
    """唯一 owner 在 cap.read/stdout.read 后推送；有序帧对即时分发且缓冲有限。"""

    def __init__(self, *, run_id: str, session_id: str, profiles: dict,
                 allow_device: bool = False, max_pair_ms: float = 40,
                 stream_timeout_s: float = 2):
        if not allow_device:
            raise ValueError('实时 owner 必须显式 allow_device=True')
        self.run_id, self.session_id, self.profiles = run_id, session_id, profiles
        self.max_pair_ns = int(max_pair_ms * 1_000_000)
        if stream_timeout_s <= 0:
            raise ValueError('stream_timeout_s 必须大于零')
        self.stream_timeout_s = stream_timeout_s
        self._condition = threading.Condition()
        self._colors: deque[dict] = deque(maxlen=32)
        self._depths: deque[dict] = deque(maxlen=32)
        self._ready: deque[dict] = deque(maxlen=64)
        self._closed = False
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None
        self._status: dict | None = None

    def _tag(self, stream: str, *, pixels: np.ndarray, host_arrival_ns: int,
             device_frame_id: int | None, device_timestamp_ms: float | None,
             device_clock: str | None) -> dict:
        if not _frame_index(host_arrival_ns):
            raise ValueError('原始主机到帧时间必须是非负 monotonic_ns 整数')
        profile = self.profiles[stream]
        return {'pixels': pixels.copy(), 'host_arrival_ns': host_arrival_ns,
            'frame_id': device_frame_id, 'timestamp_ms': device_timestamp_ms,
            'clock': device_clock, 'run_id': self.run_id, 'session_id': self.session_id,
            'device_id': profile.get('device_id'), 'identity_kind': profile.get('identity_kind'),
            'host_timebase_id': profile.get('host_timebase_id')}

    def on_color_read(self, ok: bool, bgr: np.ndarray, *, host_arrival_ns: int,
                      device_frame_id: int | None = None,
                      device_timestamp_ms: float | None = None,
                      device_clock: str | None = None):
        if not ok or bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            error = ValueError('SC0874 原始 BGR 帧无效')
            self.fail(error)
            raise error
        sample = self._tag('rgb', pixels=bgr, host_arrival_ns=host_arrival_ns,
                           device_frame_id=device_frame_id, device_timestamp_ms=device_timestamp_ms,
                           device_clock=device_clock)
        with self._condition:
            self._require_open()
            self._colors.append(sample)
            self._match_locked()
            self._condition.notify_all()

    def on_depth_bytes(self, data: bytes, *, width: int, height: int,
                       host_arrival_ns: int, device_frame_id: int | None = None,
                       device_timestamp_ms: float | None = None,
                       device_clock: str | None = None):
        if len(data) != width * height * 2:
            error = IOError('D435i Z16 原始帧字节数不符')
            self.fail(error)
            raise error
        raw = np.frombuffer(data, '<u2').reshape(height, width).copy()
        sample = self._tag('depth', pixels=raw, host_arrival_ns=host_arrival_ns,
                           device_frame_id=device_frame_id, device_timestamp_ms=device_timestamp_ms,
                           device_clock=device_clock)
        with self._condition:
            self._require_open()
            if len(self._depths) == self._depths.maxlen:
                self._enqueue_locked({'rgb': None, 'depth': self._depths.popleft()})
            self._depths.append(sample)
            self._match_locked()
            self._condition.notify_all()

    def _require_open(self):
        if self._closed:
            raise RuntimeError('owner hook 已结束')

    def _enqueue_locked(self, pair: dict):
        # 消费者若持续落后，显式失败；不无声覆盖已配帧。
        if len(self._ready) == self._ready.maxlen:
            self._error = OverflowError('统一输入消费者落后，帧队列已满')
            self._closed = True
            self._condition.notify_all()
            raise self._error
        self._ready.append(pair)

    def _match_locked(self):
        while self._depths:
            depth = self._depths[0]
            choices = [(abs(color['host_arrival_ns'] - depth['host_arrival_ns']), index)
                       for index, color in enumerate(self._colors)]
            if choices and min(choices)[0] <= self.max_pair_ns:
                _, index = min(choices)
                color = self._colors[index]
                del self._colors[index]
                self._enqueue_locked({'rgb': color, 'depth': self._depths.popleft()})
            elif self._colors and self._colors[-1]['host_arrival_ns'] > depth['host_arrival_ns'] + self.max_pair_ns:
                self._enqueue_locked({'rgb': None, 'depth': self._depths.popleft()})
            else:
                break

    def _iter_pairs(self):
        while True:
            with self._condition:
                active = self._condition.wait_for(lambda: bool(self._ready) or self._closed,
                                                  timeout=self.stream_timeout_s)
                if not active:
                    self._error = TimeoutError('彩深输入停更')
                    self._closed = True
                    self._condition.notify_all()
                    raise self._error
                if self._ready:
                    pair = self._ready.popleft()
                elif self._error:
                    raise self._error
                else:
                    return
            yield pair

    def start(self, consumers: list, *, status_consumers: list | None = None):
        if self._thread is not None:
            raise RuntimeError('owner hook 只能启动一次')
        adapter = ProducerAdapter(run_id=self.run_id, session_id=self.session_id,
            mode='device', profiles=self.profiles, allow_device=True,
            pairs_provider=self._iter_pairs)
        bus = SharedInput(adapter)
        for consumer in consumers:
            bus.subscribe(consumer)
        for consumer in status_consumers or []:
            bus.subscribe_status(consumer)

        def run():
            try:
                self._status = bus.run()
            except Exception as exc:
                with self._condition:
                    self._error = exc
                    self._closed = True
                    self._condition.notify_all()

        self._thread = threading.Thread(target=run, name='sensor-input-owner', daemon=False)
        self._thread.start()

    def fail(self, error: Exception):
        """owner 读取失败时调用；丢弃尚未消费的旧帧并向状态消费者报错。"""
        with self._condition:
            self._error = error
            self._closed = True
            self._ready.clear()
            self._depths.clear()
            self._colors.clear()
            self._condition.notify_all()

    def stop(self, *, error: Exception | None = None) -> dict:
        if error is not None:
            self.fail(error)
        with self._condition:
            if not self._closed:
                while self._depths:
                    self._enqueue_locked({'rgb': None, 'depth': self._depths.popleft()})
                self._closed = True
                self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                raise TimeoutError('统一输入消费者未在 5 秒内退出')
        if self._error:
            raise self._error
        return self._status or {'state': 'eof', 'last_frame_reused': False}

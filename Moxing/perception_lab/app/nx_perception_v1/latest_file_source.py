"""固定视频按15Hz墙钟送一帧最新槽；覆盖旧帧并保留真实接收时间。"""

import threading
import time


class LatestFileSource:
    def __init__(self, frames_factory, sample_hz):
        self.frames_factory = frames_factory
        self.period_ns = round(1e9 / sample_hz)
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.pending = None
        self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._produce, name="perception_file_source", daemon=True)

    def start(self):
        self.thread.start()

    def _produce(self):
        frames = None
        try:
            frames = self.frames_factory()
            start_ns = time.monotonic_ns()
            tick = 0
            while not self.stop_event.is_set():
                target_ns = start_ns + tick * self.period_ns
                frame_id, cycle, pts_s, image = next(frames)
                remaining_ns = target_ns - time.monotonic_ns()
                if remaining_ns > 0 and self.stop_event.wait(remaining_ns / 1e9):
                    break
                received_ns = time.monotonic_ns()
                packet = (frame_id, cycle, pts_s, image, received_ns, target_ns)
                with self.condition:
                    if self.pending is not None:
                        self.dropped += 1
                    self.pending = packet
                    self.condition.notify()
                tick += 1
        except BaseException as exc:
            self.error = exc
            with self.condition:
                self.condition.notify_all()
        finally:
            if frames is not None:
                frames.close()

    def take(self):
        with self.condition:
            while self.pending is None and self.error is None and not self.stop_event.is_set():
                self.condition.wait(timeout=0.2)
            if self.error is not None:
                raise RuntimeError(f"文件生产线程失败：{self.error}") from self.error
            packet = self.pending
            self.pending = None
            return packet, self.dropped

    def stop(self):
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("文件生产线程未在2秒内停止")

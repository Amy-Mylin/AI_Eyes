"""按原片时间间隔释放已有RGB-D数据，模拟实时输入与处理来不及时的最新帧策略。"""
from pathlib import Path
from dataclasses import replace
import threading,time,json
from box_recorded_frames import recorded_frames


class PacedRecordedFrames:
    def __init__(self,capture,output,transport_ms=70.,frame_source=None):
        self.capture=Path(capture);self.output=Path(output);self.transport_ms=transport_ms
        self.frame_source=frame_source
        self.condition=threading.Condition();self.stop=threading.Event()
        self.latest=None;self.done=False;self.error=None
        self.scheduled=0;self.consumed=0;self.replaced=0
        self.thread=threading.Thread(target=self._produce,name="saved-frame-clock",daemon=True)

    def _produce(self):
        source=self.frame_source if self.frame_source is not None else recorded_frames(self.capture,full=True)
        first=None;origin=None;offset=None
        try:
            with (self.output/"paced-input.jsonl").open("w") as log:
                for frame,domains in source:
                    if self.stop.is_set():break
                    if first is None:
                        first=frame.rgb_timestamp_ms;origin=time.monotonic();offset=time.time()*1000-first
                    due=origin+(frame.rgb_timestamp_ms-first+self.transport_ms)/1000
                    if self.stop.wait(max(0.,due-time.monotonic())):break
                    original=frame.rgb_timestamp_ms
                    shifted=replace(frame,run_id=self.output.name,session_id="paced-replay",
                        stream_id="recorded-rgbd",rgb_timestamp_ms=frame.rgb_timestamp_ms+offset,
                        depth_timestamp_ms=frame.depth_timestamp_ms+offset)
                    log.write(json.dumps(dict(frame=frame.frame_id,original_ms=original,
                        shifted_ms=shifted.rgb_timestamp_ms,delivered_age_ms=time.time()*1000-shifted.rgb_timestamp_ms))+"\n")
                    with self.condition:
                        if self.latest is not None:self.replaced+=1
                        self.latest=(shifted,domains);self.scheduled+=1;self.condition.notify()
        except Exception as error:self.error=error
        finally:
            try:source.close()
            finally:
                with self.condition:self.done=True;self.condition.notify_all()

    def __iter__(self):
        self.thread.start();return self

    def __next__(self):
        with self.condition:
            while self.latest is None and not self.done:self.condition.wait(timeout=1)
            if self.latest is not None:
                result=self.latest;self.latest=None;self.consumed+=1;return result
            if self.error:raise self.error
            raise StopIteration

    def close(self):
        self.stop.set()
        if self.thread.is_alive():self.thread.join(timeout=6)
        (self.output/"paced-input-summary.json").write_text(json.dumps(dict(scheduled=self.scheduled,
            delivered_to_tracker=self.consumed,replaced_before_tracking=self.replaced,
            transport_delay_ms=self.transport_ms,source="按真实录像原间隔回放，时间戳整体平移，摄像头调用为零"),ensure_ascii=False))
        if self.thread.is_alive():raise RuntimeError("录像回放线程未及时结束")
        if self.error:raise self.error

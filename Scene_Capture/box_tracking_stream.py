"""定位线程持续处理彩深帧，建图只读取最新一次完整、对应的定位结果。"""
import json
import threading
import time
from collections import Counter
from dataclasses import dataclass


@dataclass
class TrackedFrame:
    native: object
    frame: object
    pose: dict
    features: object
    depth: object
    calibration_key: object
    received_mono: float
    received_wall_ms: float
    age_in_ms: object
    track_ms: float

    @property
    def previous(self):
        return self.features


class TrackingStream:
    def __init__(self,source,processor,folder):
        self.source=source
        self.processor=processor
        self.folder=folder
        self.condition=threading.Condition()
        self.stop=threading.Event()
        self.latest=None
        self.done=False
        self.error=None
        self.counts=Counter()
        self.thread=threading.Thread(target=self._run,name="rgbd-tracking",daemon=True)

    def _run(self):
        started=time.monotonic()
        try:
            with (self.folder/"tracking-frames.jsonl").open("w") as log:
                for native,_ in self.source:
                    if self.stop.is_set():break
                    sample=self.processor(native)
                    state=sample.pose["tracking"];self.counts[state]+=1
                    log.write(json.dumps(dict(frame=native.frame_id,epoch=sample.pose["reference_epoch"],
                        state=state,reason=sample.pose.get("reason"),track_ms=sample.track_ms,
                        age_in_ms=sample.age_in_ms,T_epoch_camera=sample.pose.get("T_anchor_camera")))+"\n")
                    with self.condition:
                        if self.latest is not None:self.counts["replaced_before_mapping"]+=1
                        self.latest=sample
                        self.condition.notify()
        except Exception as error:
            self.error=error
        finally:
            try:
                self.source.close()
                (self.folder/"tracking-summary.json").write_text(json.dumps(dict(counts=self.counts,seconds=time.monotonic()-started)))
            except Exception as error:
                if self.error is None:self.error=error
            with self.condition:self.done=True;self.condition.notify_all()

    def __iter__(self):
        self.thread.start()
        return self

    def __next__(self):
        with self.condition:
            while self.latest is None and not self.done:self.condition.wait(timeout=1)
            if self.latest is not None:
                sample=self.latest;self.latest=None;return sample
            if self.error:raise self.error
            raise StopIteration

    def close(self):
        self.stop.set()
        if self.thread.is_alive():self.thread.join(timeout=6)
        if self.thread.is_alive():raise RuntimeError("采集线程未能及时结束")
        if self.error:raise self.error

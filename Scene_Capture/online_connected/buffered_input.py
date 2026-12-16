"""按采集时钟输入，用短队列保留相邻画面；超出帧龄预算时优先保留较新观测。"""
from collections import deque
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time


class BufferedInput:
    def __init__(self, source, output, paced, depth=3, max_wait=.20,target_hz=0.):
        self.source=source
        self.output=output
        self.paced=paced
        self.depth=depth
        self.max_wait=max_wait
        self.target_hz=target_hz
        self.rate_skipped=0
        self.queue=deque()
        self.condition=threading.Condition()
        self.stopped=threading.Event()
        self.done=False
        self.error=None
        self.scheduled=self.consumed=self.overflow=self.expired=0
        self.thread=threading.Thread(target=self._produce,name='wearable-rgbd-input',daemon=True)

    def _produce(self):
        name='paced-input.jsonl' if self.paced else 'camera-input.jsonl'
        origin=None;last_slot=-1
        try:
            with (self.output/name).open('w',encoding='utf8') as log:
                iterator=iter(self.source)
                while not self.stopped.is_set():
                    read_start=time.monotonic()
                    value=next(iterator,None)
                    if value is None:break
                    frame,metadata=value;read_ms=(time.monotonic()-read_start)*1000
                    if self.stopped.is_set():break
                    original=float(frame.rgb_timestamp_ms)
                    if origin is None:
                        origin=original
                        start=time.monotonic()
                        shift=time.time()*1000-original
                    if self.paced:
                        due=start+(original-origin+70.)/1000
                        wait_start=time.monotonic()
                        if self.stopped.wait(max(0.,due-time.monotonic())):break
                        frame=replace(frame,rgb_timestamp_ms=original+shift,depth_timestamp_ms=frame.depth_timestamp_ms+shift)
                    delivered=time.monotonic()
                    slot=int((original-origin)*self.target_hz/1000.) if self.target_hz else None
                    selected=slot is None or slot!=last_slot
                    log.write(json.dumps({'frame':frame.frame_id,'original_ms':original,
                        'depth_frame':frame.depth_frame_id,'depth_original_ms':frame.depth_timestamp_ms-(shift if self.paced else 0),
                        'shifted_ms':frame.rgb_timestamp_ms,'delivered_age_ms':time.time()*1000-frame.rgb_timestamp_ms,
                        'release_late_mono_ms':(delivered-due)*1000 if self.paced else None,
                        'source_read_ms':read_ms,'sleep_overshoot_ms':max(0.,delivered-max(wait_start,due))*1000 if self.paced else None,
                        'selected_by_source_clock':selected,'domains':metadata},separators=(',',':'))+'\n')
                    with self.condition:
                        self.scheduled+=1
                        if not selected:self.rate_skipped+=1;continue
                        last_slot=slot
                        if len(self.queue)>=self.depth:self.queue.popleft();self.overflow+=1
                        self.queue.append((delivered,frame,metadata))
                        self.condition.notify()
        except Exception as error:self.error=error
        finally:
            try:self.source.close()
            except Exception as error:self.error=self.error or error
            with self.condition:self.done=True;self.condition.notify_all()

    def __iter__(self):
        self.thread.start()
        return self

    def __next__(self):
        with self.condition:
            while not self.queue and not self.done:self.condition.wait()
            if self.error:raise self.error
            if not self.queue:raise StopIteration
            while len(self.queue)>1 and time.monotonic()-self.queue[0][0]>self.max_wait:
                self.queue.popleft();self.expired+=1
            _,frame,metadata=self.queue.popleft()
            self.consumed+=1
            return frame,metadata

    def close(self):
        self.stopped.set()
        if self.thread.is_alive():self.thread.join(timeout=12)
        if self.thread.is_alive():raise RuntimeError('输入线程未按时释放来源')
        if self.error:raise self.error
        counts={'scheduled':self.scheduled,'delivered_to_tracker':self.consumed,
                'replaced_before_tracking':self.overflow+self.expired,'overflow':self.overflow,
                'expired':self.expired,'unconsumed_at_stop':len(self.queue),'capacity':self.depth,
                'max_wait_s':self.max_wait,'target_hz':self.target_hz,'skipped_by_source_clock':self.rate_skipped,
                'transport_delay_ms':70 if self.paced else None}
        (self.output/'input-buffer.json').write_text(json.dumps(counts,indent=2))


class PreparedFrames:
    """跟踪当前帧时并行配准下一帧。只预取一组，彩深、原帧号与时间戳一同传递。"""
    def __init__(self,source,project,width):
        self.source=source;self.project=project;self.width=width
        self.pool=None;self.future=None

    def __iter__(self):
        self.iterator=iter(self.source)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='next-rgbd')
        self.future=self.pool.submit(self._next)
        return self

    def _next(self):
        value=next(self.iterator,None)
        if value is None:return None
        frame,metadata=value
        start=time.monotonic()
        # 跨钟或时间差过大的帧交给前端统一登记拒收，避免浪费一次深度投影。
        observation=None
        if abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms)<=40:
            observation=self.project(frame,self.width)
        end=time.monotonic()
        return frame,metadata,(observation,(end-start)*1000,end)

    def __next__(self):
        packet=self.future.result()
        if packet is None:raise StopIteration
        self.future=self.pool.submit(self._next)
        return packet

    def close(self):
        if self.pool is not None:
            self.future.cancel()
        try:self.source.close()
        finally:
            if self.pool is not None:self.pool.shutdown(wait=True,cancel_futures=True)


def ordered_replay(source,output,hz=12.):
    """固定源帧的对照。每个时间格取首帧，处理超时照常记录，绝不移除难帧。"""
    first=None
    last_slot=-1
    with (output/'paced-input.jsonl').open('w') as log:
        try:
            for frame,metadata in source:
                original=frame.rgb_timestamp_ms
                if first is None:
                    first=original;origin=time.monotonic();shift=time.time()*1000-first
                slot=int((original-first)*hz/1000)
                selected=slot>last_slot
                due=origin+(original-first+70.)/1000
                if selected:
                    delay=due-time.monotonic()
                    if delay>0:time.sleep(delay)
                log.write(json.dumps({'frame':frame.frame_id,'original_ms':original,
                    'selected':selected,'shifted_ms':original+shift,
                    'release_late_mono_ms':(time.monotonic()-due)*1000 if selected else None,
                    'delivered_age_ms':time.time()*1000-original-shift if selected else None},separators=(',',':'))+'\n')
                if not selected:continue
                last_slot=slot
                shifted=replace(frame,rgb_timestamp_ms=original+shift,depth_timestamp_ms=frame.depth_timestamp_ms+shift)
                yield shifted,metadata
        finally:source.close()

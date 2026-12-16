"""按原时序提供历史彩深，专用于不启设备的验收入口回归。"""
import json
from pathlib import Path
import queue
import threading
import time
from zipfile import ZipFile

import cv2
import numpy as np


class FileCamera:
    def __init__(self, directory):
        self.directory=directory
        self.frames=queue.Queue(maxsize=1)
        self.stopped=threading.Event()
        self.exhausted=False
        self.error=None
        rows=[json.loads(x) for x in (directory/'events.jsonl').read_text().splitlines()]
        self.source=next(x for x in rows if x.get('kind')=='source')
        self.rows=[x for x in rows if x.get('kind')=='observation']
        self.calibration=json.loads((directory/'calibration.json').read_text())
        self.calibration['depth']=self.source['depthIntrinsics']
        self.calibration['color']=self.source['colorIntrinsics']
        self.scale=self.source['depthScaleM']

    def start(self):
        self.thread=threading.Thread(target=self._frames,daemon=True)
        self.thread.start()

    def _frames(self):
        start=time.monotonic_ns();original=self.rows[0]['observedNs']
        with ZipFile(self.directory/'depth.zip') as depth,ZipFile(self.directory/'rgb.zip') as rgb:
            for row in self.rows:
                due=start+row['observedNs']-original
                if self.stopped.wait(max(0,(due-time.monotonic_ns())/1e9)):break
                number=row['seq']
                raw=cv2.imdecode(np.frombuffer(depth.read(f'{number:06}.png'),np.uint8),-1)
                color=cv2.cvtColor(cv2.imdecode(np.frombuffer(rgb.read(f'{number:06}.jpg'),np.uint8),1),cv2.COLOR_BGR2RGB)
                item=dict(raw=raw,rgb=color,observed_ns=due,depth_frame=row['original']['depthFrame'],
                    color_frame=row['original']['colorFrame'],original_observed_ns=row['observedNs'],
                    clock='replay_mapped_from_saved_monotonic',kind='historical_replay')
                if self.frames.full():
                    try:self.frames.get_nowait()
                    except queue.Empty:pass
                self.frames.put_nowait(item)
        self.exhausted=True

    def close(self):
        self.stopped.set()
        if hasattr(self,'thread'):self.thread.join(timeout=2)

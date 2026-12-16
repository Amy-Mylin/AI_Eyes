"""轻量感知单请求适配器，保留旧观测截止，过期结果自动失效。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import subprocess
import threading
import time


class LightClassifier:
    def __init__(self, root, log):
        self.root=root
        self.lines=queue.Queue(maxsize=4)
        self.process=subprocess.Popen(['/home/mylin/Desktop/Eyes/perception_v1/.venv/bin/python','-B',
            str(root/'detector_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True)
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.future=None
        self.cached=None
        threading.Thread(target=self._read,daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            if line.startswith('@stage1@'):
                try:self.lines.put(json.loads(line[len('@stage1@'):] ),timeout=1)
                except queue.Full:break

    def wait_ready(self):
        value=self.lines.get(timeout=25)
        if value.get('kind')!='ready':raise RuntimeError('感知工作进程未就绪')
        return value

    def submit(self,target,image,roi,fact):
        if self.future is not None:return
        request=dict(target=target.__dict__,image=str(image),roi=roi,
                     source_ref=fact['sourceRef'],deadline_ns=fact['deadlineNs'])
        def call():
            self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
            return self.lines.get(timeout=2)
        self.future=self.pool.submit(call)

    def poll(self,target,now_ns):
        if self.future is not None and self.future.done():
            try:self.cached=self.future.result()
            except Exception:self.cached=None
            self.future=None
        value=self.cached
        if not value or target is None:return None
        request=value['request']
        if request['target']!=target.__dict__ or now_ns>=request['deadline_ns']:return None
        a,b,c,d=request['roi']
        area=max(1,(c-a)*(d-b))
        for obj in value['objects']:
            x0,y0,x1,y1=obj['xyxy']
            overlap=max(0,min(c,x1)-max(a,x0))*max(0,min(d,y1)-max(b,y0))/area
            if obj['score']>=.6 and overlap>=.8:
                return dict(name={'chair':'椅子','cardboard box':'箱子'}.get(obj['label']),
                            source_ref=request['source_ref'],deadline_ns=request['deadline_ns'],
                            objects=value['objects'],support_overlap=overlap)
        return dict(name=None,source_ref=request['source_ref'],objects=value['objects'])

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=3)
        self.pool.shutdown(wait=True,cancel_futures=True)

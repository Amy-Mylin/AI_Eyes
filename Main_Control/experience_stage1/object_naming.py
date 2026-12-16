"""独立阶段一后台辨认。保留请求身份，首句告知不等待图像模型。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import re
import time

import numpy as np


PROMPT = ('辨认图片中央最主要的一个实体，只返回一个通用物体名称，'
          '不带颜色、方位、用途或动作。不确定、模糊或无法确定主要物体时返回“看不清”。'
          '只输出包含一个字符串的JSON数组。')


def parse_name(text):
    """只接受简短单名称；结构正确仍不代表类别判断一定正确。"""
    try:
        values = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], str):
        return None
    name = values[0].strip()
    if name in {'标签', '文字', '图案', '标志', '数字', '编号', '字母'}:
        return None
    if (not re.fullmatch(r'[\u4e00-\u9fff]{1,12}', name)
            or any(word in name for word in ('不清', '不确定', '无法', '未知', '可能', '东西', '物体', '障碍'))):
        return None
    return name


@dataclass(frozen=True)
class Target:
    session: str
    epoch: int
    object_id: str
    generation: int


class ObjectNamer:
    """每个目标只提交一次，最多一项在途工作。身份由上游跟踪或受控回放给定。"""
    def __init__(self, client, single_prefix, *, max_age_s=5.0, timeout_s=5.0,
                 clock=time.monotonic):
        self.client, self.prefix = client, single_prefix
        self.max_age_s, self.timeout_s, self.clock = max_age_s, timeout_s, clock
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.attempted = set()
        self.future = None
        self.pending = None
        self.current = None
        self.result = None
        self.log = []

    def observe(self, target):
        if target != self.current:
            if self.pending is not None and self.pending[0] != target:
                self.pending[1]['invalidated'] = True
            self.current = target
            self.result = None

    def submit(self, target, rgb, roi, source_ref, *, user_query=False):
        self.observe(target)
        self.poll()
        if (target in self.attempted and not user_query) or self.future is not None:
            return False
        x0, y0, x1, y1 = roi
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or not (0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0])):
            raise ValueError('需要RGB原图范围内的有效裁剪')
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1]).copy()
        if min(crop.shape[:2]) < 24:
            raise ValueError('目标图像太小')
        self.attempted.add(target)
        self.result=None
        request = dict(target=target.__dict__, source_ref=source_ref, roi=list(roi),
                       crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                       requested_s=self.clock(),user_query=user_query)
        self.pending = (target, request)
        self.log.append(dict(kind='requested', **request))
        self.future = self.pool.submit(self._recognize, crop)
        return True

    def _recognize(self, crop):
        start = self.clock()
        try:
            text = self.client.complete(self.prefix + PROMPT, images=[crop],
                                       max_tokens=48, timeout_s=self.timeout_s, temperature=0.0)
            return dict(raw=text, name=parse_name(text), elapsed_ms=(self.clock()-start)*1000)
        except Exception as exc:
            return dict(name=None, error=f'{type(exc).__name__}: {exc}',
                        elapsed_ms=(self.clock()-start)*1000)

    def poll(self):
        if self.future is None or not self.future.done():
            return self.result
        value = self.future.result()
        target, request = self.pending
        valid = (self.current == target and not request.get('invalidated')
                 and self.clock()-request['requested_s'] < self.max_age_s)
        entry = dict(kind='completed', **request, **value, accepted=bool(valid and value.get('name')),
                     discarded_reason=None if valid else 'target_changed_or_expired')
        self.log.append(entry)
        self.future = self.pending = None
        self.result = entry if valid else None
        return self.result

    def query(self, target, *, observation_fresh):
        self.observe(target)
        value = self.poll()
        if (not observation_fresh or value is None
                or self.clock()-value['requested_s'] >= self.max_age_s or not value.get('name')):
            return '当前看不清是什么。'
        return f'看起来像{value["name"]}。'

    def close(self):
        self.observe(None)
        # HTTP有界超时；不终止或接管其他请求和模型服务。
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.poll()


def load_client(nuo_root, endpoint):
    import sys
    sys.path[:0] = [str(nuo_root/'src'), str(nuo_root/'testbench')]
    from aieyes.config import LlmConfig
    from vlm_adapter import VlmClient, SINGLE_PREFIX
    client = VlmClient(LlmConfig(base_url=endpoint, connect_timeout_s=1.0),
                       max_retries=0, enable_thinking=False)
    return client, SINGLE_PREFIX

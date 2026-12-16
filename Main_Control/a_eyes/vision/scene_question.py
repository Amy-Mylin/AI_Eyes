"""主动问景使用提问后的彩色原帧，结果只属于这次提问。"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
import uuid

import cv2
import numpy as np
from object_naming import PROMPT as OBJECT_PROMPT, parse_name


def is_object_question(question):
    return question.strip(' ，。！？!?').rstrip('呢啊') in (
        '这是什么', '是什么', '这个是什么', '这是什么东西', '这东西是什么')


def is_overview_question(question):
    text = question.strip(' ，。！？!?').rstrip('呢啊')
    return bool(re.fullmatch(
        r'(?:请问|你看看|帮我看看)?(?:前方|前面|眼前|面前|周围|画面里|现在)'
        r'(?:有什么|有些什么|有什么东西|有啥|是什么|能看到什么)', text))


def _signature(rgb):
    return cv2.resize(rgb, (20, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


def _view_changed(before, after):
    difference = after - before
    brightness = np.median(difference)
    if abs(brightness) <= 48:
        difference -= brightness
    change = np.abs(difference)
    tiles = change.reshape(4, 4, 5, 4, 3).mean(axis=(1, 3, 4))
    return change.mean() > 24 or tiles[1:3, 1:4].max() > 28


def _crop(rgb, box):
    left, top, right, bottom = box
    return rgb[top:bottom, left:right]


def _shrink(image, max_side=448):  # 448 实测最快：单发 2.4-2.8s、并发 3.5s
    """送模型前缩小：长边超过 max_side 就等比缩到 max_side。"""
    import cv2 as _cv2
    h, w = image.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return image
    s = max_side / float(m)
    return _cv2.resize(image, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                       interpolation=_cv2.INTER_AREA)


class SceneQuestion:
    def __init__(self, client, prefix, clock=time.monotonic, *, object_prefix=''):
        self.client = client
        self.prefix = prefix
        self.object_prefix = object_prefix
        self.clock = clock
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.current = None
        self.last_raw = None

    def ask(self, question='前方有什么？'):
        self.cancel()
        self.last_raw = None
        self.current = dict(id=uuid.uuid4().hex, asked=self.clock(), source=None,
                            question=question, focused=is_object_question(question),
                            overview=is_overview_question(question))

    def cancel(self):
        self.current = None
        if self.future is not None:
            self.future.cancel()

    def begin_delivery(self, answer):
        request = self.current
        if request and answer.get('basis') and answer['key'][1] == request['id']:
            request.setdefault('delivery_basis', answer['basis'])

    def lost_delivery_source(self, answer, started):
        request = self.current
        if (not request or request['id'] != answer['key'][1]
                or answer.get('basis') != 'current_view' or not request.get('source')):
            return False
        if started:
            self.begin_delivery(answer)
        request['snapshot'] = True
        return True

    def infer(self, image, question='前方有什么？', source_ref=None):
        if is_object_question(question):
            self.last_raw = self.client.complete(self.object_prefix + OBJECT_PROMPT, images=[image], max_tokens=48,
                                                 timeout_s=5, temperature=0.0)
            name = parse_name(self.last_raw)
            return f'看起来像{name}。' if name else '当前看不清是什么。'
        prompt = ('眼前有什么？列出一至三种最明显的实体，中央物体优先，每项只写一个简短中文名词，'
                  '不加解释。不要判断距离或通行方向。只输出字符串组成的JSON数组。看不清时返回["看不清"]。')
        answer = self.client.complete(self.prefix + prompt, images=[image], max_tokens=96,
                                      timeout_s=25, temperature=0.0)
        self.last_raw = answer
        names = json.loads(answer)
        if not isinstance(names,list) or not 1 <= len(names) <= 4:
            raise ValueError('场景回答格式无效')
        items = []
        for name in names:
            if isinstance(name,str):
                name=name.strip().rstrip('。，、 ')
            if (isinstance(name,str) and re.fullmatch(r'[\u4e00-\u9fffA-Za-z0-9 ]{1,24}',name)
                    and not any(word in name for word in ('不清','不确定','无法','向前','可通行','安全','绕行'))
                    and name not in items):
                items.append(name)
        return '我看到'+ '、'.join(items[:3])+'。' if items else '当前看不清是什么。'

    def update(self, frame, source_ref):
        request = self.current
        if request is None:
            return None
        now = self.clock()
        fresh = frame is not None and 0 <= now-frame['observed_ns']/1e9 < .5
        if fresh:
            rgb=frame['rgb']
            if request['source'] is None and 'text' not in request:
                if (frame['observed_ns']/1e9 >= request['asked'] and
                        (self.future is None or self.future.done())):
                    height, width = rgb.shape[:2]
                    box = None
                    if request['focused']:
                        box = frame.get('focus_roi') or (width//4, height//4, width-width//4, height-height//4)
                    image = _crop(rgb, box) if box else rgb
                    request.update(source=source_ref, signature=_signature(rgb), focus_box=box,
                                   focus_signature=_signature(image) if box else None,
                                   target_id=frame.get('obstacle_id'), frame_shape=rgb.shape,
                                   source_observed_ns=frame['observed_ns'])
                    self.future = self.executor.submit(self.infer, _shrink(image.copy()),
                                                       request['question'], source_ref)
            elif request['source'] and not request.get('snapshot'):
                box = request['focus_box']
                target_changed = (request['target_id'] is not None and
                                  request['target_id'] != frame.get('obstacle_id'))
                if (target_changed or rgb.shape != request['frame_shape']
                        or _view_changed(request['signature'], _signature(rgb))
                        or (box and _view_changed(request['focus_signature'], _signature(_crop(rgb, box))))):
                    request['snapshot'] = True
        elif request['source'] is not None:
            request['snapshot'] = True
        elif now-request['asked']>.5:
            request['text']='当前看不清是什么。'
        if request['source'] is not None and 'text' not in request and self.future.done():
            try:request['text']=self.future.result()
            except Exception as exc:
                request['error']=str(exc)
                request['text']='当前看不清是什么。'
        if now-request['asked']>25 and 'text' not in request:
            request['text']='当前看不清是什么。'
        if 'text' in request:
            text = request['text']
            basis = 'current_view'
            observed = request.get('source_observed_ns')
            if (request['overview'] and observed is not None and not request.get('delivery_basis')
                    and now - observed/1e9 >= .5):
                request['snapshot'] = True
            if request.get('error') or text.startswith(('当前看不清','这次没能回答','距离和通行')):
                basis = 'status'
            elif request.get('snapshot'):
                if request.get('delivery_basis') == 'current_view':
                    # 已经起播的当前描述失去依据后，只说一次变化状态，不重播旧名称。
                    text = '画面已变化，请重新观察。'
                    basis = 'status'
                else:
                    basis = 'snapshot'
                    if text.startswith('我看到的是'):
                        text = '刚才画面里有'+text[len('我看到的是'):]
                    elif text.startswith('画面里'):
                        text = '刚才'+text
                    elif text.startswith('我看到'):
                        text = '刚才画面里有'+text[len('我看到'):]
                    elif text.startswith('看起来像'):
                        text = '刚才画面里的物体'+text
                    else:
                        text = '按刚才的画面，'+text
            return dict(text=text,key=('scene',request['id'],text),source=request['source'],
                        basis=basis,source_observed_ns=observed,
                        age_ms=max(0,round((now*1e9-observed)/1e6)) if observed is not None else None,
                        raw=self.last_raw,error=request.get('error'))
        return None

    def close(self):
        self.cancel()
        self.executor.shutdown(wait=True,cancel_futures=True)
        self.client.close()

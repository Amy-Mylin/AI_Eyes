"""相机中央受阻段的短时关联。关联存疑立即撤销名称，不推断身体运动。"""
import cv2
import numpy as np
from object_naming import Target


class TargetTracker:
    def __init__(self):
        self.target = None
        self.last_target = None
        self.signature = None
        self.depth = None
        self.last_seen = 0
        self.generation = 0
        self.identity = None
        self.anchor_ref = None

    def update(self, fact, rgb, roi, now_ns):
        identity = (fact.get('session'), fact.get('sourceEpoch'))
        valid = (fact.get('status') == 'blocked' and roi is not None and rgb is not None
                 and fact.get('observedNs', now_ns+1) <= now_ns < (fact.get('deadlineNs') or 0))
        if not valid:
            self.target = None
            return None
        x0,y0,x1,y1=roi
        crop=rgb[y0:y1,x0:x1]
        if crop.size == 0:
            self.target=None
            return None
        signature=cv2.resize(crop,(24,24),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        distance=fact.get('axialDistanceM')
        # 同一锚点已由本帧彩色、深度掩码重新支持；分布中位数抖动不等于换物。
        continued = (fact.get('method') == 'current_visible_rgbd_support' and
                     fact.get('anchorSourceRef') == self.anchor_ref and self.anchor_ref is not None)
        same=(identity==self.identity and self.signature is not None and
              now_ns-self.last_seen < 800_000_000 and distance is not None and
              (abs(distance-self.depth)<.15 or continued) and
              float(np.mean(np.abs(signature-self.signature)))<.10)
        if not same:
            self.generation+=1
            self.last_target=Target(identity[0],identity[1],f'obstacle-{self.generation}',self.generation)
        elif self.target is None:
            self.generation+=1
            self.last_target=Target(identity[0],identity[1],self.last_target.object_id,self.generation)
        self.target=self.last_target
        self.identity=identity
        self.signature=signature
        self.depth=distance
        self.last_seen=now_ns
        self.anchor_ref=fact.get('anchorSourceRef') or fact.get('sourceRef')
        return self.target

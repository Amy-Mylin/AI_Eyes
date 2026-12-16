"""佩戴试验中的镜头相对近表面检查。仅能给出局部停步依据。"""
from collections import deque
from typing import NamedTuple
import math
import warnings

import cv2
import numpy as np


class FrontFrame(NamedTuple):
    observed_ns: int
    protruding: np.ndarray
    far_vote: bool
    far_pixels: np.ndarray
    near_pixels: np.ndarray


class FrontSurface:
    ROI = (280, 110, 368, 455)
    SIDES = ((180, 110, 225, 455), (415, 110, 460, 455))
    MAX_AGE_NS = 500_000_000
    DISTANCE_M = 1.20
    RELIEF_M = .20
    MIN_AREA = 572  # 保留原观察窗所需的支持像素，扩大纵向视野不提高物体高度门槛。

    def __init__(self):
        self.identity = None
        self.retired = set()
        self.last_seq = self.last_sdk = self.last_time = None
        self.history = deque(maxlen=3)

    def clear(self):
        self.history.clear()

    @staticmethod
    def _component(mask):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        candidates = [row for row in stats[1:]
                      if row[4] >= FrontSurface.MIN_AREA and row[2] >= 12 and row[3] >= 12]
        return max(candidates, key=lambda row:row[4]) if candidates else None

    @staticmethod
    def _near_neighbors(mask):
        # 即使只有细线，成片的近回波也足以否决「未见」，无需达到报挡的面积。
        return (np.any(mask[1:] & mask[:-1]) or np.any(mask[:, 1:] & mask[:, :-1])
                or np.any(mask[1:, 1:] & mask[:-1, :-1]) or np.any(mask[1:, :-1] & mask[:-1, 1:]))

    def _far_coverage(self):
        if np.logical_and.reduce([f.near_pixels for f in self.history]).any():
            return False
        seen = np.logical_or.reduce([f.far_pixels for f in self.history])
        # 分区检查三帧合起来确实看到了哪里。大块空洞或细长盲带都不能被两侧背景抵消。
        if any(tile.mean() < .60 for band in np.array_split(seen, 6)
               for tile in np.array_split(band, 4, axis=1)):
            return False
        holes = (~seen).astype(np.uint8)
        return not any(cv2.erode(holes, np.ones(shape, np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0).any()
                       for shape in ((12, 12), (48, 1), (1, 48)))

    def observe(self, raw, scale, *, session, epoch, seq, sdk_frame, observed_ns, now_ns):
        integer = lambda x:isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= 0
        result = dict(status='unknown', sourceRef=None, observedNs=None, deadlineNs=None,
                      session=None,sourceEpoch=None,seq=None,sdkFrame=None,clearConfirmed=False,
                      roi=list(self.ROI), axialDistanceM=None, areaPixels=0, bbox=None,
                      meaning='镜头中央比两侧更近的可见表面；无脚前或通行许可',
                      movementPermission=False, reason='需要有效的新彩深来源')
        if not isinstance(session,str) or not session or not all(integer(x) for x in
                (epoch,seq,sdk_frame,observed_ns,now_ns)):
            self.clear()
            return result
        result.update(sourceRef=f'{session}:epoch{epoch}:{seq}', observedNs=int(observed_ns),
                      session=session,sourceEpoch=int(epoch),seq=int(seq),sdkFrame=int(sdk_frame),
                      deadlineNs=int(observed_ns)+self.MAX_AGE_NS)
        identity = (session,epoch)
        if identity in self.retired or (self.identity and session==self.identity[0] and epoch<self.identity[1]):
            result['reason']='旧会话或旧来源轮次'
            return result
        if identity != self.identity:
            if self.identity:self.retired.add(self.identity)
            self.identity=identity
            self.last_seq=self.last_sdk=self.last_time=None
            self.clear()
        if (now_ns < observed_ns or now_ns >= result['deadlineNs'] or
                self.last_seq is not None and (seq<=self.last_seq or sdk_frame<=self.last_sdk
                                               or observed_ns<=self.last_time)):
            self.clear()
            result['reason']='来源倒序、重复、未来或过期'
            return result
        if self.last_time is not None and observed_ns-self.last_time>=self.MAX_AGE_NS:
            self.clear()
        self.last_seq,self.last_sdk,self.last_time=seq,sdk_frame,observed_ns
        if (not isinstance(raw,np.ndarray) or raw.dtype!=np.uint16 or raw.shape!=(480,640)
                or isinstance(scale,bool) or not isinstance(scale,(float,int))
                or not math.isfinite(scale) or scale<=0):
            self.clear()
            result['reason']='原生深度或比例无效'
            return result
        depth=raw.astype(np.float64)*scale
        valid=(raw!=0)&(raw!=65535)&(depth>=.30)&(depth<8.)
        x0,y0,x1,y1=self.ROI
        center=depth[y0:y1,x0:x1]
        center_valid=valid[y0:y1,x0:x1]
        close=center_valid&(center<=self.DISTANCE_M)
        central_near = int(np.count_nonzero(close))
        supported=np.ones(y1-y0,dtype=bool)
        for left,top,right,bottom in self.SIDES:
            side_valid=valid[top:bottom,left:right]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                reference=np.nanmedian(np.where(side_valid,depth[top:bottom,left:right],np.nan),axis=1)
            support=side_valid.mean(axis=1)>=.60
            supported &= support
            close &= support[:,None]&(center<=reference[:,None]-self.RELIEF_M)
        far_pixels = center_valid & (center > self.DISTANCE_M + .15)
        near_pixels = (center > 0) & (center <= self.DISTANCE_M + .15) & (raw[y0:y1,x0:x1] != 65535)
        # 实录空地偶有一至四行瞬时丢失；连续盲区仍由本帧和三帧覆盖共同否决。
        blind_rows = (~far_pixels.any(axis=1)).astype(np.uint8)
        long_gap = np.convolve(blind_rows, np.ones(5, dtype=np.uint8), mode='valid').max() == 5
        far = (far_pixels.mean() >= .60 and supported.mean() >= .60
               and far_pixels.any(axis=0).all() and not long_gap
               and not self._near_neighbors(near_pixels))
        self.history.append(FrontFrame(observed_ns, close, bool(far), far_pixels, near_pixels))
        result['validFraction']=float(center_valid.mean())
        result['sideSupportedRows']=float(supported.mean())
        # 只保留计数和比例，便于分清距离、两侧参照和多帧重叠各自的影响。
        result['geometry'] = dict(central_near_pixels=central_near, relative_near_pixels=int(close.sum()),
                                  stable_relative_near_pixels=None, frames=len(self.history),
                                  far_votes=sum(f.far_vote for f in self.history),
                                  far_fraction=float(far_pixels.mean()),
                                  side_supported_rows=result['sideSupportedRows'])
        if len(self.history)<3 or observed_ns-self.history[0][0]>=self.MAX_AGE_NS:
            result['reason']='积累三组独立新观察'
            return result
        overlap=np.logical_and.reduce([item[1] for item in self.history])
        result['geometry']['stable_relative_near_pixels'] = int(overlap.sum())
        component=self._component(overlap)
        if component is not None:
            left,top,width,height,area=map(int,component)
            result.update(status='blocked', areaPixels=area,
                          bbox=[x0+left,y0+top,x0+left+width,y0+top+height],
                          axialDistanceM=float(np.median(center[overlap])),
                          reason='连续三组中央近表面均比左右同排有效参照更近')
        elif all(item.far_vote for item in self.history) and self._far_coverage():
            result.update(status='clear',clearConfirmed=True,
                          reason='连续三组观察中中央可见表面均在告警距离之外')
        else:
            result['reason']='中央近物证据或远背景反证不足'
        return result

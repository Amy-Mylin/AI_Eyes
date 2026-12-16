"""同帧、镜头相对的局部表面测距，不作物品分类或通路判断。"""
from collections import deque
import math

import numpy as np


class LocalSurfaceFacts:
    WINDOWS={'left':(128,216,152,240),'center':(308,216,332,240),'right':(448,216,472,240)}

    def __init__(self):
        self.identity=None
        self.retired_identities=set()
        self.highest_epoch_by_session={}
        self.last_seq=None
        self.last_observed=None
        self.history={name:deque(maxlen=3) for name in self.WINDOWS}

    def clear(self):
        self.identity=None
        self.last_seq=self.last_observed=None
        for queue in self.history.values():
            queue.clear()

    def observe(self, raw, scale, intrinsics, *, session, epoch, seq, observed_ns, now_ns,
                camera_moved=False):
        # 固定窗只接原生Z16和有效标定；异常输入撤销历史，不能拼成稳定三帧。
        if (not isinstance(raw,np.ndarray) or raw.ndim!=2
                or not np.issubdtype(raw.dtype,np.integer)
                or raw.shape[0]<max(v[3] for v in self.WINDOWS.values())
                or raw.shape[1]<max(v[2] for v in self.WINDOWS.values())
                or not isinstance(intrinsics,dict)
                or not all(k in intrinsics for k in ('fx','fy','cx','cy'))
                or 'width' in intrinsics and intrinsics['width']!=raw.shape[1]
                or 'height' in intrinsics and intrinsics['height']!=raw.shape[0]
                or not isinstance(seq,int) or seq<0
                or not isinstance(observed_ns,int) or observed_ns<0
                or not isinstance(now_ns,int) or now_ns<0
                or not isinstance(session,str) or not session
                or not isinstance(epoch,int) or epoch<0):
            self.clear()
            return []
        try:
            scale=float(scale)
            fx,fy,cx,cy=(float(intrinsics[k]) for k in ('fx','fy','cx','cy'))
        except (TypeError,ValueError,OverflowError):
            self.clear()
            return []
        if (not all(math.isfinite(v) for v in (scale,fx,fy,cx,cy))
                or scale<=0 or fx<=0 or fy<=0
                or not (0<=cx<raw.shape[1] and 0<=cy<raw.shape[0])):
            self.clear()
            return []
        if ((session,epoch) in self.retired_identities
                or epoch<self.highest_epoch_by_session.get(session,-1)
                or (self.identity is not None and session==self.identity[0]
                    and isinstance(epoch,int) and isinstance(self.identity[1],int)
                    and epoch<self.identity[1])):
            return []
        if self.identity!=(session,epoch):
            if self.identity is not None:
                self.retired_identities.add(self.identity)
            self.clear()
            self.identity=(session,epoch)
            self.highest_epoch_by_session[session]=epoch
        if camera_moved:
            for queue in self.history.values():
                queue.clear()
        if (now_ns<observed_ns or now_ns>=observed_ns+500_000_000
                or self.last_seq is not None and seq<=self.last_seq
                or self.last_observed is not None and observed_ns<=self.last_observed):
            self.clear()
            return []
        if (self.last_seq is not None and seq!=self.last_seq+1
                or self.last_observed is not None
                and observed_ns-self.last_observed>=500_000_000):
            for queue in self.history.values():
                queue.clear()
        self.last_seq,self.last_observed=seq,observed_ns
        facts=[]
        for side,(x0,y0,x1,y1) in self.WINDOWS.items():
            history=self.history[side]
            patch=raw[y0:y1,x0:x1]
            depth=patch.astype(float)*scale
            valid=(patch!=65535)&(depth>=.3)&(depth<5)
            if not valid.any():
                history.clear()
                continue
            center=float(np.median(depth[valid]))
            support=float(np.mean(valid&(abs(depth-center)<=max(.08,.04*center))))
            if support<.75:
                history.clear()
                continue
            history.append((observed_ns,center))
            if (len(history)<3 or observed_ns-history[0][0]>500_000_000
                    or max(v[1] for v in history)-min(v[1] for v in history)>.15):
                continue
            dx=((x0+x1-1)/2-cx)/fx
            dy=((y0+y1-1)/2-cy)/fy
            distance=center*math.sqrt(1+dx*dx+dy*dy)
            # 播放器最高只有约5米档；更远斜距不降档伪报。
            if distance>=5.5:
                continue
            facts.append(dict(kind='local_surface',side=side,reference='camera',
                distanceM=round(distance,2),axialDistanceM=round(center,2),roi=[x0,y0,x1,y1],
                supportFraction=support,session=session,epoch=epoch,
                sourceRef=f'{session}:epoch{epoch}:{seq}',observedNs=observed_ns,
                deadlineNs=observed_ns+500_000_000,meaning='局部表面测距，非脚前距离或完整通路'))
        return facts

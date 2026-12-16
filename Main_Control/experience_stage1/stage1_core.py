"""实时与回放共同使用的阶段一主流程。检测期限、目标关联和已交付状态独立记录。"""
from object_naming import ObjectNamer
from policy import NoticePolicy
from target_tracking import TargetTracker
import cv2
import numpy as np


class StageOne:
    def __init__(self, monitor, namer):
        self.monitor,self.namer=monitor,namer
        self.policy=NoticePolicy()
        self.tracker=TargetTracker()
        self.current=None
        self.fact=None
        self.floor=None
        self.visible=None

    def current_support(self, raw, rgb, scale, meta):
        anchor=self.visible
        if (anchor is None or anchor['identity']!=(meta['session'],meta['epoch'])
                or 'validFraction' not in self.fact):
            return None
        a,b,c,d=anchor['bbox']
        depth=raw[b:d,a:c]*scale
        supported=(depth>=anchor['band'][0])&(depth<=anchor['band'][1])
        overlap=np.count_nonzero(supported & anchor['mask'])/max(1,np.count_nonzero(anchor['mask']))
        x,y,r,s=anchor['roi']
        signature=cv2.resize(rgb[y:s,x:r],(24,24)).astype(np.float32)/255
        scene=cv2.resize(rgb,(24,18)).astype(np.float32)/255
        if (overlap<.65 or np.abs(signature-anchor['signature']).mean()>.065
                or np.abs(scene-anchor['scene']).mean()>.07):
            return None
        distance=float(np.median(depth[supported & anchor['mask']]))
        return dict(self.fact,status='blocked',clearConfirmed=False,bbox=anchor['bbox'],
            depthBandM=anchor['band'],axialDistanceM=distance,areaPixels=int(supported.sum()),
            anchorSourceRef=anchor['source'],method='current_visible_rgbd_support',
            reason='新彩深仍支持同一可见实体，保持一次告知')

    def observe(self, raw, rgb, scale, meta, roi_provider):
        self.fact=self.monitor.observe(raw,scale,**meta)
        supported=self.current_support(raw,rgb,scale,meta)
        if supported is not None:
            self.fact=supported
        elif self.floor is not None:
            self.visible=None
            self.fact=self.floor.update(self.fact,raw,scale)
            if self.fact['status']=='unknown' and self.fact.get('validFraction',0)>=.35:
                self.fact=dict(self.fact,reason='当前深度有效，尚未确认前方障碍',quiet_unknown=True)
        roi=roi_provider(self.fact) if self.fact['status']=='blocked' else None
        if self.fact['status']=='blocked' and roi is None:
            self.visible=None
            self.fact=dict(self.fact,status='unknown',clearConfirmed=False,quiet_unknown=True,
                reason='候选在彩深共同视野边缘，当前不足以确认独立障碍')
        if roi and self.visible is None:
            a,b,c,d=self.fact['bbox'];x,y,r,s=roi
            band=self.fact.get('depthBandM',[self.fact['axialDistanceM']-.15,self.fact['axialDistanceM']+.15])
            depth=raw[b:d,a:c]*scale
            self.visible=dict(identity=(meta['session'],meta['epoch']),bbox=self.fact['bbox'],roi=roi,
                band=band,mask=(depth>=band[0])&(depth<=band[1]),source=self.fact['sourceRef'],
                signature=cv2.resize(rgb[y:s,x:r],(24,24)).astype(np.float32)/255,
                scene=cv2.resize(rgb,(24,18)).astype(np.float32)/255)
        self.current=self.tracker.update(self.fact,rgb,roi,meta['now_ns'])
        self.namer.observe(self.current)
        self.namer.poll()
        object_id=self.current.object_id if self.current else None
        decision=self.policy.update(self.fact,object_id=object_id,now_ns=meta['now_ns'])
        return dict(fact=self.fact,target=self.current,roi=roi,decision=decision)

    def request_name(self, rgb, roi):
        if self.current:
            return self.namer.submit(self.current,rgb,roi,self.fact['sourceRef'])
        return False

    def query(self, now_ns):
        fresh=bool(self.fact and self.fact['status']=='blocked' and
                   self.fact['observedNs']<=now_ns<self.fact['deadlineNs'])
        return self.namer.query(self.current,observation_fresh=fresh)

    def invalidate(self):
        self.visible=None
        self.current=None
        self.fact=None
        self.namer.observe(None)

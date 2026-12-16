"""失跟时保留一张近期清楚且已定位的真实画面，供扫描时找回同处视野。"""
from collections import deque
import json
import math
import cv2
import numpy as np


class ReturnView:
    def __init__(self,folder):
        self.folder=folder;self.samples=deque(maxlen=9);self.last_sample=-1e20
        self.lost_start=None;self.lost_frames=0;self.good_streak=0;self.episode=None;self.number=0
        self.last_stamp=None;self.last_frame=None

    def persist(self,phase,frame,stamp):
        item=dict(self.episode,phase=phase,frame=frame,stamp_s=stamp)
        target=self.folder/'return-state.json';temp=target.with_suffix('.partial')
        temp.write_text(json.dumps(item,ensure_ascii=False),encoding='utf8');temp.replace(target)
        with (self.folder/'return-events.jsonl').open('a',encoding='utf8') as log:
            log.write(json.dumps(item,ensure_ascii=False)+'\n')

    def observe(self,row,color,depth):
        stamp=row['source_stamp_s'];frame=row['frame'];self.last_stamp=stamp;self.last_frame=frame
        if not row['tracking']:
            self.good_streak=0
            if self.lost_start is None:self.lost_start=(frame,stamp)
            self.lost_frames+=1
            if self.episode is None and self.lost_frames>=3 and stamp-self.lost_start[1]>=.14 and self.samples:
                self.number+=1
                recent=[p for p in self.samples if self.lost_start[1]-p['stamp_s']<=3.]
                best=max(recent or [self.samples[-1]],key=lambda p:p['quality']+.20*(p['stamp_s']-self.lost_start[1]))
                name=f'return-{self.number}.jpg';(self.folder/name).write_bytes(best['jpeg'])
                self.episode=dict(episode=self.number,reference_frame=best['frame'],reference_stamp_s=best['stamp_s'],
                    reference_inliers=best['inliers'],reference_depth_fraction=best['depth_fraction'],image=name,
                    first_lost_frame=self.lost_start[0],first_lost_stamp_s=self.lost_start[1])
                self.persist('searching',frame,stamp)
            return
        if self.episode is not None:
            self.good_streak+=1
            if self.good_streak<3:return
            self.persist('tracking_again',frame,stamp);self.episode=None;self.samples.clear()
        self.lost_start=None;self.lost_frames=0;self.good_streak=0
        if row.get('inliers',0)<35 or stamp-self.last_sample<.30:return
        self.last_sample=stamp
        thumb=cv2.resize(color,(160,90),interpolation=cv2.INTER_AREA);gray=cv2.cvtColor(thumb,cv2.COLOR_BGR2GRAY)
        fraction=float(np.mean(depth[::5,::5]>.25));exposure=np.mean((gray>12)&(gray<247))
        sharp=float(cv2.Laplacian(gray,cv2.CV_32F).var())
        if fraction<.08 or exposure<.20 or sharp<4:return
        ok,jpeg=cv2.imencode('.jpg',color,[cv2.IMWRITE_JPEG_QUALITY,86])
        if ok:self.samples.append(dict(frame=frame,stamp_s=stamp,inliers=row['inliers'],depth_fraction=fraction,
                      quality=math.log1p(sharp)+fraction+.25*exposure,jpeg=jpeg.tobytes()))

    def close(self):
        if self.episode is not None:self.persist('ended_while_lost',self.last_frame,self.last_stamp)

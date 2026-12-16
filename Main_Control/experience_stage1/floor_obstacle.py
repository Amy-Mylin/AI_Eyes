"""阶段一站定观察：用当前深度拟合地面，寻找中央高出地面的有限实体。"""
from collections import deque

import cv2
import numpy as np


class FloorObstacle:
    def __init__(self, intrinsics):
        self.intrinsics = intrinsics
        self.history = deque(maxlen=3)
        self.identity = None
        self.last_stamp = None

    def candidate(self, raw, scale, *, all_surfaces=False):
        # 以原图每四个像素采一点，坐标和测距仍用当前相机内参。
        step = 4
        yy, xx = np.mgrid[:raw.shape[0]:step, :raw.shape[1]:step]
        depth = raw[::step, ::step].astype(np.float32) * scale
        valid = (depth >= .30) & (depth <= 6.0)
        intr = self.intrinsics
        points = np.stack(((xx-intr['cx'])*depth/intr['fx'],
                           (yy-intr['cy'])*depth/intr['fy'], depth), axis=-1)
        sample = points[::3, ::3][(valid & (yy > 250))[::3, ::3]]
        if len(sample) < 90:
            return None
        # 只接受下半视野内左右均有支持的地面，排除竖墙。
        triples = sample[np.random.default_rng(37).integers(len(sample), size=(192, 3))]
        normals = np.cross(triples[:, 1]-triples[:, 0], triples[:, 2]-triples[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        normals *= np.where(normals[:, 1:2] < 0, -1, 1)
        offsets = (triples[:, 0]*normals).sum(axis=1)
        plausible = (normals[:, 1] > .5) & (abs(normals[:, 0]) < .22) & (offsets > .55) & (offsets < 2.2)
        if not plausible.any():
            return None
        normals, offsets = normals[plausible], offsets[plausible]
        residuals = np.einsum('ij,kj->ik', sample, normals)-offsets
        votes = np.abs(residuals) < .045
        best = (votes.sum(axis=0) - (residuals > .12).sum(axis=0)).argmax()
        support = sample[votes[:, best]]
        if len(support) < max(70, .16*len(sample)) or not (
            (support[:, 0] < -.18).sum() >= 12 and (support[:, 0] > .18).sum() >= 12):
            return None
        height = offsets[best] - np.einsum('ijk,k->ij', points, normals[best])
        protrudes = valid & (height > .09) & (height < 1.6) & (depth < 4)
        # 不把两侧整面墙、立柱、触边背景当成中央独立物体。
        mask = cv2.morphologyEx(protrudes.astype('uint8'), cv2.MORPH_CLOSE,
                                np.ones((3,3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for index, (x,y,w,h,area) in enumerate(stats[1:],1):
            if area < 24 or w < 4 or h < 4 or x < 2 or x+w >= mask.shape[1]-1 or y < 2:
                continue
            members = (labels == index) & protrudes
            middle = members & (xx >= intr['cx']-46) & (xx <= intr['cx']+46)
            if not all_surfaces and middle.sum() < 16:
                continue
            z = depth[members]
            near, far = np.quantile(z, [.05,.95])
            if far-near > 1.1 or np.quantile(height[members],.10) > .75:
                continue
            candidates.append(dict(bbox=[int(v)*step for v in (x,y,x+w,y+h)],
                axialDistanceM=float(np.median(z)), depthBandM=[float(near-.03),float(far+.03)],
                areaPixels=int(members.sum())*step**2, floorSupport=int(len(support))))
            if all_surfaces:
                candidates[-1]['points'] = points[members]
        if all_surfaces:
            return candidates
        return min(candidates,key=lambda c:c['axialDistanceM'],default=None)

    def update(self, fact, raw, scale):
        stamp = fact['observedNs']
        identity = (fact['session'], fact['sourceEpoch'])
        if (identity != self.identity or self.last_stamp is None or stamp is None
                or not 0 < stamp-self.last_stamp < 500_000_000):
            self.history.clear()
        self.identity, self.last_stamp = identity, stamp
        if 'validFraction' not in fact or fact['status']=='blocked':
            self.history.clear()
            return fact
        candidate = self.candidate(raw, scale)
        self.history.append((stamp,candidate))
        if (candidate is None or len(self.history)<3 or stamp-self.history[0][0]>=500_000_000):
            return fact
        a,b,c,d = candidate['bbox']
        for _, previous in self.history:
            if previous is None or abs(previous['axialDistanceM']-candidate['axialDistanceM'])>.18:
                return fact
            x,y,r,s=previous['bbox']
            overlap=max(0,min(c,r)-max(a,x))*max(0,min(d,s)-max(b,y))
            if overlap < .45*max((r-x)*(s-y),(c-a)*(d-b)):
                return fact
        return fact | candidate | dict(status='blocked',clearConfirmed=False,
            reason='连续三帧中央区域出现高于当前地面的独立物体',method='floor_obstacle')

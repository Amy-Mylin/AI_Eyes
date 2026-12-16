"""近物检查的近地、缺测、时效及已保存真帧对照。"""
from pathlib import Path
from zipfile import ZipFile
import json
import unittest

import cv2
import numpy as np
from front_surface import FrontSurface


ROOT=Path(__file__).resolve().parents[1]


class FrontSurfaceTests(unittest.TestCase):
    def frame(self, monitor, raw, seq, **kwargs):
        args=dict(session='test',epoch=1,seq=seq,sdk_frame=seq,
                  observed_ns=seq*70_000_000,now_ns=seq*70_000_000+1_000_000)
        args.update(kwargs)
        return monitor.observe(raw,.001,**args)

    def test_close_flat_floor_is_not_a_protruding_front_surface(self):
        monitor=FrontSurface()
        raw=np.full((480,640),800,dtype=np.uint16)
        for seq in range(1,5):self.assertEqual(self.frame(monitor,raw,seq)['status'],'unknown')

    def test_current_protrusion_requires_three_independent_overlapping_frames(self):
        monitor=FrontSurface()
        raw=np.full((480,640),2400,dtype=np.uint16)
        raw[205:275,300:350]=800
        self.assertEqual(self.frame(monitor,raw,1)['status'],'unknown')
        self.assertEqual(self.frame(monitor,raw,2)['status'],'unknown')
        out=self.frame(monitor,raw,3)
        self.assertEqual(out['status'],'blocked')
        self.assertAlmostEqual(out['axialDistanceM'],.8)
        self.assertFalse(out['movementPermission'])
        repeated=self.frame(monitor,raw,4,sdk_frame=3)
        self.assertEqual(repeated['status'],'unknown')
        self.assertEqual(self.frame(monitor,raw,5)['status'],'unknown')

    def test_zero_side_missing_and_expired_frames_do_not_confirm(self):
        monitor=FrontSurface()
        for seq in range(1,4):
            raw=np.full((480,640),2500,dtype=np.uint16)
            raw[180:310,280:368]=700
            raw[110:455,180:225]=0
            self.assertEqual(self.frame(monitor,raw,seq)['status'],'unknown')
        expired=self.frame(monitor,raw,4,now_ns=4*70_000_000+500_000_000)
        self.assertEqual(expired['status'],'unknown')

    def test_small_moving_near_surface_cannot_vote_for_clear(self):
        monitor=FrontSurface()
        for seq,left in enumerate((282,304,326),1):
            raw=np.full((480,640),2400,dtype=np.uint16)
            raw[420:450,left:left+22]=900
            # 近块不足全窗10%，且三帧不重叠；不能因此报“已离开”。
            result=self.frame(monitor,raw,seq)
        self.assertEqual(result['status'],'unknown')
        self.assertFalse(result['clearConfirmed'])

    def test_thin_pole_and_persistent_blind_strip_veto_clear(self):
        for x, width, y, height, value in ((316,10,170,150,800), (309,30,110,345,0),
                                           (321,1,200,100,0), (306,15,215,15,0)):
            with self.subTest(width=width, value=value):
                monitor = FrontSurface()
                raw = np.full((480,640), 2000, dtype=np.uint16)
                raw[y:y+height,x:x+width] = value
                for seq in range(1,4):
                    out = self.frame(monitor,raw,seq)
                self.assertEqual(out['status'],'unknown')
                self.assertFalse(out['movementPermission'])

    def test_complete_far_view_remains_clear(self):
        monitor = FrontSurface()
        far = np.full((480,640), 2000, dtype=np.uint16)
        for seq in range(1,4):
            result = self.frame(monitor,far,seq)
        self.assertEqual(result['status'],'clear')
        self.assertFalse(result['movementPermission'])

    def test_stored_225_native_frames_match_reviewed_limits(self):
        meta={}
        with (ROOT/'results/recovery_prepare_20261114/near_ground_batch/events.jsonl').open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                if row.get('kind')=='source':scale=row['depthScaleM']
                if row.get('kind')=='observation':meta[row['seq']]=row
        with ZipFile(ROOT/'results/recovery_ground_20261114/ground/frozen225_z16.zip') as z:
            for first,last,expected in [(1713,1787,0),(3155,3229,73),(4579,4653,0)]:
                monitor=FrontSurface();blocked=0
                for seq in range(first,last+1):
                    old=meta[seq];stamp=old['observedNs']
                    raw=cv2.imdecode(np.frombuffer(z.read(f'{seq:06d}.png'),dtype=np.uint8),-1)
                    result=monitor.observe(raw,scale,session=old['session'],epoch=old['sourceEpoch'],seq=seq,
                        sdk_frame=old['original']['depthFrame'],observed_ns=stamp,now_ns=stamp+1_000_000)
                    blocked+=result['status']=='blocked'
                self.assertEqual(blocked,expected)


if __name__=='__main__':unittest.main()

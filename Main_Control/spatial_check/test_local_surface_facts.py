"""局部测距的异常源、镜头移动和既有真实45帧字段回归。"""
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from local_surface_facts import LocalSurfaceFacts


HERE=Path(__file__).resolve().parent
CAPTURE=HERE/'results'/'passage_20261113T081304Z_fa6170'
RECORDED=HERE/'results'/'recovery_runtime_20261113'/'recorded_local_facts.json'
INTRINSICS={'fx':384.1252136230469,'fy':384.1252136230469,
            'cx':323.56793212890625,'cy':245.9020538330078}


class LocalSurfaceFactsTest(unittest.TestCase):
    def setUp(self):
        self.model=LocalSurfaceFacts()
        self.raw=np.full((480,640),1000,dtype=np.uint16)

    def observe(self, seq, **changes):
        args=dict(raw=self.raw,scale=.001,intrinsics=INTRINSICS,
                  session='trial',epoch=1,seq=seq,
                  observed_ns=seq*100_000_000,now_ns=seq*100_000_000+10_000_000)
        args.update(changes)
        return self.model.observe(**args)

    def test_three_consecutive_fresh_frames_required(self):
        self.assertEqual(self.observe(1),[])
        self.assertEqual(self.observe(2),[])
        self.assertEqual(len(self.observe(3)),3)
        self.assertEqual(self.observe(4,now_ns=900_000_000),[])
        self.assertEqual(self.observe(5),[])
        self.assertEqual(self.observe(6),[])
        self.assertEqual(len(self.observe(7)),3)

    def test_seq_gap_and_movement_clear_history(self):
        self.observe(1)
        self.observe(2)
        self.assertEqual(self.observe(4),[])
        self.assertEqual(self.observe(5),[])
        self.assertEqual(len(self.observe(6)),3)
        self.assertEqual(self.observe(7,camera_moved=True),[])
        self.assertEqual(self.observe(8),[])
        self.assertEqual(len(self.observe(9)),3)

    def test_old_epoch_cannot_poison_current_epoch_history(self):
        self.observe(1)
        self.observe(2)
        self.assertEqual(self.observe(1,epoch=2),[])
        self.assertEqual(self.observe(2,epoch=2),[])
        self.assertEqual(self.observe(10,epoch=1),[])
        facts=self.observe(3,epoch=2)
        self.assertEqual(len(facts),3)
        self.assertTrue(all(f['epoch']==2 for f in facts))

    def test_invalid_input_clears_history_without_fact(self):
        self.observe(1)
        self.observe(2)
        cases=[
            {'scale':float('nan')},
            {'scale':0},
            {'intrinsics':dict(INTRINSICS,fx=0)},
            {'intrinsics':dict(INTRINSICS,fy=float('inf'))},
            {'intrinsics':dict(INTRINSICS,cx=800)},
            {'intrinsics':dict(INTRINSICS,width=320)},
            {'raw':np.zeros((20,20),dtype=np.uint16)},
            {'raw':np.full((480,640),float('nan'))},
        ]
        for i,bad in enumerate(cases,3):
            with self.subTest(bad=bad.keys()):
                self.assertEqual(self.observe(i,**bad),[])
        self.assertEqual(self.observe(10),[])
        self.assertEqual(self.observe(11),[])
        self.assertEqual(len(self.observe(12)),3)

    def test_sparse_support_does_not_become_stable(self):
        sparse=self.raw.copy()
        sparse[:]=0
        for x0,y0,x1,y1 in LocalSurfaceFacts.WINDOWS.values():
            sparse[y0:y1,x0:x0+10]=1000
        for seq in (1,2,3,4):
            self.assertEqual(self.observe(seq,raw=sparse),[])

    def test_far_slant_distance_is_not_reported_as_five_meters(self):
        far=np.full((480,640),4900,dtype=np.uint16)
        intrinsics={'fx':300,'fy':300,'cx':320,'cy':228}
        for seq in (1,2):
            self.assertEqual(self.observe(seq,raw=far,intrinsics=intrinsics),[])
        facts=self.observe(3,raw=far,intrinsics=intrinsics)
        self.assertNotIn('left',{f['side'] for f in facts})
        self.assertTrue(all(f['distanceM']<5.5 for f in facts))

    def test_recorded_45_frames_keep_all_fields(self):
        with (CAPTURE/'result.json').open(encoding='utf-8') as handle:
            recording=json.load(handle)
        with RECORDED.open(encoding='utf-8') as handle:
            expected=json.load(handle)
        session=CAPTURE.name
        output=[]
        for seq,frame in enumerate(recording['phases'][0]['frames'],1):
            raw=cv2.imread(str(CAPTURE/frame['file']),cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(raw)
            observed=frame['observedNs']
            output.extend(self.model.observe(raw,recording['scale_m'],
                recording['intrinsics'],session=session,epoch=1,seq=seq,
                observed_ns=observed,now_ns=observed+10_000_000))
        self.assertEqual(len(recording['phases'][0]['frames']),45)
        self.assertEqual(output,expected)


if __name__=='__main__':
    unittest.main()

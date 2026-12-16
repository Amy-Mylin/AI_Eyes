"""深度分割暂时不稳时，新画面/新深度继续支持实体；失效即撤销。"""
import unittest
import numpy as np
from stage1_core import StageOne


class Monitor:
    def __init__(self):self.number=0
    def observe(self, raw, scale, **meta):
        self.number+=1
        return dict(status='blocked' if self.number==1 else 'unknown',sourceRef=str(meta['seq']),
                    observedNs=meta['observed_ns'],deadlineNs=meta['observed_ns']+500_000_000,
                    session=meta['session'],sourceEpoch=meta['epoch'],bbox=[10,10,30,30],
                    axialDistanceM=1.0,validFraction=1.0)


class Namer:
    def observe(self,target):pass
    def poll(self):pass


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.core=StageOne(Monitor(),Namer())
        self.raw=np.full((50,50),1000,np.uint16)
        self.rgb=np.full((50,50,3),80,np.uint8)
        self.observe(1,self.raw,self.rgb)
    def observe(self,seq,raw,rgb):
        return self.core.observe(raw,rgb,.001,dict(session='test',epoch=1,seq=seq,sdk_frame=seq,
            observed_ns=seq*70_000_000,now_ns=seq*70_000_000),lambda f:[5,5,40,40])
    def test_new_sources_continue_visible_object(self):
        result=self.observe(2,self.raw,self.rgb)
        self.assertEqual(result['fact']['status'],'blocked')
        self.assertEqual(result['fact']['sourceRef'],'2')
        self.assertEqual(result['fact']['anchorSourceRef'],'1')
    def test_depth_change_rejects(self):
        self.assertEqual(self.observe(2,self.raw*2,self.rgb)['fact']['status'],'unknown')
    def test_appearance_change_rejects(self):
        self.assertEqual(self.observe(2,self.raw,np.full_like(self.rgb,255))['fact']['status'],'unknown')
    def test_invalidated_anchor_is_gone(self):
        self.core.invalidate()
        self.assertEqual(self.observe(2,self.raw,self.rgb)['fact']['status'],'unknown')

    def test_missing_rgb_correspondence_is_unknown_not_obstacle_or_clear(self):
        core=StageOne(Monitor(),Namer())
        result=core.observe(self.raw,self.rgb,.001,dict(session='test',epoch=1,seq=1,
            sdk_frame=1,observed_ns=70_000_000,now_ns=70_000_000),lambda f:None)
        self.assertEqual(result['fact']['status'],'unknown')
        self.assertFalse(result['fact']['clearConfirmed'])
        self.assertIsNone(result['target'])
        self.assertIsNone(result['decision']['text'])


if __name__=='__main__':unittest.main()

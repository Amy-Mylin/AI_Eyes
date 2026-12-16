"""后台慢响应、换物、失证与超时的定向回归。模型替身仅验证调度。"""
import threading
import time
import unittest

import numpy as np

from object_naming import ObjectNamer, Target, parse_name
from policy import NoticePolicy


class SlowClient:
    def __init__(self, text='["箱子"]'):
        self.release = threading.Event()
        self.text = text

    def complete(self, *args, **kwargs):
        if not self.release.wait(1):
            raise TimeoutError('bounded fake')
        return self.text


class NamingTests(unittest.TestCase):
    def setUp(self):
        self.client = SlowClient()
        self.clock = [0.0]
        self.namer = ObjectNamer(self.client, '', clock=lambda:self.clock[0])
        self.target = Target('s',1,'one',1)
        self.rgb = np.zeros((48,48,3),np.uint8)

    def tearDown(self):
        self.client.release.set()
        self.namer.close()

    def submit(self):
        return self.namer.submit(self.target,self.rgb,[0,0,48,48],'original-1')

    def finish(self):
        self.client.release.set()
        self.namer.future.result(timeout=1)
        return self.namer.poll()

    def test_first_notice_does_not_wait(self):
        self.submit()
        fact=dict(session='s',sourceEpoch=1,sourceRef='f',observedNs=1,deadlineNs=100,status='blocked')
        value=NoticePolicy().update(fact,object_id='one',now_ns=1)
        self.assertEqual(value['text'],'前方有障碍物。')
        self.assertFalse(self.namer.future.done())

    def test_once_and_query(self):
        self.assertTrue(self.submit())
        self.assertFalse(self.submit())
        self.finish()
        self.assertEqual(self.namer.query(self.target,observation_fresh=True),'看起来像箱子。')
        self.assertEqual(self.namer.query(self.target,observation_fresh=False),'当前看不清是什么。')

    def test_replacement_discards(self):
        self.submit()
        self.namer.observe(Target('s',1,'two',2))
        self.assertIsNone(self.finish())
        self.assertFalse(self.namer.log[-1]['accepted'])

    def test_disappearance_cannot_revive(self):
        self.submit()
        self.namer.observe(None)
        self.namer.observe(self.target)
        self.assertIsNone(self.finish())

    def test_expired_discards(self):
        self.submit()
        self.clock[0] = 6.0
        self.assertIsNone(self.finish())

    def test_explicit_query_can_refresh_expired_name(self):
        self.submit()
        self.finish()
        self.clock[0]=6.0
        self.assertFalse(self.submit())
        self.assertTrue(self.namer.submit(self.target,self.rgb,[0,0,48,48],'new-frame',user_query=True))
        self.finish()
        self.assertEqual(self.namer.query(self.target,observation_fresh=True),'看起来像箱子。')

    def test_unrecognizable_and_bad_shape(self):
        for text in ['["看不清"]','["可能是箱子"]','["标签"]','["椅子","箱子"]','{"name":"椅子"}','椅子']:
            self.assertIsNone(parse_name(text))

    def test_call_failure_is_unknown(self):
        self.client.text='not json'
        self.submit()
        value=self.finish()
        self.assertIsNone(value['name'])


if __name__=='__main__':
    unittest.main()

"""同帧局部事实、风险优先和补看句的播放顺序回归。"""
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import recovery_runtime

from classroom_runner import Session
from recovery_runtime import RecoveryRuntime


class Player:
    def __init__(self):
        self.lock=RLock()
        self.active_key=self.pending=self.resolving=None
        self.requests=[]
        self.cancels=[]

    def request(self,phrase,epoch,seq,deadline):
        self.requests.append((phrase,seq))

    def cancel(self,reason,**kwargs):
        self.cancels.append(reason)

    def rearm(self,*args):
        return True

    def expire(self,*args):
        pass


def runtime():
    player=Player()
    value=RecoveryRuntime(sensor=None,rs=None,intrinsics={},scale=.001,
        session='test',epoch=1,record=lambda _:None,player=player)
    return value,player


class RuntimeTests(unittest.TestCase):
    def test_one_risk_episode_replays_only_after_confirmed_release(self):
        value,player=runtime()
        def speak(seq,status,kind=None):
            value._speech({'state':'unknown'},
                          {'nearGround':{'status':status},'cueKind':kind},[],seq,seq+100)
        speak(1,'blocked','ground_blocked')
        value.audio_event({'sourceEpoch':1,'sourceSeq':1,'state':'completed','phrase':'ground_blocked'})
        for seq in range(2,22):
            speak(seq,'blocked' if seq%3 else 'unknown')
        self.assertEqual([x for x in player.requests if x[0]=='ground_blocked'],
                         [('ground_blocked',1)])
        for seq in range(22,27):
            speak(seq,'clear','ground_restored' if seq==22 else None)
        speak(27,'blocked','ground_blocked')
        self.assertEqual([x for x in player.requests if x[0]=='ground_blocked'],
                         [('ground_blocked',1),('ground_blocked',27)])

    def test_other_emergency_survives_ground_release(self):
        value,player=runtime()
        value._speech({'state':'unknown'}, {'nearGround':{'status':'blocked'}},[],1,100)
        value._speech({'state':'blocked','gap_evidence':{'reason':'occlusion'}},
                      {'nearGround':{'status':'unknown'}},[],2,100)
        player.active_key=('blocked',1,2,100,0)
        for seq in range(3,8):
            value._speech({'state':'blocked','gap_evidence':{'reason':'occlusion'}},
                          {'nearGround':{'status':'clear'}},[],seq,100)
        self.assertNotIn('连续新帧确认凸起已离开',player.cancels)
        self.assertIn(('blocked',7),player.requests)

    def test_interrupted_risk_has_one_stable_retry(self):
        value,player=runtime()
        for seq in range(1,21):
            value._speech({'state':'unknown'}, {'nearGround':{'status':'blocked'}},[],seq,100)
            if seq==1:
                value.audio_event({'sourceEpoch':1,'sourceSeq':1,
                                   'state':'cancelled','phrase':'ground_blocked'})
        self.assertEqual([x for x in player.requests if x[0]=='ground_blocked'],
                         [('ground_blocked',1),('ground_blocked',8)])

    def test_partial_clear_keeps_current_distance_but_starts_no_flat_phrase(self):
        value,player=runtime()
        value.active_phrase='surface_center_1'
        fact=[{'side':'center','distanceM':.96}]
        value._speech({'state':'unknown'},
                      {'nearGround':{'status':'clear'},'cueKind':'ground_seen'},fact,1,100)
        self.assertEqual(player.requests,[('surface_center_1',1)])
        value._speech({'state':'unknown'},
                      {'nearGround':{'status':'clear'},'cueKind':None},fact,2,100)
        self.assertEqual(player.requests[-1],('surface_center_1',2))
        self.assertNotIn(('ground_seen',1),player.requests)

    def test_missing_fact_or_cleared_risk_does_not_renew_old_audio(self):
        value,player=runtime()
        state={'cueKind':None}
        value._speech({'state':'unknown'},state,[{'side':'left','distanceM':1.1}],1,100)
        value._speech({'state':'unknown'},state,[],2,100)
        value._speech({'state':'blocked','gap_evidence':{'reason':'occlusion'}},state,[],3,100)
        value._speech({'state':'unknown'},state,[],4,100)
        self.assertEqual(player.requests,[('surface_left_1',1),('blocked',3)])
        self.assertEqual(len(player.cancels),2)

    def test_control_confirmation_then_complete_ordinary_cues(self):
        value,player=runtime()
        player.active_key=('started',1,0,None,0)
        value._speech({'state':'unknown'},{'cueKind':'automatic_retry'},[],1,100)
        self.assertEqual(player.requests,[])
        player.active_key=None
        value._speech({'state':'unknown'},{'cueKind':None},[],2,100)
        value._speech({'state':'unknown'},{'cueKind':'look'},[],3,100)
        self.assertEqual(player.requests,[('checking',2),('checking',3)])
        value.audio_event({'sourceEpoch':1,'sourceSeq':3,'state':'completed','phrase':'checking'})
        value._speech({'state':'unknown'},{'cueKind':None},[],4,100)
        self.assertEqual(player.requests[-1],('look_down',4))
        value._speech({'state':'blocked','gap_evidence':{'reason':'occlusion'}},
                      {'cueKind':None},[],5,100)
        self.assertEqual(player.requests[-1],('blocked',5))

    def test_old_view_receipt_cannot_complete_current_prompt(self):
        value,_=runtime()
        value.view_sequence_floor=10
        value.audio_event({'sourceEpoch':1,'sourceSeq':9,'state':'completed','phrase':'checking'})
        self.assertNotIn('checking',value.completed)
        value.audio_event({'sourceEpoch':1,'sourceSeq':10,'state':'completed','phrase':'checking'})
        self.assertIn('checking',value.completed)

    def test_failed_parameter_restore_still_stops_camera(self):
        session=object.__new__(Session)
        calls=[]
        def fail():
            raise RuntimeError('restore failed')
        session.recovery_runtime=SimpleNamespace(close=fail)
        session.pipe=SimpleNamespace(stop=lambda:calls.append('stopped'))
        with self.assertRaises(RuntimeError):
            session.close_source()
        self.assertEqual(calls,['stopped'])
        self.assertIsNone(session.pipe)
        self.assertIsNone(session.recovery_runtime)

    def test_settled_frame_with_current_obstacle_keeps_risk_cue(self):
        value,player=runtime()
        stamp=1_000_000_000
        ground={'status':'blocked','sourceRef':'test:epoch1:1',
                'observedNs':stamp,'deadlineNs':stamp+500_000_000}
        value.ground=SimpleNamespace(observe=lambda *a,**k:dict(ground),clear=lambda:None)
        value.view_state={'moving':False,'changed':False,'settled':True,'associationReliable':True}
        row={'state':'unknown','candidate':None,'text':''}
        with patch.object(value,'_motion',return_value=False), patch.object(
                recovery_runtime.time,'monotonic_ns',return_value=stamp+10_000_000):
            result=value.observe(np.full((480,640),1000,dtype=np.uint16),None,row,
                                 seq=1,observed_ns=stamp,sdk_frame=1)
        self.assertEqual(result['cueKind'],'ground_blocked')
        self.assertEqual(player.requests,[('ground_blocked',1)])
        self.assertTrue(result['stopRequired'])


if __name__=='__main__':
    unittest.main()

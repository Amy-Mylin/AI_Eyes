"""验收入口的目标关联、证据撤销、控制协议和无设备待机检查。"""
import asyncio
from pathlib import Path
import time
import unittest

import numpy as np

from contract_output import ContractOutput
from target_tracking import TargetTracker


def fact(t=1_000_000_000,status='blocked'):
    return dict(session='s',sourceEpoch=1,observedNs=t,deadlineNs=t+500_000_000,
                axialDistanceM=1.0,status=status,sourceRef=f's:{t}')


class TrackerTests(unittest.TestCase):
    def test_stable_and_replacement(self):
        tracker=TargetTracker();one=np.full((50,50,3),30,np.uint8)
        a=tracker.update(fact(),one,[0,0,50,50],1_000_000_000)
        b=tracker.update(fact(1_100_000_000),one,[0,0,50,50],1_100_000_000)
        c=tracker.update(fact(1_200_000_000),np.full_like(one,230),[0,0,50,50],1_200_000_000)
        self.assertEqual(a,b)
        self.assertNotEqual(a.object_id,c.object_id)

    def test_lost_then_reacquired_invalidates_name_generation(self):
        tracker=TargetTracker();rgb=np.zeros((50,50,3),np.uint8)
        a=tracker.update(fact(),rgb,[0,0,50,50],1_000_000_000)
        self.assertIsNone(tracker.update(fact(1_100_000_000,'unknown'),rgb,None,1_100_000_000))
        b=tracker.update(fact(1_200_000_000),rgb,[0,0,50,50],1_200_000_000)
        self.assertEqual(a.object_id,b.object_id)
        self.assertNotEqual(a.generation,b.generation)

    def test_stale_rejects(self):
        tracker=TargetTracker()
        self.assertIsNone(tracker.update(fact(),np.zeros((50,50,3),np.uint8),[0,0,50,50],2_000_000_000))

    def test_current_anchor_support_does_not_split_on_depth_median_noise(self):
        tracker=TargetTracker();rgb=np.zeros((50,50,3),np.uint8)
        first=fact();first['sourceRef']='anchor'
        a=tracker.update(first,rgb,[0,0,50,50],1_000_000_000)
        current=dict(fact(1_100_000_000),axialDistanceM=1.22,
                     anchorSourceRef='anchor',method='current_visible_rgbd_support')
        b=tracker.update(current,rgb,[0,0,50,50],1_100_000_000)
        self.assertEqual(a,b)
        current.update(observedNs=1_200_000_000,deadlineNs=1_700_000_000)
        replacement=tracker.update(current,np.full_like(rgb,230),[0,0,50,50],1_200_000_000)
        self.assertNotEqual(a.object_id,replacement.object_id)

    def test_new_anchor_does_not_bypass_distance_change(self):
        tracker=TargetTracker();rgb=np.zeros((50,50,3),np.uint8)
        a=tracker.update(fact(),rgb,[0,0,50,50],1_000_000_000)
        changed=dict(fact(1_100_000_000),axialDistanceM=1.3,
                     anchorSourceRef='different',method='current_visible_rgbd_support')
        b=tracker.update(changed,rgb,[0,0,50,50],1_100_000_000)
        self.assertNotEqual(a.object_id,b.object_id)


class FakeClient:
    instance_id='test'
    clock_id='test-clock'
    evidence_mode='live'
    def __init__(self):self.sent=[]
    async def publish(self,messages):self.sent.extend(messages)


class OutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_ordinary_answer_does_not_use_camera_deadline_or_replay(self):
        client=FakeClient();out=ContractOutput(client,lambda x:None)
        answer=dict(text='我是小鹿。',key=('scene','question-1','我是小鹿。'),source='voice_only')
        await out.maintain_dialogue(answer)
        event=out.active['id']
        await out.maintain_dialogue(answer)
        self.assertEqual(out.active['id'],event)
        self.assertTrue(client.sent[-1]['data']['refresh'])
        await out.receipt(dict(data=dict(source_event_id=event,state='completed')))
        self.assertEqual(await out.maintain_dialogue(answer),'completed')
        count=len(client.sent)
        self.assertEqual(await out.maintain_dialogue(answer),'completed')
        self.assertEqual(len(client.sent),count)

    async def test_cancelled_answer_is_terminal_not_infinite_retry(self):
        client=FakeClient();out=ContractOutput(client,lambda x:None)
        answer=dict(text='回答',key=('scene','question-2'),source='voice_only')
        await out.maintain_dialogue(answer)
        await out.receipt(dict(data=dict(source_event_id=out.active['id'],state='cancelled')))
        self.assertEqual(await out.maintain_dialogue(answer),'cancelled')
        count=len(client.sent)
        self.assertEqual(await out.maintain_dialogue(answer),'cancelled')
        self.assertEqual(len(client.sent),count)
    async def test_expired_first_event_does_not_become_refresh(self):
        client=FakeClient();out=ContractOutput(client,lambda x:None)
        now=time.monotonic_ns()
        old=dict(observedNs=now-600_000_000,deadlineNs=now-100_000_000,sourceRef='old')
        self.assertEqual(await out.maintain('当前看不清前方。','one',old),'stale')
        self.assertIsNone(out.active)
        fresh=dict(observedNs=now,deadlineNs=now+500_000_000,sourceRef='new')
        await out.maintain('前方有障碍物。','one',fresh)
        self.assertNotIn('refresh',client.sent[-1]['data'])

    async def test_client_drop_race_retries_as_new_event(self):
        client=FakeClient();client.drop=True
        client.was_never_dispatched=lambda event_id,message_id:client.drop
        out=ContractOutput(client,lambda x:None)
        now=time.monotonic_ns()
        fact=dict(observedNs=now,deadlineNs=now+500_000_000,sourceRef='frame')
        self.assertEqual(await out.maintain('前方有障碍物。','one',fact),'not_sent')
        self.assertIsNone(out.active)
        client.drop=False
        await out.maintain('前方有障碍物。','one',fact)
        self.assertNotIn('refresh',client.sent[-1]['data'])
        self.assertNotEqual(client.sent[0]['data']['event_id'],client.sent[1]['data']['event_id'])
    async def test_replay_envelope_keeps_mode(self):
        client=FakeClient();client.evidence_mode='replay'
        output=ContractOutput(client,lambda x:None)
        message=output.envelope('guidance.event',{})
        self.assertEqual(message['evidence_mode'],'replay')
        self.assertEqual(message['producer']['role'],'test_fixture')
    async def test_refresh_and_cancel(self):
        client=FakeClient();out=ContractOutput(client,lambda x:None)
        now=time.monotonic_ns()
        f=dict(observedNs=now,deadlineNs=now+500_000_000,sourceRef='frame1')
        await out.maintain('前方有障碍物。','one',f)
        event=client.sent[-1]['data']['event_id']
        f2=dict(f,observedNs=now+1_000_000,deadlineNs=now+501_000_000,sourceRef='frame2')
        await out.maintain(None,'one',f2)
        self.assertEqual(client.sent[-1]['data']['issued_mono_ms'],client.sent[0]['data']['issued_mono_ms'])
        self.assertTrue(client.sent[-1]['data']['refresh'])
        self.assertEqual(client.sent[-1]['data']['event_id'],event)
        await out.cancel('lost')
        self.assertEqual(client.sent[-1]['type'],'output.cancel')
        self.assertEqual(client.sent[-1]['data']['target_event_id'],event)

    async def test_completion_is_explicit(self):
        client=FakeClient();out=ContractOutput(client,lambda x:None)
        now=time.monotonic_ns();f=dict(observedNs=now,deadlineNs=now+500_000_000,sourceRef='f')
        await out.maintain('前方有障碍物。','one',f)
        await out.receipt(dict(data=dict(source_event_id=out.active['id'],state='completed')))
        self.assertEqual(await out.maintain(None,'one',f),'completed')


if __name__=='__main__':unittest.main()

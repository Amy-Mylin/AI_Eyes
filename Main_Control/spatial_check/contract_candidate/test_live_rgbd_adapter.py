"""隔离接缝的假 SDK、假唯一输出回归；不访问相机或声卡。"""
import asyncio
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from live_rgbd_adapter import ContractCaptureSession, LiveCandidateAdapter, preflight


class FakeSource:
    def __init__(self, epoch=1):
        self.session='test'
        self.epoch=epoch
        self.closed=False

    def close(self):
        self.closed=True


class FakeCapture:
    def __init__(self):
        self.session='test'
        self.epoch=1
        self.state='starting'
        self.pipe=None
        self.scale=.001
        self.depth_intrinsics={}
        self.near_ground_profile={'status':'试验参数，非本轮实测安装标定'}
        self.wearable_mode=False
        self.recovery_runtime=None
        self.log=SimpleNamespace(closed=False,close=lambda:None)
        self.steps=0
        self.closed_sources=0
        self.statuses=[]
        self.records=[]

    def record(self, row):
        self.records.append(row)

    def open_capture(self):
        self.pipe=object()
        return object(), object()

    def attach_runtime(self, runtime):
        self.recovery_runtime=runtime

    def next_live(self):
        time.sleep(.05)
        self.steps+=1

    def close_source(self):
        self.pipe=None
        self.closed_sources+=1

    def status(self, state, message):
        self.state=state
        self.statuses.append((state,message))

    def close_log(self):
        self.log.closed=True


class FakeCoordinator:
    def __init__(self):
        self.source=FakeSource()
        self.control=SimpleNamespace(mode='idle',local_observing=False,
            output_connected=False,output_guidance_refresh=True,
            events={},playback={},evidence_sequence=0)
        self.output=SimpleNamespace(close=self.close_output)
        self.runtime=None
        self.pumps=0
        self.ticks=0
        self.output_closed=False

    async def close_output(self):
        self.output_closed=True

    async def connect_output(self):
        self.control.output_connected=True

    async def handle(self, intent):
        action=intent['data']['action']
        mode={'start_guidance':'active_local','pause_guidance':'paused',
              'resume_guidance':'active_local','end_guidance':'idle'}[action]
        self.control.mode=mode
        self.control.local_observing=mode=='active_local'
        if mode in ('paused','idle'):
            self.source.close()
        output=[{'type':'control.result','data':{'accepted':True,'actual_mode':mode}}]
        if action=='end_guidance':
            self.control.events['end-1']={'terminal_confirmed':False}
            output.append({'type':'guidance.event','data':{
                'event_id':'end-1','text':'已结束。'}})
        return output

    async def resume_local_observation(self, intent, **kwargs):
        assert self.source.closed and kwargs['epoch']==2
        self.source=FakeSource(epoch=2)
        self.runtime=object()
        return await self.handle(intent)

    def bind_resumed_source(self, **kwargs):
        assert self.source.closed and kwargs['epoch']==2
        self.source=FakeSource(epoch=2)
        self.runtime=object()
        return self.runtime

    async def pump(self):
        self.pumps+=1
        if 'end-1' in self.control.events and self.pumps>2:
            self.control.events['end-1']['terminal_confirmed']=True
            self.control.playback['end-1:utterance:0']={'state':'completed'}

    async def tick(self):
        self.ticks+=1


def intent(action):
    return {'type':'control.intent','data':{'action':action}}


class LiveAdapterTests(TestCase):
    def test_no_start_preflight_does_not_import_sdk(self):
        self.assertIn('未连接相机',preflight())
        with self.assertRaises(ValueError):
            preflight(start=True)

    def test_open_capture_uses_fake_sdk_without_audio_player(self):
        calls=[]
        sensor=SimpleNamespace(get_depth_scale=lambda:.001)
        device=SimpleNamespace(first_depth_sensor=lambda:sensor)
        profile=SimpleNamespace(get_device=lambda:device,
            get_stream=lambda stream:SimpleNamespace(stream=stream))
        pipe=SimpleNamespace(start=lambda config:profile,
            get_active_profile=lambda:profile,stop=lambda:calls.append('stopped'))
        fake_rs=SimpleNamespace(pipeline=lambda:pipe,config=lambda:SimpleNamespace(
            enable_device=lambda value:calls.append(('device',value)),
            enable_stream=lambda *value:calls.append(('stream',value))),
            stream=SimpleNamespace(depth='depth',color='color'),
            format=SimpleNamespace(z16='z16',rgb8='rgb8'))
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules,{
                'pyrealsense2':fake_rs}),patch('capture.intrinsics_record',
                return_value={'width':640,'height':480}),patch('capture.boot_id',
                return_value='fake-boot'):
            capture=ContractCaptureSession(out_root=Path(folder),ground_profile={'status':'试验参数，非本轮实测安装标定'})
            actual_sensor,actual_rs=capture.open_capture()
            self.assertIs(actual_sensor,sensor)
            self.assertIs(actual_rs,fake_rs)
            self.assertEqual(capture.capture_boot_id,'fake-boot')
            self.assertIsNone(capture.audio)
            self.assertIsNone(capture.recovery_runtime)
            capture.close_source()
            capture.close_log()
        self.assertIn('stopped',calls)

    def test_fake_single_output_pump_pause_new_epoch_and_end_ack(self):
        async def scenario():
            capture, coordinator=FakeCapture(), FakeCoordinator()
            adapter=LiveCandidateAdapter(capture,coordinator,pump_interval_s=.001)
            with patch('producer.make_candidate_runtime',return_value=object()):
                await adapter.start(intent('start_guidance'))
                self.assertIsNotNone(capture.pipe)
                self.assertEqual(capture.state,'calibrating')
                await adapter.step()
                self.assertGreater(coordinator.pumps,1)
                self.assertEqual(capture.steps,1)
                old=coordinator.source
                await adapter.pause(intent('pause_guidance'))
                self.assertTrue(old.closed)
                self.assertIsNone(capture.pipe)
                self.assertFalse(await adapter.step())
                await adapter.resume(intent('resume_guidance'))
                self.assertEqual(capture.epoch,2)
                self.assertIsNot(old,coordinator.source)
                self.assertIsNotNone(capture.pipe)
                await adapter.step()
                outputs,ack=await adapter.end(intent('end_guidance'))
                self.assertTrue(ack['verified'])
                self.assertEqual(ack['state'],'completed')
                self.assertIsNone(capture.pipe)
                await adapter.close()
                self.assertTrue(coordinator.output_closed)
                self.assertTrue(capture.log.closed)
        asyncio.run(scenario())

    def test_rejected_resume_never_reopens_camera(self):
        class RejectingCoordinator(FakeCoordinator):
            async def handle(self, message):
                if message['data']['action']=='resume_guidance':
                    return [{'type':'control.result','data':{
                        'accepted':False,'actual_mode':'paused',
                        'reason_code':'OUTPUT_STOP_UNCONFIRMED'}}]
                return await super().handle(message)

        async def scenario():
            capture, coordinator=FakeCapture(), RejectingCoordinator()
            adapter=LiveCandidateAdapter(capture,coordinator,pump_interval_s=.001)
            with patch('producer.make_candidate_runtime',return_value=object()):
                await adapter.start(intent('start_guidance'))
                await adapter.pause(intent('pause_guidance'))
                closed_before=capture.closed_sources
                out=await adapter.resume(intent('resume_guidance'))
                self.assertFalse(out[0]['data']['accepted'])
                self.assertIsNone(capture.pipe)
                self.assertEqual(capture.closed_sources,closed_before)
                self.assertEqual(capture.epoch,1)
                await adapter.close()

        asyncio.run(scenario())

    def test_original_next_live_saves_fake_sdk_pair_and_metadata(self):
        raw=np.full((480,640),1000,dtype=np.uint16)
        rgb=np.zeros((480,640,3),dtype=np.uint8)
        def frame(data,number):
            return SimpleNamespace(get_data=lambda:data,get_frame_number=lambda:number,
                get_timestamp=lambda:1234.5,get_frame_timestamp_domain=lambda:'fake-global')
        depth,color=frame(raw,7),frame(rgb,8)
        group=SimpleNamespace(get_depth_frame=lambda:depth,get_color_frame=lambda:color)
        groups=iter((group,None))
        capture=object.__new__(ContractCaptureSession)
        capture.pipe=SimpleNamespace(poll_for_frames=lambda:next(groups))
        capture.last_live_poll_ns=None
        capture.last_live_frame_ns=time.monotonic_ns()
        capture.discard_after_poll_gap=False
        capture.last_depth_sdk=None
        capture.observation_recovery=True
        capture.recovery_runtime=SimpleNamespace(view_state={'moving':False},view_changed=False,
            observe=lambda *a,**k:{'cue':None,'localFacts':[],'stopRequired':True,
                                   'footSpaceConfirmed':False})
        capture.monitor=SimpleNamespace(update=lambda *a,**k:{'state':'unknown',
            'text':'待确认','candidate':None},display=SimpleNamespace(withdraw=lambda *a:None))
        capture.source_meta={'depthScaleM':.001}
        capture.scale=.001
        capture.session='test'
        capture.mode='live'
        capture.epoch=1
        capture.seq=0
        capture.state='running'
        capture.last_preview=0
        capture.last_display_state=None
        rows=[]
        capture.record=rows.append
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules,{'pyrealsense2':SimpleNamespace()}),patch('classroom_runner.emit',lambda row: rows.append(row)):
            capture.out=Path(folder)
            capture.next_live()
            self.assertTrue((capture.out/'000001.png').is_file())
            self.assertTrue((capture.out/'000001.jpg').is_file())
        observation=next(row for row in rows if row['kind']=='observation')
        self.assertTrue(any(row.get('kind')=='frame' for row in rows))
        self.assertEqual(observation['original']['depthFrame'],7)
        self.assertEqual(observation['original']['colorFrame'],8)
        self.assertEqual(observation['original']['depthClock'],'fake-global')
        self.assertFalse(observation['movementPermission'])


if __name__=='__main__':
    main()

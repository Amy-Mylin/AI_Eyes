"""流式静音出口的真实计时和取消测试，不访问云端或物理音频。"""
import time
import unittest
import base64
from pathlib import Path
import tempfile
from qwen_realtime import TimedNullSink,session_config,run_turn,clock

class SinkTests(unittest.TestCase):
    def test_stream_drains_by_pcm_duration(self):
        sink=TimedNullSink()
        try:
            start=time.perf_counter()
            for _ in range(10):sink.push(bytes(2400))
            sink.finish()
            elapsed=time.perf_counter()-start
            self.assertGreaterEqual(elapsed,.5)
            self.assertLess(elapsed,.8)
            self.assertEqual([e['state'] for e in sink.events],['started','completed'])
        finally:sink.close()
    def test_cancel_stops_long_queue_and_rejects_late_push(self):
        sink=TimedNullSink()
        try:
            sink.push(bytes(480000));time.sleep(.03)
            start=time.perf_counter();sink.cancel();sink.push(bytes(480000));sink.close()
            self.assertLess(time.perf_counter()-start,.2)
            self.assertFalse(sink.thread.is_alive())
            self.assertNotIn('completed',[e['state'] for e in sink.events])
        finally:
            if sink.thread.is_alive():sink.close()
    def test_manual_and_automatic_modes_are_distinct(self):
        self.assertIsNone(session_config()['turn_detection'])
        self.assertEqual(session_config(True)['turn_detection']['silence_duration_ms'],800)
    def test_missing_visual_usage_rejects_completed_response(self):
        class FakeSession:
            def __init__(self):
                self.rows=iter([
                    {'type':'response.created','response':{'id':'fixture'}},
                    {'type':'response.audio.delta','response_id':'fixture','delta':base64.b64encode(bytes(960)).decode()},
                    {'type':'response.done','response':{'id':'fixture','status':'completed','usage':{'input_tokens_details':{}}}}])
            def send(self,*args,**kwargs):pass
            def wait(self,*args,**kwargs):return None
            def next(self,*args):return next(self.rows),clock()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError,'visual_input_not_confirmed'):
                run_turn(FakeSession(),1,bytes(3200),b'fixture-jpeg',Path(folder))

if __name__=='__main__':unittest.main(verbosity=2)

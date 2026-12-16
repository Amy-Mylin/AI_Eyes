"""计算慢于相机时选最新来源，不把排队旧帧逐个重新计为当前观察。"""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys

from classroom_runner import latest_live_frames,Session


class LatestFramesTests(unittest.TestCase):
    def test_drains_backlog_and_returns_latest_group(self):
        values=iter(['old','middle','new',None])
        pipe=type('Pipe',(),{'poll_for_frames':lambda _:next(values)})()
        self.assertEqual(latest_live_frames(pipe),('new',2))

    def test_no_frames_is_still_empty(self):
        pipe=type('Pipe',(),{'poll_for_frames':lambda _:None})()
        self.assertEqual(latest_live_frames(pipe),(None,0))

    def test_unbounded_backlog_is_withdrawn_instead_of_published_as_fresh(self):
        pipe=type('Pipe',(),{'poll_for_frames':lambda _:'queued'})()
        self.assertEqual(latest_live_frames(pipe),(None,17))

    def test_old_group_after_long_poll_gap_is_not_timestamped_and_published(self):
        depth=SimpleNamespace(get_frame_number=lambda:11)
        group=SimpleNamespace(get_depth_frame=lambda:depth)
        items=iter([group,None])
        session=object.__new__(Session)
        session.pipe=SimpleNamespace(poll_for_frames=lambda:next(items))
        session.last_live_poll_ns=1_000_000_000
        session.last_depth_sdk=10
        session.session='test'
        session.epoch=1
        records=[]
        session.record=records.append
        with patch.dict(sys.modules,{'pyrealsense2':SimpleNamespace()}),patch(
                'classroom_runner.time.monotonic_ns',return_value=1_600_000_000):
            session.next_live()
        self.assertEqual(session.last_depth_sdk,11)
        self.assertEqual(records[-1]['kind'],'source_drop')
        self.assertIn('长停顿',records[-1]['reason'])

    def test_long_gap_latch_survives_a_queue_larger_than_drain_limit(self):
        def group(number):
            return SimpleNamespace(get_depth_frame=lambda:SimpleNamespace(get_frame_number=lambda:number))
        items=iter([group(n) for n in range(11,29)]+[None])
        session=object.__new__(Session)
        session.pipe=SimpleNamespace(poll_for_frames=lambda:next(items))
        session.last_live_poll_ns=1_000_000_000
        session.last_live_frame_ns=1_000_000_000
        session.last_depth_sdk=10
        session.session='test'
        session.epoch=1
        records=[]
        session.record=records.append
        with patch.dict(sys.modules,{'pyrealsense2':SimpleNamespace()}),patch(
                'classroom_runner.time.monotonic_ns',return_value=1_600_000_000):
            session.next_live()
            self.assertTrue(session.discard_after_poll_gap)
            session.next_live()
        self.assertFalse(session.discard_after_poll_gap)
        self.assertEqual(session.last_depth_sdk,28)
        self.assertEqual([r['kind'] for r in records],['source_drop','source_drop'])


if __name__=='__main__':
    unittest.main()

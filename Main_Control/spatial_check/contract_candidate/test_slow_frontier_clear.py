"""同帧慢证只撤匹配的未知前缘，不能撤新快险或真实近碰撞。"""
from concurrent.futures import Future
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
import time
import unittest

from classroom_guidance_runtime import ClassroomGuidanceRuntime


class SlowFrontierClearTest(unittest.TestCase):
    def run_case(self, active_kind, active_seq, *, clear_seq=3, expired=False):
        with TemporaryDirectory() as directory:
            rows = []
            capture = SimpleNamespace(session='s', epoch=1, seq=3,
                out=Path(directory), record=rows.append)
            cancelled = []
            source = SimpleNamespace(closed=False, producer_id='producer',
                clock_id='clock', queue=Queue(), lock=RLock(),
                active_key=(active_kind, 1, active_seq,
                            time.monotonic_ns()+500_000_000, 1),
                cancel=cancelled.append)
            runtime = ClassroomGuidanceRuntime.__new__(ClassroomGuidanceRuntime)
            runtime.closed = False
            runtime.capture = capture
            runtime.source = source
            runtime.last_result = None
            runtime.frontier_snapshot = None
            now_ns = time.monotonic_ns()
            observed_ns = now_ns-5_000_000
            result = {'session_id': 's', 'source_epoch': 1,
                'source_frame_id': 's:epoch1:3', 'observed_ns': observed_ns,
                'evaluated_ns': now_ns, 'pose': {'tracking': 'tracking'},
                'bypass': {'status': 'unknown', 'left': {}, 'right': {}},
                'missing': [], 'movement_permission': False,
                'policy_fact': {'sequence': 3, 'source_epoch': 1},
                'classroom_pose': None, 'config_changed': False,
                'slow_frontier_clear': {'session_id': 's', 'source_epoch': 1,
                    'capture_seq': clear_seq, 'source_frame_id': 's:epoch1:3',
                    'observed_ns': observed_ns,
                    'valid_until_ns': now_ns-1 if expired else now_ns+200_000_000}}
            future = Future()
            future.set_result(result)
            runtime._accept_future(future)
            return cancelled

    def test_same_unknown_frontier_is_withdrawn(self):
        self.assertEqual(len(self.run_case('unknown_frontier', 3)), 1)

    def test_older_slow_frame_cannot_clear_new_fast_risk(self):
        self.assertEqual(self.run_case('unknown_frontier', 4), [])

    def test_real_front_collision_and_expired_clear_are_untouched(self):
        self.assertEqual(self.run_case('front_surface', 3), [])
        self.assertEqual(self.run_case('unknown_frontier', 3, expired=True), [])


if __name__ == '__main__':
    unittest.main()

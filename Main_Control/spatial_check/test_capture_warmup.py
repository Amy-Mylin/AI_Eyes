"""启动初期的重复曝光和帧号回退不能提前结束预热。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from compare_depth_quality import wait_for_exposure


class WarmupTests(unittest.TestCase):
    def test_initial_stable_values_and_counter_restart_are_not_ready(self):
        clock=[0.]
        sequence=iter([3,1,*range(2,40)])

        class Frame:
            def __init__(self,seq):
                self.seq=seq

            def get_frame_number(self):
                return self.seq

            def supports_frame_metadata(self,key):
                return True

            def get_frame_metadata(self,key):
                return 3018

        class Pipe:
            def wait_for_frames(self,timeout):
                clock[0]+=.067
                frame=Frame(next(sequence))
                return SimpleNamespace(get_depth_frame=lambda:frame)

        sdk=SimpleNamespace(frame_metadata_value=SimpleNamespace(actual_exposure=1))
        with patch('compare_depth_quality.time.monotonic',side_effect=lambda:clock[0]):
            rows=wait_for_exposure(Pipe(),sdk)
        self.assertGreaterEqual(rows[-1]['sdkFrame'],30)
        self.assertGreaterEqual(clock[0],2)
        self.assertGreater(len(rows),5)


if __name__=='__main__':
    unittest.main()

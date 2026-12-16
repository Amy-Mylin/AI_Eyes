"""普通合成阻塞时，已核对的停步短句仍能独立取得PCM。"""
from pathlib import Path
from types import SimpleNamespace
from threading import Event, Thread
import unittest

from guidance_tts import GuidanceTts


ASSETS = Path(__file__).resolve().parents[1] / 'spatial_check/assets/observation_recovery_huayan_v1'


class GuidanceTtsTests(unittest.TestCase):
    def test_cached_risk_does_not_wait_for_busy_ordinary_tts(self):
        entered, release = Event(), Event()
        class Busy:
            last_stats = {'source':'ordinary'}
            def synth(self, text):
                entered.set()
                if not release.wait(3):
                    raise TimeoutError('普通合成未释放')
                return text
        wrapper = GuidanceTts(Busy(), ASSETS, SimpleNamespace)
        worker = Thread(target=wrapper.synth, args=('一段普通回答',))
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            audio = wrapper.synth('前下方有凸起，请停下。')
            self.assertEqual(audio.sample_rate, 22050)
            self.assertGreater(len(audio.pcm), 22050)
            self.assertTrue(worker.is_alive())
        finally:
            release.set()
            worker.join(2)

    def test_unknown_text_delegates_and_output_does_not_mutate_cache(self):
        ordinary = SimpleNamespace(synth=lambda text:text, last_stats={})
        wrapper = GuidanceTts(ordinary, ASSETS, SimpleNamespace)
        self.assertEqual(wrapper.synth('新问题回答'), '新问题回答')
        first = wrapper.synth('前下方有凸起，请停下。')
        first.pcm[:] = 0
        second = wrapper.synth('前下方有凸起，请停下。')
        self.assertGreater(float(abs(second.pcm).max()), .01)


if __name__ == '__main__':
    unittest.main()

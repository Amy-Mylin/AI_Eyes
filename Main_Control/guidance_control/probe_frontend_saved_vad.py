"""旧VAD片再走原SpeechFrontend，比较实际喂给ASR的样本与段样本。"""

import json
from pathlib import Path
import sys
import wave

import numpy as np


ROOT = Path('/home/mylin/Desktop/Eyes/control_stack')
SRC = ROOT / 'releases/unified_guidance_999164ef91a9/receiver/src'
APP = ROOT / 'app/Main_Control/guidance_control'
sys.path[:0] = [str(SRC), str(APP)]
from aieyes.audio.vad import EnergyVad  # noqa: E402
from aieyes.config import VadConfig  # noqa: E402
from aieyes.interfaces import AudioFrame  # noqa: E402
from aieyes.speech.asr import StreamingAsr  # noqa: E402
from aieyes.speech.frontend import SpeechFrontend  # noqa: E402

MODEL = ROOT / 'models/asr-streaming/sherpa-onnx-streaming-paraformer-bilingual-zh-en'
CLIPS = ROOT / 'results/mic_control_bluetooth_20261115/mic-234bd92fcc/utterances'
OUT = ROOT / 'results/mic_control_bluetooth_20261115/offline_frontend_fixed_probe.json'


class TrackedAsr(StreamingAsr):
    def __init__(self):
        super().__init__(model_dir=MODEL)
        self.frames = []
        self.last_fed = np.zeros(0, dtype=np.float32)

    def start_utterance(self):
        self.frames = []
        return super().start_utterance()

    def accept(self, frame):
        self.frames.append(np.asarray(frame.samples, dtype=np.float32).copy())
        return super().accept(frame)

    def finalize(self):
        self.last_fed = np.concatenate(self.frames) if self.frames else np.zeros(0, dtype=np.float32)
        return super().finalize()


class CompletePrerollSpeechFrontend(SpeechFrontend):
    def _begin_asr_locked(self, actions):
        if self.asr is None:
            return
        frames = tuple(getattr(self.vad, '_seg', ()))
        if not frames:
            raise RuntimeError('VAD开口却没有前置帧')
        self.asr.start_utterance()
        self._asr_active = True
        for buffered in frames:
            partial = self.asr.accept(buffered)
            if partial:
                actions.append(('partial', partial, int(buffered.t_start_ms)))


def run_one(path, frontend_class):
    with wave.open(str(path), 'rb') as handle:
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768
    asr = TrackedAsr()
    frontend = frontend_class(object(), kws=None, vad=EnergyVad(VadConfig()), asr=asr)
    utterances, partials = [], []
    frontend.on_utterance = utterances.append
    frontend.on_partial = lambda text, when: partials.append(text)
    frontend._running = True  # 文件喂帧替身；绝不调用AudioSource.start。
    frontend.set_listening(True)
    extended = np.concatenate((samples, np.zeros(8000, dtype=np.float32)))
    for seq, start in enumerate(range(0, len(extended), 320)):
        frontend._on_frame(AudioFrame(samples=extended[start:start + 320],
                                      t_start_ms=seq * 20, seq=seq))
    frontend._running = False
    rows = []
    for utterance in utterances:
        segment = np.asarray(utterance.samples, dtype=np.float32)
        fed = asr.last_fed
        rows.append({'final': utterance.text, 'segmentSamples': int(segment.size),
                     'asrFedSamples': int(fed.size),
                     'sameSamples': bool(np.array_equal(segment, fed)),
                     'sameTail': bool(fed.size >= 3200 and segment.size >= 3200 and
                                      np.array_equal(segment[-3200:], fed[-3200:])),
                     'partials': partials[-8:]})
    return rows


if __name__ == '__main__':
    result = {str(n): {'original': run_one(CLIPS / f'vad-{n:04d}.wav', SpeechFrontend),
                       'complete': run_one(CLIPS / f'vad-{n:04d}.wav', CompletePrerollSpeechFrontend)}
              for n in (2, 3, 4, 10, 15, 19, 20, 23, 24, 25)}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))

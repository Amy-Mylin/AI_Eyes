"""25段已存VAD原声经完整前置帧+正式is_final末块，不开设备。"""

import hashlib
import json
import os
from pathlib import Path
import sys
import wave

import numpy as np


ROOT = Path('/home/mylin/Desktop/Eyes/control_stack')
APP = Path(os.environ.get('EYES_MIC_CANDIDATE_DIR',
                          ROOT / 'app/Main_Control/guidance_control'))
SRC = ROOT / 'releases/unified_guidance_999164ef91a9/receiver/src'
sys.path[:0] = [str(APP), str(SRC)]
import serve_control_mic as mic  # noqa: E402
from aieyes.audio.vad import EnergyVad  # noqa: E402
from aieyes.config import VadConfig  # noqa: E402
from aieyes.interfaces import AudioFrame  # noqa: E402


RUN = ROOT / 'results/mic_control_bluetooth_20261115/mic-234bd92fcc'
OUT = ROOT / 'results/mic_control_bluetooth_20261115/offline_final_block_frontend.json'
MODEL = ROOT / 'models/asr-streaming/sherpa-onnx-streaming-paraformer-bilingual-zh-en'


class TrackedAsr(mic.make_final_asr_class()):
    def __init__(self):
        super().__init__(model_dir=MODEL)
        self.frames = []
        self.last_fed = None
    def start_utterance(self):
        self.frames = []
        return super().start_utterance()
    def accept(self, frame):
        self.frames.append(np.asarray(frame.samples, dtype=np.float32).copy())
        return super().accept(frame)
    def finalize(self):
        self.last_fed = np.concatenate(self.frames) if self.frames else np.zeros(0, dtype=np.float32)
        return super().finalize()


def decode_clip(path, asr):
    with wave.open(str(path), 'rb') as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
            raise ValueError('保存VAD不是16k/mono/PCM16')
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768
    frontend = mic.make_complete_frontend_class()(object(), kws=None,
        vad=EnergyVad(VadConfig()), asr=asr)
    received = []
    frontend.on_utterance = received.append
    frontend._running = True  # 仅文件喂帧；绝不调用真实AudioSource.start。
    frontend.set_listening(True)
    extended = np.concatenate((raw, np.zeros(8000, dtype=np.float32)))
    for seq, offset in enumerate(range(0, len(extended), 320)):
        frontend._on_frame(AudioFrame(samples=extended[offset:offset + 320],
                                      t_start_ms=seq * 20, seq=seq))
    assert len(received) == 1, (path, len(received))
    utt = received[0]
    same = bool(np.array_equal(np.asarray(utt.samples, dtype=np.float32), asr.last_fed))
    assert same, path
    return {'final': utt.text, 'action': mic.classify_final(utt.text),
            'vadSamples': int(len(utt.samples)), 'asrFedSamples': int(len(asr.last_fed)),
            'sameSamples': same, 'wavSha256': hashlib.sha256(path.read_bytes()).hexdigest()}


if __name__ == '__main__':
    asr = TrackedAsr()
    results = {str(n): decode_clip(RUN / 'utterances' / f'vad-{n:04d}.wav', asr)
               for n in range(1, 26)}
    expected = {2: 'pause_guidance', 4: 'pause_guidance', 7: 'pause_guidance',
                10: 'pause_guidance', 12: 'pause_guidance', 15: 'resume_guidance',
                20: 'pause_guidance', 23: 'end_guidance', 24: 'end_guidance',
                25: 'end_guidance'}
    for number, action in expected.items():
        assert results[str(number)]['action'] == action, (number, results[str(number)])
    for number in (3, 9, 11, 19):
        assert results[str(number)]['action'] is None, (number, results[str(number)])
    for text in ('不要暂停', '不是让你结束', '结束了吗', '暂停是什么意思',
                 '再说一遍那个故事', '我说的是重复'):
        assert mic.classify_final(text) is None
    report = {'status': 'pass', 'mode': '25 stored real VAD WAVs via FakeSource; no mic/audio device',
              'micCandidateSha256': hashlib.sha256((APP / 'serve_control_mic.py').read_bytes()).hexdigest(),
              'results': results,
              'requiredActionMatches': len(expected), 'nonTriggerChecks': 4 + 6,
              'remainingIncomplete': [n for n in (3, 9, 11) if results[str(n)]['action'] is None]}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'],
                      'requiredActionMatches': report['requiredActionMatches'],
                      'nonTriggerChecks': report['nonTriggerChecks'],
                      'remainingIncomplete': report['remainingIncomplete']}, ensure_ascii=False))

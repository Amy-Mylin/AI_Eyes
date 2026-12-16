"""保存VAD原声不裁剪，仅加有界头静音核Paraformer块对齐。"""

import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np


ROOT = Path('/home/mylin/Desktop/Eyes/control_stack')
SRC = ROOT / 'releases/unified_guidance_999164ef91a9/receiver/src'
sys.path.insert(0, str(SRC))
from aieyes.interfaces import AudioFrame  # noqa: E402
from aieyes.speech.asr import StreamingAsr  # noqa: E402

MODEL = ROOT / 'models/asr-streaming/sherpa-onnx-streaming-paraformer-bilingual-zh-en'
CLIPS = ROOT / 'results/mic_control_bluetooth_20261115/mic-234bd92fcc/utterances'
OUT = ROOT / 'results/mic_control_bluetooth_20261115/offline_prefix_silence_probe.json'


def read_wav(path):
    with wave.open(str(path), 'rb') as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
            raise ValueError('原VAD不是16k单声道PCM16')
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768


def decode(asr, samples):
    asr.start_utterance()
    partials = []
    for seq, offset in enumerate(range(0, len(samples), 320)):
        part = asr.accept(AudioFrame(samples=samples[offset:offset + 320],
                                     t_start_ms=seq * 20, seq=seq))
        if part:
            partials.append(part)
    result = asr.finalize()
    return {'final': result.text, 'lastPartial': partials[-1] if partials else None}


if __name__ == '__main__':
    asr = StreamingAsr(model_dir=MODEL)
    rows = {}
    for number in (2, 3, 4, 10, 15, 19, 20, 23, 24, 25):
        path = CLIPS / f'vad-{number:04d}.wav'
        raw = read_wav(path)
        variants = {}
        for prefix_ms in (0, 40, 200):
            samples = np.concatenate((np.zeros(prefix_ms * 16, dtype=np.float32), raw))
            variants[str(prefix_ms)] = decode(asr, samples)
        rows[str(number)] = {'wavSha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'originalSamples': int(raw.size),
                             'variantsByPrefixSilenceMs': variants}
    report = {'mode': 'stored VAD original + leading zero only; no crop/audio device',
              'asrSourceSha256': hashlib.sha256((SRC / 'aieyes/speech/asr.py').read_bytes()).hexdigest(),
              'rows': rows}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))

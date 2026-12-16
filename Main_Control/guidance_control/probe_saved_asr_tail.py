"""只读已保存VAD片，用原Paraformer比较尾静音与最终识别；不采麦。"""

import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np


ROOT = Path('/home/mylin/Desktop/Eyes/control_stack')
RECEIVER = ROOT / 'releases/unified_guidance_999164ef91a9/receiver/src'
sys.path.insert(0, str(RECEIVER))
from aieyes.interfaces import AudioFrame  # noqa: E402
from aieyes.speech.asr import StreamingAsr  # noqa: E402

CLIPS = ROOT / 'results/mic_control_bluetooth_20261115/mic-234bd92fcc/utterances'
MODEL = ROOT / 'models/asr-streaming/sherpa-onnx-streaming-paraformer-bilingual-zh-en'
OUT = ROOT / 'results/mic_control_bluetooth_20261115/offline_tail_probe.json'


def read_wav(path):
    with wave.open(str(path), 'rb') as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
            raise ValueError('VAD原件格式不符')
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768


def recognize(asr, samples):
    asr.start_utterance()
    partials = []
    for seq, start in enumerate(range(0, len(samples), 320)):
        text = asr.accept(AudioFrame(samples=samples[start:start + 320],
                                     t_start_ms=seq * 20, seq=seq))
        if text and (not partials or text != partials[-1]):
            partials.append(text)
    final = asr.finalize()
    return {'final': final.text, 'lastPartial': partials[-1] if partials else None,
            'partialCount': len(partials), 'partials': partials[-8:]}


def run():
    asr = StreamingAsr(model_dir=MODEL)
    rows = {}
    for number in (2, 3, 4, 10):
        path = CLIPS / f'vad-{number:04d}.wav'
        samples = read_wav(path)
        bins = [float(np.sqrt(np.mean(block * block))) for block in
                (samples[i:i + 1600] for i in range(0, len(samples), 1600)) if block.size]
        variants = {}
        for suffix_ms in (0, 200, 500, 800):
            extended = (samples if suffix_ms == 0 else
                        np.concatenate((samples, np.zeros(suffix_ms * 16, dtype=np.float32))))
            variants[str(suffix_ms)] = recognize(asr, extended)
        cropped = {}
        for edge_ms in (80, 160, 240):
            cropped[f'prefix{edge_ms}'] = recognize(asr, samples[edge_ms * 16:])
            cropped[f'tail{edge_ms}'] = recognize(asr, samples[:-edge_ms * 16])
        rows[str(number)] = {'wavSha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'durationMs': round(len(samples) * 1000 / 16000),
                             'peak': float(np.max(np.abs(samples))),
                             'rms100ms': bins,
                             'tail200msRms': float(np.sqrt(np.mean(samples[-3200:] ** 2))),
                             'variantsBySuffixSilenceMs': variants,
                             'variantsByCropMs': cropped}
    result = {'mode': 'stored VAD PCM, no microphone or output device',
              'asrModuleSha256': hashlib.sha256((RECEIVER / 'aieyes/speech/asr.py').read_bytes()).hexdigest(),
              'rows': rows}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'results': {key: {'suffix': {ms: item['final'] for ms, item in row['variantsBySuffixSilenceMs'].items()},
                                           'crop': {ms: item['final'] for ms, item in row['variantsByCropMs'].items()}}
                                    for key, row in rows.items()}, 'output': str(OUT)}, ensure_ascii=False))


if __name__ == '__main__':
    run()

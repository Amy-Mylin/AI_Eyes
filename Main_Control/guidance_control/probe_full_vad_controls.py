"""已保存真实VAD整片经同Paraformer重识别；不采音、不改现场进程。"""

import json
from pathlib import Path
import sys
import wave

import numpy as np


ROOT = Path('/home/mylin/Desktop/Eyes/control_stack')
SRC = ROOT / 'releases/unified_guidance_999164ef91a9/receiver/src'
APP = ROOT / 'app/Main_Control/guidance_control'
sys.path[:0] = [str(SRC), str(APP)]
from aieyes.interfaces import AudioFrame  # noqa: E402
from aieyes.speech.asr import StreamingAsr  # noqa: E402
from serve_control_mic import classify_final  # noqa: E402

RUN = ROOT / 'results/mic_control_bluetooth_20261115/mic-234bd92fcc'
MODEL = ROOT / 'models/asr-streaming/sherpa-onnx-streaming-paraformer-bilingual-zh-en'
OUT = ROOT / 'results/mic_control_bluetooth_20261115/offline_full_vad_controls.json'
NUMBERS = (2, 3, 4, 10, 15, 19, 20, 23, 24, 25)


def decode(asr, path):
    with wave.open(str(path), 'rb') as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
            raise ValueError('保存音频格式不是16k单声道PCM16')
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768
    asr.start_utterance()
    for seq, start in enumerate(range(0, len(samples), 320)):
        asr.accept(AudioFrame(samples=samples[start:start + 320], t_start_ms=seq * 20, seq=seq))
    return asr.finalize().text


def bounded_pick(live_text, full_text):
    live_action = classify_final(live_text)
    if live_action:
        return live_action, 'live_exact'
    full_action = classify_final(full_text)
    if (full_action and live_text and full_text.startswith(live_text)
            and len(full_text) > len(live_text)):
        return full_action, 'full_segment_exact_with_live_prefix'
    return None, 'rejected'


def run():
    logs = [json.loads(line) for line in (RUN / 'control_results.jsonl').open(encoding='utf-8')]
    by_num = {int(row['utterance_id'].rsplit('-', 1)[-1]): row for row in logs}
    asr = StreamingAsr(model_dir=MODEL)
    results = {}
    for number in NUMBERS:
        live = by_num[number]['finalTranscript']
        full = decode(asr, RUN / 'utterances' / f'vad-{number:04d}.wav')
        action, basis = bounded_pick(live, full)
        results[str(number)] = {'live': live, 'fullSegment': full,
                                'liveAction': classify_final(live),
                                'fullAction': classify_final(full),
                                'boundedAction': action, 'basis': basis}
    negative = Path('/home/mylin/Desktop/Nuo/testbench/data/acceptance_20261114/questions/15-stop-and-retry.wav')
    unrelated = decode(asr, negative)
    assert bounded_pick(unrelated, unrelated)[0] is None
    report = {'mode': 'stored real VAD WAV + same Paraformer, no live mic/device',
              'results': results, 'unrelatedRecordedNegative': unrelated}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    run()

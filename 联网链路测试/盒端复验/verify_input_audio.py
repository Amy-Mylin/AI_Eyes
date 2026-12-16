"""在盒端用可重复的脉冲、低频扑声和合成普通话验证实时收音处理。"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np


def filtered(frontend, samples, size=1600):
    output = bytearray()
    times = []
    for i in range(0, len(samples), size):
        began = time.perf_counter()
        output.extend(frontend.process(samples[i:i+size].tobytes()))
        times.append((time.perf_counter() - began) * 1000)
    output.extend(frontend.finish())
    assert len(output) == 2 * len(samples)
    return np.frombuffer(output, '<i2').astype(float), times


def db_ratio(after, before):
    return round(20 * np.log10(max(after, 1e-8) / max(before, 1e-8)), 1)


def verify(runtime):
    sys.path.insert(0, str(runtime))
    from config import WORK
    sys.path.insert(0, str(WORK/'deps'))
    from input_audio import MicrophoneFilter, RATE, listening_slice
    from local_speech import LocalSpeech, load_recognizer

    t = np.arange(RATE) / RATE
    speech = np.rint(1500*np.sin(2*np.pi*220*t) + 420*np.sin(2*np.pi*685*t)).astype('<i2')
    clean, _ = filtered(MicrophoneFilter(), speech)
    broken = speech.copy()
    # 三个宽度与方向不同的短脉冲，第一个正好跨越两个输入块。
    for start, width, level in [(1599, 3, 8000), (7620, 1, -10000), (10632, 4, 6200)]:
        broken[start:start+width] += level
    frontend = MicrophoneFilter()
    fixed, _ = filtered(frontend, broken)
    assert frontend.repaired == 3
    assert np.array_equal(fixed, filtered(MicrophoneFilter(), broken, 317)[0])
    spike_db = db_ratio(np.max(np.abs(fixed-clean)), np.max(np.abs(broken.astype(float)-speech)))
    assert spike_db < -16, spike_db

    puff = np.zeros(len(t))
    length = RATE // 8
    puff[4800:4800+length] = 7000*np.hanning(length)*np.sin(2*np.pi*38*t[:length])
    mixed = np.rint(speech+puff).astype('<i2')
    corrected, _ = filtered(MicrophoneFilter(), mixed)
    puff_db = db_ratio(np.linalg.norm(corrected-clean), np.linalg.norm(puff))
    assert puff_db < -9, puff_db
    silence = np.zeros(RATE, dtype='<i2')
    assert not filtered(MicrophoneFilter(), silence)[0].any()
    padded = np.concatenate((silence, speech, silence))
    keep = listening_slice(padded.tobytes())
    assert 0 < keep.start < RATE*2 and RATE*4 < keep.stop < len(padded)*2

    asr_root = WORK/'models/asr'
    recognizer = load_recognizer(asr_root/'paraformer','paraformer')
    def transcribe(samples):
        decoder = LocalSpeech(recognizer, 'paraformer', asr_root/'silero_vad.onnx')
        pcm = bytes(6400) + samples.astype('<i2').tobytes() + bytes(48000)
        return [v.text for i in range(0,len(pcm),3200) for k,v in decoder.accept(pcm[i:i+3200]) if k=='final']

    sources = ['target_distance_20261122/distance_question.wav','intent_round/samples/acceptance_sapi/5.wav',
               'obstruction_candidate_20261119/audio/obstruction.wav','field_carton_20261122/stop.wav',
               'intent_round/samples/acceptance_sapi/1.wav','intent_round/samples/acceptance_sapi/2.wav']
    cases, timing = [], []
    for source in sources:
        with wave.open(str(WORK/'tests'/source)) as f:
            assert (f.getframerate(), f.getsampwidth(), f.getnchannels()) == (RATE, 2, 1)
            samples = np.frombuffer(f.readframes(f.getnframes()), '<i2')
        for gain in (1, .12):
            raw = np.rint(samples*gain).astype('<i2')
            frontend = MicrophoneFilter()
            corrected, elapsed = filtered(frontend, raw)
            before, after = transcribe(raw), transcribe(corrected)
            cases.append(dict(source=source, gain=gain, before=before, after=after,
                              repaired=frontend.repaired))
            timing.extend(elapsed)
    return dict(spike_reduction_db=spike_db, low_puff_reduction_db=puff_db,
                processing_100ms_p95_ms=round(float(np.percentile(timing,95)), 2), cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.runtime)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    assert all(case['before'] and case['before'] == case['after'] for case in result['cases']), result['cases']
    print(json.dumps(result, ensure_ascii=False))

"""真实保存VAD片的精确短词重识别，含先前已通过的长词与拒绝负例。"""

import hashlib
import json
import os
from pathlib import Path
import sys
import wave

import numpy as np


ROOT = Path('/home/mylin/Desktop/Eyes/control_stack')
sys.path[:0] = [os.environ.get('EYES_MIC_CANDIDATE_DIR', str(ROOT / 'app/Main_Control/guidance_control')),
                str(ROOT / 'releases/unified_guidance_999164ef91a9/receiver/src')]
import serve_control_mic as mic  # noqa: E402
from aieyes.speech.asr import StreamingAsr  # noqa: E402

RUN = ROOT / 'results/mic_control_bluetooth_20261115/mic-234bd92fcc'
OUT = ROOT / 'results/mic_control_bluetooth_20261115/offline_refinement_check.json'
MODEL = ROOT / 'models/asr-streaming/sherpa-onnx-streaming-paraformer-bilingual-zh-en'
EXPECTED = {2: 'pause_guidance', 3: 'pause_guidance', 4: 'pause_guidance',
            10: 'pause_guidance', 15: 'resume_guidance', 19: None,
            20: 'pause_guidance', 23: 'end_guidance', 24: 'end_guidance',
            25: 'end_guidance'}


def wav_samples(path):
    with wave.open(str(path), 'rb') as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
            raise ValueError('保存原片格式不是16k PCM16 mono')
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32) / 32768


if __name__ == '__main__':
    logs = [json.loads(x) for x in (RUN / 'control_results.jsonl').read_text(encoding='utf-8').splitlines() if x]
    by_num = {int(row['utterance_id'].rsplit('-', 1)[-1]): row for row in logs}
    asr = StreamingAsr(model_dir=MODEL)
    rows = {}
    for number, expected in EXPECTED.items():
        live = by_num[number]['finalTranscript']
        path = RUN / 'utterances' / f'vad-{number:04d}.wav'
        if mic.classify_final(live) is not None:
            chosen, action, basis = mic.choose_full_vad(live, None)
            refined = {'decision_text': chosen, 'action': action, 'basis': basis,
                       'full0': None, 'full40': None, 'full200': None}
        elif mic.may_retry_full_vad(live):
            refined = mic.refine_final_command(asr, wav_samples(path), live)
        else:
            refined = {'decision_text': live, 'action': None, 'basis': 'rejected',
                       'full0': None, 'full40': None, 'full200': None}
        assert refined['action'] == expected, (number, refined)
        rows[str(number)] = {'wavSha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'liveFinal': live, **refined}
    for negative in ('不要暂停', '暂时等等', '结束了吗', '结尾是什么', '重复一下电影情节'):
        assert mic.classify_final(negative) is None
        assert not mic.may_retry_full_vad(negative)
    result = {'status': 'pass', 'mode': 'stored VAD WAV, same Paraformer; no microphone/device',
              'rows': rows, 'negativeTextRejected': 5,
              'rescuedPreviouslyIncomplete': [n for n in (2, 3, 4, 23, 24)
                                              if rows[str(n)]['action'] is not None],
              'retainedLiveExact': [15, 20, 10, 25],
              'limit': '仅本轮保存10片，不代表未知口音/环境下一次必识别'}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': result['status'], 'rescued': result['rescuedPreviouslyIncomplete'],
                      'retainedLiveExact': result['retainedLiveExact'],
                      'negativeTextRejected': result['negativeTextRejected'],
                      'basis': {k: v['basis'] for k, v in rows.items()}}, ensure_ascii=False))

"""用同音色已生成的短句绕过普通回答的合成等待。播放仍归交互引擎。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
import wave

import numpy as np


class GuidanceTts:
    def __init__(self, ordinary_tts, assets: Path, audio_type):
        self.ordinary = ordinary_tts
        self.audio_type = audio_type
        self.last_stats = {}
        self._audio = {}
        assets = Path(assets)
        manifest = json.loads((assets / 'manifest.json').read_text(encoding='utf-8'))
        self.model_sha256 = manifest['modelSha256']
        if manifest.get('model') != 'zh_CN-huayan-medium':
            raise ValueError('提示音音色与本轮交互音色不符')
        for key, meta in manifest['phrases'].items():
            if not re.fullmatch(r'[a-z0-9_]+', key):
                raise ValueError('提示音文件名无效')
            file = assets / (key + '.wav')
            if hashlib.sha256(file.read_bytes()).hexdigest() != meta['sha256']:
                raise ValueError('提示音内容与清单不符')
            with wave.open(str(file)) as sound:
                rate = sound.getframerate()
                if (sound.getnchannels(), sound.getsampwidth(), rate) != (1, 2, 22050):
                    raise ValueError('提示音格式无效')
                pcm = np.frombuffer(sound.readframes(sound.getnframes()), dtype='<i2').astype('float32') / 32768
            if not len(pcm) or abs(len(pcm) / rate - meta['seconds']) > .001:
                raise ValueError('提示音时长与清单不符')
            text = meta['text'].strip()
            pcm.setflags(write=False)
            self._audio[text] = (pcm, rate)

    @property
    def ready(self):
        return bool(self._audio) or self.ordinary.ready

    def synth(self, text):
        start = time.perf_counter()
        cached = self._audio.get(text.strip())
        if cached is None:
            result = self.ordinary.synth(text)
            self.last_stats = dict(getattr(self.ordinary, 'last_stats', {}))
            return result
        pcm, rate = cached
        self.last_stats = {'source':'verified_saved_guidance_pcm', 'text':text,
                           'total_ms':(time.perf_counter()-start)*1000,
                           'sample_rate':rate, 'samples':len(pcm)}
        return self.audio_type(pcm=pcm.copy(), sample_rate=rate, text=text)

    def synth_cached(self, text):
        return self.synth(text)

    def prewarm(self, texts=('我在',)):
        return self.ordinary.prewarm(texts)

    def clear_cache(self):
        self.ordinary.clear_cache()

    def close(self):
        self._audio.clear()
        self.ordinary.close()

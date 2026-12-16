"""盒端中文流式转写。Silero 判定说完，完整的一句才交给总控。"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import re
import time

import numpy as np
import sherpa_onnx

RATE = 16000
WINDOW = 512


def load_recognizer(folder: Path, model: str):
    kw = dict(tokens=str(folder/'tokens.txt'), sample_rate=RATE, num_threads=2,
              provider='cpu', enable_endpoint_detection=False)
    if model == 'paraformer':
        return sherpa_onnx.OnlineRecognizer.from_paraformer(
            encoder=str(folder/'encoder.int8.onnx'), decoder=str(folder/'decoder.int8.onnx'), **kw)
    if model == 'zipformer14m':
        models = {name: str(folder/f'{name}-epoch-99-avg-1.int8.onnx')
                  for name in ('encoder', 'decoder', 'joiner')}
        return sherpa_onnx.OnlineRecognizer.from_transducer(**models, **kw)
    if model == 'zipformer25':
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(folder/'encoder.int8.onnx'), decoder=str(folder/'decoder.onnx'),
            joiner=str(folder/'joiner.int8.onnx'), **kw)
    raise ValueError(f'未配置的流式转写模型：{model}')


class StreamingDecoder:
    def __init__(self, recognizer, model):
        self.recognizer = recognizer
        self.model = model
        self.stream = recognizer.create_stream()
        self.pcm = bytearray()

    def _result(self):
        for _ in range(64):
            if not self.recognizer.is_ready(self.stream):
                return str(self.recognizer.get_result(self.stream)).strip()
            self.recognizer.decode_stream(self.stream)
        raise RuntimeError('本地转写未能完成当前音频块')

    def accept(self, pcm):
        self.pcm.extend(pcm)
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        self.stream.accept_waveform(RATE, samples)
        return self._result()

    def finish(self):
        self.stream.input_finished()
        if self.model == 'paraformer':
            # Paraformer 单靠 input_finished 可能丢失句尾字。沿用盒端已验证的显式完成选项。
            self.stream.set_option('is_final', '1')
        return self._result()


@dataclass(frozen=True)
class Utterance:
    text: str
    pcm: bytes
    final_at: float
    speech_ms: int
    first_pass: str = ''
    finalization_ms: int = 0
    uncertain_audio_window: tuple[float, float] | None = None


def recover_question_tail(recognizer, text, pcm):
    """完整声学话段二次核对。仅采纳同前缀的尾字，或两种分块一致的整句结果。"""
    if not pcm:
        return text, False
    def decode(padding):
        stream = recognizer.create_stream()
        samples = np.frombuffer(bytes(padding)+pcm+bytes(19200),dtype='<i2').astype(np.float32)/32768
        stream.accept_waveform(RATE,samples)
        stream.input_finished()
        stream.set_option('is_final','1')
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return str(recognizer.get_result(stream)).strip()
    def canonical(s):
        return re.sub(r'^[他她]', '它', s)
    other = decode(5120)
    first, final = canonical(text), canonical(other)
    if final == first or not final or first.startswith(final):
        return text, False
    if final.startswith(first) and 0 < len(final)-len(first) <= 4:
        return other, False
    confirmed = decode(0)
    if canonical(confirmed)==final:
        return other, False
    if canonical(confirmed).startswith(first) and 0 < len(confirmed)-len(text) <= 4:
        return confirmed, False
    return text, True


class LocalSpeech:
    def __init__(self, recognizer, model, vad_file: Path):
        cfg = sherpa_onnx.VadModelConfig()
        cfg.sample_rate = RATE
        cfg.silero_vad.model = str(vad_file)
        cfg.silero_vad.window_size = WINDOW
        cfg.silero_vad.min_silence_duration = .48
        cfg.silero_vad.min_speech_duration = .16
        cfg.silero_vad.max_speech_duration = 12
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=16)
        self.recognizer, self.model = recognizer, model
        self.unread = bytearray()
        self.pre_roll = deque(maxlen=14)  # 448毫秒，保住判到开口前的第一个字。
        self.decoder = None
        self.speech_onset = None
        self.last_partial = ''

    def accept(self, pcm):
        self.unread.extend(pcm)
        events = []
        offset = 0
        step = WINDOW * 2
        while offset + step <= len(self.unread):
            block = bytes(self.unread[offset:offset+step])
            offset += step
            self.pre_roll.append(block)
            samples = np.frombuffer(block, dtype='<i2').astype(np.float32) / 32768
            self.vad.accept_waveform(samples)
            if self.decoder is not None:
                partial = self.decoder.accept(block)
            elif self.vad.is_speech_detected() or not self.vad.empty():
                self.decoder = StreamingDecoder(self.recognizer, self.model)
                self.speech_onset = time.monotonic()
                self.last_partial = ''
                events.append(('onset', None))
                partial = self.decoder.accept(b''.join(self.pre_roll))
            else:
                continue
            if partial and partial != self.last_partial:
                self.last_partial = partial
                events.append(('partial', partial))
            while not self.vad.empty():
                speech = np.asarray(self.vad.front.samples, dtype=np.float32)
                size = len(speech)
                self.vad.pop()
                ended = time.monotonic()
                first = self.decoder.finish()
                final_at = time.monotonic()
                # 保留开头缓冲和句末低声辅音，不能只重放 VAD 裁出的核心话段。
                entire = bytes(self.decoder.pcm)
                text, uncertain = (recover_question_tail(self.recognizer,first,entire)
                                   if self.model=='paraformer' else (first,False))
                window = (self.speech_onset-.45,ended) if uncertain else None
                events.append(('final', Utterance(text, entire, final_at, round(size*1000/RATE),
                                                  first if first!=text else '',round((time.monotonic()-ended)*1000),
                                                  window)))
                self.decoder = None
                self.pre_roll.clear()
        del self.unread[:offset]
        return events

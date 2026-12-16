"""16 kHz 单声道收音：削弱低频扑声，平滑与邻近声音显著不同的短跳变。"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt, sosfilt_zi


RATE = 16000
MARGIN = 48  # 三毫秒前后文，使音频块交界上的脉冲也能识别。
LOW_CUT = butter(2, 70, btype='highpass', fs=RATE, output='sos')


class MicrophoneFilter:
    def __init__(self):
        self.history = np.zeros(MARGIN, dtype=np.float64)
        self.pending = np.empty(0, dtype=np.float64)
        self.state = None
        self.repaired = 0

    def _process(self, samples, count):
        if count == 0:
            return b''
        context = np.concatenate((self.history, samples))
        signal = context.copy()
        jumps = np.abs(np.diff(context))
        # 跳过中心约一毫秒。蓝牙限带后，一次尖峰可能摊到多个样点。
        windows = sliding_window_view(np.pad(jumps, 24, mode='edge'), 49)
        typical = np.maximum(np.median(windows[:, :16], axis=1),
                             np.median(windows[:, -16:], axis=1))
        near = np.median(windows[:, 16:33], axis=1)
        edges = np.flatnonzero((jumps > 950) & (jumps > 7 * (typical + 35)) & (jumps > 4 * (near + 35)))
        for group in np.split(edges, np.flatnonzero(np.diff(edges) > 9) + 1):
            if not group.size or group[-1] - group[0] > 20:
                continue
            # 只修约一毫秒的异常边沿，避免把成串的辅音高频当成爆音。
            left = int(group[0]) - 5
            right = int(group[-1]) + 6
            if left < 0 or right >= len(context):
                continue
            signal[left:right+1] = np.linspace(context[left], context[right], right-left+1)
            if MARGIN <= group[0] < MARGIN + count:
                self.repaired += 1
        chunk = signal[MARGIN:MARGIN + count]
        if self.state is None:
            self.state = sosfilt_zi(LOW_CUT) * chunk[0]
        filtered, self.state = sosfilt(LOW_CUT, chunk, zi=self.state)
        self.history = context[count:count + MARGIN].copy()
        return np.clip(np.rint(filtered), -32768, 32767).astype('<i2').tobytes()

    def process(self, pcm):
        samples = np.concatenate((self.pending, np.frombuffer(pcm, '<i2')))
        count = max(0, len(samples) - MARGIN)
        self.pending = samples[count:].copy()
        return self._process(samples, count)

    def finish(self):
        if not self.pending.size:
            return b''
        samples = self.pending
        self.pending = np.empty(0, dtype=np.float64)
        return self._process(np.pad(samples, (0, MARGIN), mode='edge'), len(samples))


def listening_slice(pcm):
    """原声和处理版取同一个范围，保留第一句开头、最后一句结尾和中间停顿。"""
    samples = np.frombuffer(pcm, '<i2')
    window = RATE // 50
    count = len(samples) // window
    if not count:
        return slice(0, len(pcm))
    chunks = samples[:count*window].reshape(count, window).astype(np.float32)
    rms = np.sqrt(np.mean(chunks * chunks, axis=1))
    active = np.flatnonzero(rms > max(24, float(rms.max()) * .04))
    if not active.size:
        return slice(0, len(pcm))
    margin = RATE // 4
    start = max(0, int(active[0]) * window - margin)
    end = min(len(samples), (int(active[-1]) + 1) * window + margin)
    return slice(start * 2, end * 2)

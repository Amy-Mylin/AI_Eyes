"""实际 AudioSink 类＋手控假 PortAudio 回调；不打开声卡。"""

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from aieyes.audio.output import AudioSink


ROOT = Path(__file__).resolve().parent


class ManualStream:
    def __init__(self, callback, rate, block):
        self.callback = callback
        self.rate = rate
        self.block = block
        self.active = False
        self.latency = 0.0

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.active = False

    def pump(self, status=None):
        out = np.full((self.block, 1), 9, dtype=np.float32)
        self.callback(out, self.block, None, status)
        return out


def make_sink():
    streams = []
    def factory(callback, rate, block):
        stream = ManualStream(callback, rate, block)
        streams.append(stream)
        return stream
    return AudioSink(stream_factory=factory), streams


def fixture():
    path = ROOT / "tests/integration/test_contract_engine.py"
    spec = importlib.util.spec_from_file_location("write_silence_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sink_generation():
    sink, streams = make_sink()
    assert sink.cancel_write_silence() is None  # 从未启动，不能伪报设备写入停止。
    sink.play(np.ones(32000, dtype=np.float32), piece_id="first")
    stream = streams[-1]
    token1 = sink.cancel_write_silence()
    assert type(token1) is int and not sink.wait_write_silence(token1, .02)
    assert np.all(stream.pump() == 0)
    assert sink.wait_write_silence(token1, 0)
    sink.play(np.ones(32000, dtype=np.float32), piece_id="second")
    assert not sink.wait_write_silence(token1, 0)  # 旧零块不能确认新播放代。
    token2 = sink.cancel_write_silence()
    assert token2 != token1 and not sink.wait_write_silence(token2, 0)
    assert np.all(stream.pump(status=True) == 0)
    assert not sink.wait_write_silence(token2, .01)  # 回调异常不确认。
    stream.active = False
    assert np.all(stream.pump() == 0)
    assert not sink.wait_write_silence(token2, 0)  # 已停流不确认。
    stream.active = True
    assert np.all(stream.pump() == 0)
    assert sink.wait_write_silence(token2, 0)
    token3 = sink.cancel_write_silence()
    sink.stop()
    assert not sink.wait_write_silence(token3, 0)  # 关闭后旧确认失效。


async def test_engine_receipt():
    f = fixture()
    sink, streams = make_sink()
    cfg = f._cfg(f._free_port())
    engine = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
                                 sink=sink, tts=f.FakeTts(), chat=f.FakeChat())
    await engine.start()
    try:
        engine._playback_priority = {"source_event_id": "device-risk", "priority": "emergency"}
        speak = asyncio.create_task(engine._speak("请停下", kind="guidance",
                                                 meta={"source_event_id": "device-risk",
                                                       "priority": "emergency",
                                                       "utterance_id": "guidance:device-risk"}))
        deadline = time.monotonic() + 1
        while not sink.is_playing and time.monotonic() < deadline:
            await asyncio.sleep(.005)
        assert sink.is_playing
        cancelling = asyncio.create_task(engine.contract_cancel(SimpleNamespace(
            data={"scope": "guidance_event", "target_event_id": "device-risk", "reason": "user_paused"})))
        deadline = time.monotonic() + 1
        while sink._write_silence_waiter is None and time.monotonic() < deadline:
            await asyncio.sleep(.005)
        assert sink._write_silence_waiter is not None and not cancelling.done()
        out = streams[-1].pump()
        assert np.all(out == 0)
        receipt = await asyncio.wait_for(cancelling, 1)
        assert receipt["basis"] == "device_write" and receipt["device_stopped"] is True
        assert receipt["queue_cleared"] is True
        await asyncio.gather(speak, return_exceptions=True)
    finally:
        await engine.stop()
        sink.close()

    fake = f.FakeSink(total_ms=2000)
    fake.start()
    other = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
                                sink=fake, tts=f.FakeTts(), chat=f.FakeChat())
    await other.start()
    try:
        other._playback_priority = {"source_event_id": "fake-risk", "priority": "emergency"}
        speak2 = asyncio.create_task(other._speak("请停下", kind="guidance",
                                                  meta={"source_event_id": "fake-risk",
                                                        "priority": "emergency"}))
        deadline = time.monotonic() + 1
        while not fake.is_playing and time.monotonic() < deadline:
            await asyncio.sleep(.005)
        assert fake.is_playing
        receipt2 = await other.contract_cancel(SimpleNamespace(
            data={"scope": "guidance_event", "target_event_id": "fake-risk", "reason": "user_paused"}))
        assert receipt2["basis"] == "estimated" and receipt2["device_stopped"] is False
        await asyncio.gather(speak2, return_exceptions=True)
    finally:
        await other.stop()
        fake.close()


if __name__ == "__main__":
    test_sink_generation()
    asyncio.run(test_engine_receipt())
    result = {"status": "pass", "mode": "actual AudioSink with manually driven fake PortAudio callback; no soundcard",
              "cases": ["cancel_then_zero", "stale_generation", "other_piece",
                        "callback_error", "stream_inactive", "closed", "timeout",
                        "engine_device_write", "fake_sink_estimated"],
              "sourceSha256": {
                  "engine": hashlib.sha256((ROOT / "src/aieyes/interaction/engine.py").read_bytes()).hexdigest(),
                  "output": hashlib.sha256((ROOT / "src/aieyes/audio/output.py").read_bytes()).hexdigest()}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/write_silence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print(result)

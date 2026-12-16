"""Nuo 接收端独立副本的静音定向检查；只用假 TTS、假播放出口。"""

import asyncio
import importlib.util
from pathlib import Path
import time


def load_fixture():
    path = Path(__file__).resolve().parent / "tests/integration/test_contract_engine.py"
    spec = importlib.util.spec_from_file_location("receiver_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def run():
    f = load_fixture()

    class Sink(f.FakeSink):
        def __init__(self):
            super().__init__(total_ms=900)
            self.started_texts = []

        def play(self, pcm, sample_rate, *, piece_id="", text=""):
            self.started_texts.append(text)
            return super().play(pcm, sample_rate, piece_id=piece_id, text=text)

    class Tts(f.FakeTts):
        def synth(self, text):
            if text.startswith(("过期风险", "迟到风险")):
                time.sleep(.25)
            return super().synth(text)

    port = f._free_port()
    cfg = f._cfg(port)
    sink = Sink()
    engine = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
                                 sink=sink, tts=Tts(), chat=f.FakeChat())
    link = f.ContractLink(cfg, engine=engine)
    engine.attach_contract(link)
    client = f.FixtureClient("127.0.0.1", port, clock_id=f.CLOCK_ID,
                             evidence_mode="synthetic")
    sink.start()
    try:
        await engine.start()
        await link.start()
        await client.connect()
        await f._wait_for(lambda: link.peer_clock_ok)
        await client.send_guidance(event_id="expired", sequence=1, priority="emergency",
                                   text="过期风险", valid_for_ms=100)
        await f._wait_for(lambda: any(m.data.get("source_event_id") == "expired" and
                                             m.data.get("state") == "dropped_stale"
                                             for m in client.events_of("playback.status")))
        assert "过期风险" not in sink.started_texts, sink.started_texts

        await client.send_guidance(event_id="new", sequence=3, priority="emergency",
                                   text="当前风险", valid_for_ms=2000)
        await f._wait_for(lambda: "当前风险" in sink.started_texts)
        await client.send_guidance(event_id="old", sequence=2, priority="emergency",
                                   text="旧风险", valid_for_ms=2000)
        await client.send_guidance(event_id="new", sequence=3, priority="emergency",
                                   text="当前风险", valid_for_ms=2000)
        await asyncio.sleep(.1)
        assert sink.started_texts.count("当前风险") == 1, sink.started_texts
        assert "旧风险" not in sink.started_texts, sink.started_texts

        before = sink.cancel_calls
        ordinary = await client.output_cancel(scope="ordinary_session", reason="user_stop")
        assert ordinary.ok and sink.cancel_calls == before and sink.is_playing
        wrong = await client.output_cancel(scope="guidance_event", reason="expired_event",
                                            target_event_id="not-new")
        assert wrong.ok and sink.cancel_calls == before and sink.is_playing
        start = time.monotonic()
        exact = await client.output_cancel(scope="guidance_event", reason="expired_event",
                                            target_event_id="new")
        elapsed = time.monotonic() - start
        assert exact.ok and elapsed < .5 and sink.cancel_calls > before, elapsed
        await client.send_guidance(event_id="slow", sequence=4, priority="emergency",
                                   text="迟到风险", valid_for_ms=2000)
        await asyncio.sleep(.03)
        await client.send_guidance(event_id="latest", sequence=5, priority="emergency",
                                   text="最新风险", valid_for_ms=2000)
        await f._wait_for(lambda: "最新风险" in sink.started_texts)
        await asyncio.sleep(.3)
        assert "迟到风险" not in sink.started_texts, sink.started_texts
        return {"expired_dropped": True, "single_current_play": True,
                "old_dropped": True, "ordinary_preserved_emergency": True,
                "wrong_target_preserved_emergency": True,
                "slow_older_never_started_after_latest": True,
                "exact_cancel_latency_ms": round(elapsed * 1000, 1)}
    finally:
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()


if __name__ == "__main__":
    print(asyncio.run(run()))

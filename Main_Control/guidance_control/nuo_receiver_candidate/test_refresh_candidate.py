"""私有 Nuo ContractLink + 假 TTS/静音播放器持续帧刷新检查。"""

import asyncio
import importlib.util
from pathlib import Path
import time

from nuo_client import NuoClient, mono_ms


def fixture():
    path = Path(__file__).parent / "tests/integration/test_contract_engine.py"
    spec = importlib.util.spec_from_file_location("refresh_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def run():
    f = fixture()

    class Sink(f.FakeSink):
        def __init__(self):
            super().__init__(total_ms=2300)
            self.starts = []
            self.stops = []

        def play(self, pcm, sample_rate, *, piece_id="", text=""):
            self.starts.append((mono_ms(), piece_id, text))
            return super().play(pcm, sample_rate, piece_id=piece_id, text=text)

        def cancel(self):
            self.stops.append(mono_ms())
            super().cancel()

    sink = Sink()
    port = f._free_port()
    cfg = f._cfg(port)
    engine = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
                                 sink=sink, tts=f.FakeTts(), chat=f.FakeChat())
    link = f.ContractLink(cfg, engine=engine)
    engine.attach_contract(link)
    receipts = []

    async def on_receipt(message):
        receipts.append((mono_ms(), message))

    client = NuoClient("127.0.0.1", port, instance_id="refresh-fixture",
                       clock_id=f.CLOCK_ID, evidence_mode="synthetic",
                       on_receipt=on_receipt, guidance_refresh=True)

    def message(event_id, sequence, issued, deadline, *, refresh=False,
                text="请先停下，前方危险。"):
        data = {"event_id": event_id, "sequence": sequence, "priority": "emergency",
                "issued_mono_ms": issued, "valid_until_mono_ms": deadline,
                "state_id": f"state-{event_id}", "text": text,
                "interrupt_policy": "preempt_ordinary", "supersedes_event_id": None}
        if refresh:
            data["refresh"] = True
        return client._envelope("guidance.event", data)

    def states(event_id):
        return [m["data"]["state"] for _, m in receipts
                if m.get("type") == "playback.status" and
                (m.get("data") or {}).get("source_event_id") == event_id]

    sink.start()
    try:
        await engine.start()
        await link.start()
        await client.connect()
        await f._wait_for(lambda: link.peer_clock_ok)
        assert client.guidance_refresh_ready and link.peer["capabilities"]["guidance_refresh"] is True
        issued = mono_ms()
        await client.publish([message("continuous", 1, issued, issued + 350)])
        await f._wait_for(lambda: "started" in states("continuous"))
        for seq in range(2, 20):
            await asyncio.sleep(.15)
            await client.publish([message("continuous", seq, issued, mono_ms() + 350, refresh=True)])
            if "completed" in states("continuous"):
                break
        await f._wait_for(lambda: "completed" in states("continuous"), timeout_s=4)
        assert sum(1 for _, _, text in sink.starts if text == "请先停下，前方危险。") == 1
        count = len(sink.starts)
        await client.publish([message("continuous", 30, issued, mono_ms() + 350, refresh=True)])
        await asyncio.sleep(.05)
        assert len(sink.starts) == count and client._event_sequence["continuous"] < 30

        issued2 = mono_ms()
        await client.publish([message("gap", 31, issued2, issued2 + 350)])
        await f._wait_for(lambda: "started" in states("gap"))
        start2 = sink.starts[-1][0]
        await f._wait_for(lambda: "cancelled" in states("gap"), timeout_s=2)
        stop2 = sink.stops[-1]
        assert stop2 <= issued2 + 500, (stop2, issued2)
        assert "completed" not in states("gap")
        assert engine.contract_capabilities()["capabilities"]["guidance_single_segment"] is True
        assert any(m.get("type") == "capabilities.result" and
                   m.get("data", {}).get("guidance_single_segment") is True for _, m in receipts)
        long_text = "请先停下。这里有危险，请保持停步；我会继续观察。"
        cfg.tts.max_segment_chars = 6
        sink.total_ms = 60
        previous_count = len(sink.starts)
        issued3 = mono_ms()
        await client.publish([message("long", 32, issued3, issued3 + 500, text=long_text)])
        await f._wait_for(lambda: "completed" in states("long"))
        assert len(sink.starts) == previous_count + 1
        long_status = [m["data"] for _, m in receipts if m.get("type") == "playback.status"
                       and m.get("data", {}).get("source_event_id") == "long"]
        assert {row["segment_index"] for row in long_status} == {0}
        previous_count = len(sink.starts)
        await engine._speak(long_text, kind="answer")
        assert len(sink.starts) > previous_count + 1
        return {"capability_negotiated": True, "continuous_started_once": True,
                "continuous_completed": True, "terminal_refresh_dropped": True,
                "gap_cancelled": True, "gap_stop_after_start_ms": stop2 - start2,
                "gap_stop_after_issue_ms": stop2 - issued2,
                "multi_punctuation_guidance_segments": 1,
                "ordinary_answer_segments": len(sink.starts) - previous_count}
    finally:
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()


if __name__ == "__main__":
    print(asyncio.run(run()))

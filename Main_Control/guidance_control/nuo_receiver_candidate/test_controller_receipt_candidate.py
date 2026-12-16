"""私有 TCP：Nuo 实际播放回执由客户端原样交给主控控制器。"""

import asyncio
import importlib.util
from pathlib import Path

from control import GuidanceControl
from nuo_client import NuoClient, mono_ms


def fixture():
    path = Path(__file__).parent / "tests/integration/test_contract_engine.py"
    spec = importlib.util.spec_from_file_location("controller_receipt_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def run():
    f = fixture()

    class Sink(f.FakeSink):
        def __init__(self):
            super().__init__(total_ms=80)
            self.starts = []

        def play(self, pcm, sample_rate, *, piece_id="", text=""):
            self.starts.append((piece_id, text))
            return super().play(pcm, sample_rate, piece_id=piece_id, text=text)

    instance = "private-main"
    controller = GuidanceControl(instance_id=instance)
    controller.handle({"type": "capabilities.result", "schema_version": "interaction.v0.1",
                       "status": "ok", "timestamp_mono_ms": mono_ms(), "clock_id": f.CLOCK_ID,
                       "evidence_mode": "live", "producer": {"role": "main_control", "instance_id": instance},
                       "data": {"scene_state": True}})
    sink = Sink()
    port = f._free_port()
    cfg = f._cfg(port)
    cfg.evidence_mode = "live"
    cfg.tts.max_segment_chars = 6
    engine = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
                                 sink=sink, tts=f.FakeTts(), chat=f.FakeChat())
    link = f.ContractLink(cfg, engine=engine)
    engine.attach_contract(link)
    received = []

    async def on_receipt(message):
        received.append(message)
        controller.handle(message)

    client = NuoClient("127.0.0.1", port, instance_id=instance, clock_id=f.CLOCK_ID,
                       evidence_mode="live", on_receipt=on_receipt, guidance_refresh=True)
    sink.start()
    try:
        await engine.start()
        await link.start()
        await client.connect()
        await f._wait_for(lambda: link.peer_clock_ok)
        assert controller.single_segment_confirmed is True
        controller.mode = "active_local"
        controller.task_kind = "local"
        controller.task_id = "private-task"
        controller.task_generation = 1
        now = mono_ms()
        text = "请先停下。这里危险，请保持停步；我会继续观察。"
        outputs = controller.handle({
            "schema_version": "interaction.v0.1", "type": "scene.result", "status": "ok",
            "timestamp_mono_ms": now, "clock_id": f.CLOCK_ID, "evidence_mode": "live",
            "producer": {"role": "main_control", "instance_id": instance},
            "data": {"state_id": "risk-state", "sequence": 1,
                     "observed_mono_ms": now, "valid_until_mono_ms": now + 1000,
                     "coordinate_frame": "body_forward",
                     "navigation": {"decision": "stop", "movement_permission": False,
                                    "speech_fact": text}}})
        event = next(x for x in outputs if x["type"] == "guidance.event")
        event_id = event["data"]["event_id"]
        await client.publish(outputs)
        await f._wait_for(lambda: any(m.get("type") == "playback.status" and
                                        m["data"].get("source_event_id") == event_id and
                                        m["data"].get("state") == "completed" for m in received))
        await client._receipt_queue.join()
        statuses = [m["data"] for m in received if m.get("type") == "playback.status" and
                    m["data"].get("source_event_id") == event_id]
        assert [s["state"] for s in statuses] == ["queued", "started", "completed"]
        assert len({s["utterance_id"] for s in statuses}) == 1
        assert statuses[0]["utterance_id"] == f"guidance:{event_id}"
        assert all(s["source_request_id"] is None and s["generation"] is None and
                   s["priority"] == "emergency" and s["segment_index"] == 0 for s in statuses)
        assert len(sink.starts) == 1
        assert controller.danger_delivery["state"] == "completed", controller.danger_delivery
        assert controller.danger_delivery["completion_basis"] == "single_segment_playback_completed"
        assert not [x for x in client.delivery_log if x.get("state") == "callback_error"]
        return {"event_id": event_id, "utterance_id": statuses[0]["utterance_id"],
                "states": [s["state"] for s in statuses], "segments": len(sink.starts),
                "controller_delivery": controller.danger_delivery["state"],
                "completion_basis": controller.danger_delivery["completion_basis"]}
    finally:
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()


if __name__ == "__main__":
    print(asyncio.run(run()))

"""私有TCP慢TTS取消反例：外层任务停止不等于合成线程退出。"""

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from nuo_client import NuoClient, mono_ms


ROOT = Path(__file__).resolve().parent


def fixture():
    path = ROOT / "tests/integration/test_contract_engine.py"
    spec = importlib.util.spec_from_file_location("tts_cancel_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def run(output):
    f = fixture()
    entered = threading.Event()
    release = threading.Event()

    class SlowTts(f.FakeTts):
        def synth(self, text):
            if text == "慢合成":
                entered.set()
                if not release.wait(3):
                    raise TimeoutError("测试夹具合成未释放")
            return super().synth(text)

    class SilentSink(f.FakeSink):
        def __init__(self):
            super().__init__(total_ms=80)
            self.started_texts = []

        def play(self, pcm, sample_rate, *, piece_id="", text=""):
            self.started_texts.append(text)
            return super().play(pcm, sample_rate, piece_id=piece_id, text=text)

    port = f._free_port()
    cfg = f._cfg(port)
    cfg.evidence_mode = "synthetic"
    sink = SilentSink()
    engine = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
                                 sink=sink, tts=SlowTts(), chat=f.FakeChat())
    link = f.ContractLink(cfg, engine=engine)
    engine.attach_contract(link)
    receipts = []

    async def on_receipt(message):
        receipts.append(message)

    client = NuoClient("127.0.0.1", port, instance_id="truth-main",
                       clock_id=f.CLOCK_ID, evidence_mode="synthetic", on_receipt=on_receipt)
    sink.start()
    try:
        await engine.start()
        await link.start()
        await client.connect()
        await f._wait_for(lambda: link.peer_clock_ok)
        now = mono_ms()
        event = client._envelope("guidance.event", {
            "event_id": "slow-tts", "sequence": 1, "priority": "emergency",
            "issued_mono_ms": now, "valid_until_mono_ms": now + 5000,
            "state_id": "slow-state", "text": "慢合成",
            "interrupt_policy": "preempt_ordinary", "supersedes_event_id": None})
        await client.publish([event])
        if not await asyncio.to_thread(entered.wait, 1):
            raise AssertionError("TTS线程未进入阻塞段")
        assert any(not job.done() for job in engine._tts_jobs)
        assert "慢合成" not in sink.started_texts
        cancel = client._envelope("output.cancel", {
            "scope": "guidance_event", "target_request_id": None,
            "target_event_id": "slow-tts", "old_generation": None,
            "new_generation": None, "reason": "user_ended"}, request_id="cancel-slow")
        cancel["deadline_mono_ms"] = mono_ms() + 1000
        await client.publish([cancel])
        await f._wait_for(lambda: any(m.get("type") == "output.cancel.result" and
                                        m.get("request_id") == "cancel-slow" for m in receipts))
        ack = next(m for m in receipts if m.get("type") == "output.cancel.result" and
                   m.get("request_id") == "cancel-slow")
        assert ack["data"]["compute_ended"] is False, ack
        assert ack["data"]["background_compute_exited"] is False, ack
        assert ack["data"]["reason_code"] == "BACKGROUND_COMPUTE_UNCONFIRMED", ack
        assert any(not job.done() for job in engine._tts_jobs)
        release.set()
        await f._wait_for(lambda: not engine._tts_jobs, timeout_s=2)
        await asyncio.sleep(.1)
        states = [m["data"]["state"] for m in receipts if m.get("type") == "playback.status" and
                  m["data"].get("source_event_id") == "slow-tts"]
        assert "cancelled" in states and "started" not in states and "completed" not in states
        assert "慢合成" not in sink.started_texts
        flow_entered = threading.Event()
        flow_release = threading.Event()
        def old_scene_compute():
            flow_entered.set()
            flow_release.wait(2)
        engine.state = f.InteractionState.THINKING
        engine._flow_task = asyncio.create_task(asyncio.to_thread(old_scene_compute))
        if not await asyncio.to_thread(flow_entered.wait, 1):
            raise AssertionError("旧scene计算线程未进入")
        flow_ack = await engine.contract_cancel(SimpleNamespace(
            data={"scope": "ordinary_turn", "reason": "user_barge_in"}))
        assert flow_ack["compute_ended"] is False
        assert flow_ack["reason_code"] == "BACKGROUND_COMPUTE_UNCONFIRMED"
        assert engine._untracked_flow_compute is True
        flow_release.set()
        await asyncio.sleep(.1)
        result = {"status": "pass", "eventId": "slow-tts", "states": states,
                  "cancelComputeEndedWhileThreadRunning": ack["data"]["compute_ended"],
                  "cancelBackgroundComputeExited": ack["data"]["background_compute_exited"],
                  "ttsJobsAfterRelease": len(engine._tts_jobs),
                  "guidanceSinkStarts": sink.started_texts.count("慢合成"),
                  "cancelBasis": ack["data"].get("basis"),
                  "flowCancelComputeEnded": flow_ack["compute_ended"],
                  "flowCancelReasonCode": flow_ack["reason_code"],
                  "sourceSha256": {
                      "engine": hashlib.sha256((ROOT / "src/aieyes/interaction/engine.py").read_bytes()).hexdigest(),
                      "client": hashlib.sha256((ROOT / "nuo_client.py").read_bytes()).hexdigest()}}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    finally:
        release.set()
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()


if __name__ == "__main__":
    output = ROOT / "tts_cancel_truth/result.json"
    print(asyncio.run(run(output)))

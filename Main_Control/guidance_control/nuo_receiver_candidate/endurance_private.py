"""私有 interaction.v0.1 静音耐久；明确 synthetic，不接 Nuo 活动服务或设备。"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
import time
import wave

import numpy as np

from nuo_client import NuoClient, mono_ms


ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "tests/integration/test_contract_engine.py"
HUAYAN = Path("/home/mylin/Desktop/Eyes/spatial_check/assets/observation_recovery_huayan_v2")


def fixture():
    spec = importlib.util.spec_from_file_location("endurance_fixture", FIXTURE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rss_bytes():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def run(duration_s: int, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    f = fixture()
    phrases = json.loads((HUAYAN / "phrases.json").read_text(encoding="utf-8"))
    phrase = phrases["ground_blocked"]
    wav_path = HUAYAN / "ground_blocked.wav"
    with wave.open(str(wav_path)) as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("缓存花言必须是单声道PCM16 WAV")
        sample_rate = wav.getframerate()
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("float32") / 32768
    pcm_digest = hashlib.sha256(pcm.tobytes()).hexdigest()

    class CachedHuayan(f.FakeTts):
        def synth(self, text):
            if text.rstrip("。") == phrase.rstrip("。"):
                return f.TtsAudio(pcm=pcm, sample_rate=sample_rate, text=text)
            return super().synth(text)

    class SilentSink(f.FakeSink):
        def __init__(self):
            super().__init__(total_ms=round(len(pcm) * 1000 / sample_rate))
            self.starts = Counter()
            self.stops = 0
            self.overlap = 0
            self.last_stop_ms = None
            self.hash = hashlib.sha256()

        def play(self, audio, rate, *, piece_id="", text=""):
            if self.is_playing:
                self.overlap += 1
                raise RuntimeError("静音出口有重叠播放")
            if rate != sample_rate or hashlib.sha256(np.asarray(audio).tobytes()).hexdigest() != pcm_digest:
                raise ValueError("送入静音出口的PCM与缓存花言不符")
            self.starts[piece_id] += 1
            self.hash.update(f"start:{piece_id}:{mono_ms()}".encode())
            return super().play(audio, rate, piece_id=piece_id, text=text)

        def cancel(self):
            self.stops += 1
            self.last_stop_ms = mono_ms()
            self.hash.update(f"stop:{self.last_stop_ms}".encode())
            super().cancel()

    sink = SilentSink()
    port = f._free_port()
    cfg = f._cfg(port)
    cfg.evidence_mode = "synthetic"
    cfg.timers.t01_remind_at_ms = 1_000_000
    cfg.timers.t01_initial_wait_ms = 1_000_000
    engine = f.InteractionEngine(cfg=cfg, bus=f.EventBus(), frontend=f.FakeFrontend(),
                                 sink=sink, tts=CachedHuayan(), chat=f.FakeChat())
    link = f.ContractLink(cfg, engine=engine)
    engine.attach_contract(link)
    receipt_hash = hashlib.sha256()
    sent_hash = hashlib.sha256()
    statuses = defaultdict(list)
    utterances = {}
    counts = Counter()
    cancel_receipts = {}
    client = None
    sequence = 0
    checkpoint_rows = []
    started = time.monotonic()
    next_checkpoint = started + 60
    cycles = 0
    issue_ms = {}
    deadlines = {}
    result = None

    async def on_receipt(message):
        typ = message.get("type")
        if typ == "playback.status":
            data = message["data"]
            event_id = data.get("source_event_id")
            if event_id is None or data.get("priority") != "emergency" or data.get("segment_index") != 0:
                raise AssertionError("引导回执身份或片段异常")
            if data.get("source_request_id") is not None or data.get("generation") is not None:
                raise AssertionError("引导回执混入普通话轮身份")
            utterance = data.get("utterance_id")
            if utterance != f"guidance:{event_id}":
                raise AssertionError("引导回执utterance_id不稳定")
            old = utterances.setdefault(event_id, utterance)
            if old != utterance:
                raise AssertionError("同事件更换utterance_id")
            statuses[event_id].append(data["state"])
            counts[f"playback_{data['state']}"] += 1
        elif typ == "output.cancel.result":
            cancel_receipts[message.get("request_id")] = message
            counts["cancel_result"] += 1
        elif typ == "guidance.output_connection":
            counts["disconnected"] += 1
        receipt_hash.update(json.dumps(message, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")).encode())

    async def connect():
        nonlocal client
        client = NuoClient("127.0.0.1", port, instance_id="endurance-main",
                           clock_id=f.CLOCK_ID, evidence_mode="synthetic",
                           guidance_refresh=True, on_receipt=on_receipt)
        await client.connect()
        await f._wait_for(lambda: link.peer_clock_ok, timeout_s=3)
        if not client.guidance_refresh_ready:
            raise AssertionError("guidance_refresh 未双向协商")
        counts["connections"] += 1

    async def publish(message):
        sent_hash.update(json.dumps(message, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode())
        await client.publish([message])
        if any(row.get("state") == "callback_error" for row in client.delivery_log):
            raise AssertionError("回执处理回调异常")

    def event(event_id, first_ms, seq, deadline, refresh=False):
        data = {"event_id": event_id, "sequence": seq, "priority": "emergency",
                "issued_mono_ms": first_ms, "valid_until_mono_ms": deadline,
                "state_id": f"state-{event_id}", "text": phrase,
                "interrupt_policy": "preempt_ordinary", "supersedes_event_id": None}
        if refresh:
            data["refresh"] = True
        return client._envelope("guidance.event", data)

    async def wait_state(event_id, target, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if target in statuses[event_id]:
                return
            await asyncio.sleep(.01)
        raise AssertionError(f"{event_id} 等待 {target} 超时，当前{statuses[event_id]}")

    async def stream(event_id, seconds):
        nonlocal sequence
        first = mono_ms()
        issue_ms[event_id] = first
        sequence += 1
        deadlines[event_id] = first + 500
        await publish(event(event_id, first, sequence, deadlines[event_id]))
        counts["initial_events"] += 1
        end = time.monotonic() + seconds
        next_frame = time.monotonic() + .1
        while time.monotonic() < end:
            await asyncio.sleep(max(0, next_frame - time.monotonic()))
            next_frame += .1
            sequence += 1
            deadline = mono_ms() + 500
            deadlines[event_id] = deadline
            await publish(event(event_id, first, sequence, deadline, True))
            counts["new_frame_refreshes"] += 1
        return first

    async def reject_terminal_refresh(event_id):
        nonlocal sequence
        sequence += 1
        await publish(event(event_id, issue_ms[event_id], sequence, mono_ms() + 500, True))
        await asyncio.sleep(.05)
        if statuses[event_id].count("started") != 1:
            raise AssertionError("终态事件再次起播")
        counts["terminal_refresh_dropped"] += 1

    def checkpoint():
        nonlocal next_checkpoint
        now = time.monotonic()
        if now < next_checkpoint:
            return
        row = {"elapsedS": round(now - started, 1), "cycles": cycles,
               "counts": dict(counts), "rssBytes": rss_bytes(),
               "asyncTasks": len(asyncio.all_tasks()), "threads": threading.active_count(),
               "attemptHash": sent_hash.hexdigest(), "receiptHash": receipt_hash.hexdigest(),
               "sinkHash": sink.hash.hexdigest(), "overlap": sink.overlap}
        checkpoint_rows.append(row)
        with (output / "checkpoints.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"checkpoint": row}, ensure_ascii=False), flush=True)
        if client is not None:
            if any(item.get("state") == "callback_error" for item in client.delivery_log):
                raise AssertionError("回执回调出现错误")
            client.delivery_log.clear()
        next_checkpoint += 60

    sink.start()
    try:
        await engine.start()
        await link.start()
        await connect()
        while time.monotonic() - started < duration_s:
            cycles += 1
            sustained = f"risk-{cycles}-sustained"
            await stream(sustained, 2.9)
            await wait_state(sustained, "completed", 1.0)
            if statuses[sustained].count("started") != 1 or statuses[sustained].count("completed") != 1:
                raise AssertionError("持续风险未恰好完整播放一次")
            counts["completed_once_segments"] += 1
            # 终态刷新仍有新帧，但不复活旧事件。
            sequence += 1
            await publish(event(sustained, issue_ms[sustained], sequence, mono_ms() + 500, True))
            await asyncio.sleep(.05)
            if statuses[sustained].count("started") != 1:
                raise AssertionError("已完播事件复活")
            hazard = f"risk-{cycles}-hazard"
            await stream(hazard, .2)
            await wait_state(hazard, "started", .4)
            kind = cycles % 3
            if kind == 0:
                await wait_state(hazard, "cancelled", 1.0)
                if sink.last_stop_ms is None or sink.last_stop_ms > deadlines[hazard] + 100:
                    raise AssertionError("断帧到期未及时停声")
                counts["gap_stops"] += 1
                await reject_terminal_refresh(hazard)
            elif kind == 1:
                req = f"cancel-{cycles}"
                cancel = client._envelope("output.cancel", {
                    "scope": "guidance_event", "target_request_id": None,
                    "target_event_id": hazard, "old_generation": None,
                    "new_generation": None, "reason": "endurance_target_cancel"}, request_id=req)
                cancel["deadline_mono_ms"] = mono_ms() + 1000
                await publish(cancel)
                await wait_state(hazard, "cancelled", 1.0)
                deadline = time.monotonic() + 1
                while req not in cancel_receipts and time.monotonic() < deadline:
                    await asyncio.sleep(.01)
                receipt = cancel_receipts.get(req)
                if receipt is None or receipt["data"].get("target_event_id") != hazard:
                    raise AssertionError("定向取消回执未匹配")
                counts["target_stops"] += 1
                await reject_terminal_refresh(hazard)
            else:
                before = sink.stops
                await client.close()
                await f._wait_for(lambda: sink.stops > before and not sink.is_playing, timeout_s=1)
                await connect()
                if "completed" in statuses[hazard]:
                    raise AssertionError("断线旧风险误完播")
                counts["reconnect_stops"] += 1
                sequence += 1
                try:
                    await publish(event(hazard, issue_ms[hazard], sequence,
                                        mono_ms() + 500, True))
                except ValueError as exc:
                    if "孤立刷新" not in str(exc):
                        raise
                    counts["orphan_refresh_rejected"] += 1
                else:
                    raise AssertionError("重连后孤立刷新被接受")
            if sink.overlap:
                raise AssertionError("单播放器出现重叠")
            checkpoint()
        result = {"status": "pass"}
    except BaseException as exc:
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if client is not None:
            await client.close()
        await link.stop()
        await engine.stop()
        sink.close()
        result.update({
            "mode": "synthetic/private_tcp/cached_huayan/silent_sink", "requestedDurationS": duration_s,
            "elapsedS": round(time.monotonic() - started, 3), "cycles": cycles,
            "counts": dict(counts), "eventSamples": len(statuses),
            "pcmSamples": int(len(pcm)), "pcmDurationMs": round(len(pcm) * 1000 / sample_rate),
            "rssBytes": rss_bytes(), "asyncTasksAfterStop": len(asyncio.all_tasks()),
            "threadsAfterStop": threading.active_count(), "maxOverlap": sink.overlap,
            "attemptHash": sent_hash.hexdigest(), "receiptHash": receipt_hash.hexdigest(),
            "sinkHash": sink.hash.hexdigest(), "checkpoints": len(checkpoint_rows),
            "sourceSha256": {"engine": digest(ROOT / "src/aieyes/interaction/engine.py"),
                             "server": digest(ROOT / "src/aieyes/contract/server.py"),
                             "client": digest(ROOT / "nuo_client.py"),
                             "huayanWav": digest(wav_path),
                             "phrases": digest(HUAYAN / "phrases.json")},
            "limits": "静音单进程synthetic协议耐久；非模型在线推理、声卡输出或现场30分钟验收"})
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"final": result}, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-s", type=int, default=900)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.duration_s <= 900:
        parser.error("duration must be 1..900s")
    result = asyncio.run(asyncio.wait_for(run(args.duration_s, args.output),
                                          timeout=args.duration_s + 30))
    raise SystemExit(0 if result["status"] == "pass" else 1)

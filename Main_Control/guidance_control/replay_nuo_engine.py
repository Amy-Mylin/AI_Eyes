"""隔离进程核对主控 TCP 客户端与 Nuo 实际状态机。仅将原 PCM 交给静音计时出口。"""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import wave

import numpy as np
from nuo_client import NuoClient, mono_ms


async def run(nuo, assets, trace, out, delayed, cancel_case=False):
    sys.path.insert(0, str(nuo / "src"))
    spec = importlib.util.spec_from_file_location("private_fixture", nuo / "tests/integration/test_contract_engine.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    source = json.loads(trace.read_text())["firstBlocked"]
    assert source["seq"] == 3189 and source["nearGround"] == "blocked"
    phrases = json.loads((assets / "phrases.json").read_text())
    book = {}
    for key in ("ground_seen", "ground_blocked"):
        with wave.open(str(assets / (key + ".wav"))) as wav:
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("float32") / 32768
            book[phrases[key].rstrip("。")] = fixture.TtsAudio(pcm=pcm, sample_rate=wav.getframerate(), text=phrases[key])
    class SavedAudio(fixture.FakeTts):
        def synth(self, text):
            if text.rstrip("。") == phrases["ground_blocked"].rstrip("。") and delayed:
                time.sleep(.75)
            return book.get(text.rstrip("。")) or super().synth(text)
    operations = []
    class Silent(fixture.FakeSink):
        def play(self, pcm, sample_rate, *, piece_id="", text=""):
            self.total_ms = round(len(pcm) * 1000 / sample_rate)
            operations.append(dict(op="silent_start", at=mono_ms(), text=text, piece=piece_id))
            return super().play(pcm,sample_rate,piece_id=piece_id,text=text)
        def cancel(self):
            operations.append(dict(op="silent_cancel", at=mono_ms(), active=self.is_playing))
            super().cancel()
    port = fixture._free_port()
    cfg = fixture._cfg(port)
    sink = Silent()
    engine = fixture.InteractionEngine(cfg=cfg,bus=fixture.EventBus(),frontend=fixture.FakeFrontend(),
        sink=sink, tts=SavedAudio(),chat=fixture.FakeChat(), scene=None,identity=None,
        evidence=fixture.JsonlEvidenceLogger(out / "engine.jsonl"))
    link = fixture.ContractLink(cfg,engine=engine,record=engine._record)
    engine.attach_contract(link)
    receipts = []
    async def collect(msg):
        receipts.append(dict(at=mono_ms(), message=msg))
    client = NuoClient("127.0.0.1",port,instance_id="eyes-private-check",clock_id=fixture.CLOCK_ID,
                       on_receipt=collect,evidence_mode="synthetic")
    def risks():
        return [r["message"]["data"]["state"] for r in receipts if r["message"]["type"]=="playback.status"]
    try:
        sink.start()
        await engine.start()
        await link.start()
        await client.connect()
        await fixture._wait_for(lambda: link.peer_clock_ok)
        talk = asyncio.create_task(engine._speak(phrases["ground_seen"],kind="answer"))
        await fixture._wait_for(lambda:sink.is_playing)
        issue = mono_ms()
        remaining = (source["observedNs"]+500_000_000-source["emittedNs"])//1_000_000
        event_id = "saved-3189-risk"
        msg=client._envelope("guidance.event",dict(event_id=event_id,sequence=1,priority="emergency",
            issued_mono_ms=issue,valid_until_mono_ms=issue+remaining,state_id="saved-gate-3189",
            text=phrases["ground_blocked"],interrupt_policy="preempt_ordinary",supersedes_event_id=None))
        await client.publish([msg,msg])
        await fixture._wait_for(lambda:"started" in risks() or "dropped_stale" in risks(),timeout_s=5)
        # 在另一轮专门量化播报期间定向撤销的处理时刻。
        if (cancel_case or delayed) and "started" in risks():
            cancel=client._envelope("output.cancel",dict(scope="guidance_event",target_event_id=event_id,
                target_request_id=None,old_generation=None,new_generation=None,reason="expired_event"),
                request_id="req-expired-3189")
            cancel["deadline_mono_ms"]=mono_ms()+1000
            await client.publish([cancel])
        await fixture._wait_for(lambda:any(s in risks() for s in ("completed","cancelled","dropped_stale")),timeout_s=5)
        await asyncio.sleep(.15)
        await asyncio.gather(talk,return_exceptions=True)
        onset=next((o["at"] for o in operations if o["op"]=="silent_start" and o["piece"].startswith("guidance")),None)
        return dict(source=source, mappedRemainingMs=remaining, mode="original risk decision, mapped software clock, saved Huayan PCM, private TCP and silent output", forcedDelayMs=750 if delayed else 0,
                    issueMs=issue, windowExpiresMs=issue+remaining, startAfterIssueMs=None if onset is None else onset-issue,
                    startBeforeExpiry=None if onset is None else onset<issue+remaining, playbackStates=risks(), operations=operations,
                    receipts=receipts, clientSha256=hashlib.sha256(Path(sys.modules["nuo_client"].__file__).read_bytes()).hexdigest(),
                    engineSha256=hashlib.sha256((nuo/"src/aieyes/interaction/engine.py").read_bytes()).hexdigest())
    finally:
        await client.close()
        await link.stop()
        await engine.stop()
        sink.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("nuo","assets","trace","out"):
        ap.add_argument("--"+arg,required=True,type=Path)
    ap.add_argument("--delayed",action="store_true")
    ap.add_argument("--cancel-case",action="store_true")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    result=asyncio.run(run(**vars(args)))
    (args.out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print({k:result[k] for k in ("forcedDelayMs","startAfterIssueMs","startBeforeExpiry","playbackStates")})

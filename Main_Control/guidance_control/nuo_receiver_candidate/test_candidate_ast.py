"""断网时对精确候选源码做无设备、无 Nuo 进程的定向软件检查。"""

import ast
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from typing import Any


HERE = Path(__file__).parent
SOURCE = Path(os.environ.get("NUO_CANDIDATE_SRC",
                             "/home/mylin/Desktop/Eyes/control_stack/results/nuo_receiver_candidate/src/aieyes"))


def isolated_methods(filename, class_name, names, namespace):
    path = SOURCE / filename
    if not path.exists():
        path = SOURCE / ("interaction/engine.py" if filename == "engine.py" else "contract/server.py")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    selected = [n for n in klass.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name in names]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                              ast.ClassDef(name="Candidate", bases=[], keywords=[], body=selected,
                                           decorator_list=[])], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["Candidate"]


class CandidateTest(unittest.IsolatedAsyncioTestCase):
    async def test_tts_expiry_and_cancelled_receipt(self):
        states = SimpleNamespace(IDLE=object(), SPEAKING=object(), GREETING=object(), LISTENING=object())
        C = isolated_methods("engine.py", "InteractionEngine", {"_speech_worker"},
                             {"asyncio": asyncio, "Any": Any, "InteractionState": states,
                              "mono_ms": lambda: time.monotonic_ns() // 1_000_000,
                              "split_text": lambda text, _: [text]})

        class Fake(C):
            def __init__(self):
                self.cfg = SimpleNamespace(tts=SimpleNamespace(max_segment_chars=80))
                self.state = states.IDLE
                self.frontend = SimpleNamespace(set_wake_enabled=lambda _: None)
                self._speech_gen = 1
                self._closed = False
                self.tts = SimpleNamespace(synth=lambda text: (time.sleep(.06), object())[1])
                self.played = []
                self.sink = SimpleNamespace(play=lambda *a, **k: self.played.append(k))
                self.receipts = []
                self.now_ms = lambda: time.monotonic_ns() // 1_000_000

            def _record(self, *a, **k):
                pass

            def _publish_playback(self, state, **kwargs):
                self.receipts.append((state, kwargs))

            def _flush_pending_guidance(self):
                pass

        x = Fake()
        await x._speech_worker("停步", 1, "guidance", None,
                               {"source_event_id": "e1", "valid_until_mono_ms": x.now_ms() + 10})
        self.assertEqual(x.played, [])
        self.assertIn("dropped_stale", [s for s, _ in x.receipts])
        x.receipts.clear()
        task = asyncio.create_task(x._speech_worker("停步", 1, "guidance", None,
                                                    {"source_event_id": "e2", "valid_until_mono_ms": x.now_ms() + 500}))
        await asyncio.sleep(.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(any(s == "cancelled" and k["meta"]["source_event_id"] == "e2"
                            for s, k in x.receipts))

    async def test_target_cancel_and_ordinary_preserves_emergency(self):
        C = isolated_methods("engine.py", "InteractionEngine", {"contract_cancel"},
                             {"asyncio": asyncio, "Any": Any,
                              "cancel_result_data": lambda **kwargs: kwargs})

        class Fake(C):
            def __init__(self):
                self._playback_priority = {"priority": "emergency", "source_event_id": "active"}
                self._guidance_pending = None
                self._guidance_cancelled = set()
                self._guidance_records = {}
                self._flow_task = None
                self._qa_gen = 0
                self.interrupts = 0

            async def _interrupt_speech(self, **kwargs):
                self.interrupts += 1

            def _record(self, *a, **k):
                pass

        x = Fake()
        await x.contract_cancel(SimpleNamespace(data={"scope": "ordinary_session", "reason": "stop"}))
        await x.contract_cancel(SimpleNamespace(data={"scope": "guidance_event",
                                                     "target_event_id": "other", "reason": "stale"}))
        self.assertEqual(x.interrupts, 0)
        result = await x.contract_cancel(SimpleNamespace(data={"scope": "guidance_event",
                                                              "target_event_id": "active", "reason": "stale"}))
        self.assertEqual(x.interrupts, 1)
        self.assertTrue(result["device_stopped"])

    async def test_server_does_not_block_cancel_worker_on_long_guidance(self):
        class Logger:
            def warning(self, *a):
                pass

            def exception(self, *a):
                pass

        C = isolated_methods("server.py", "ContractServer",
                             {"_dispatch_event", "_run_guidance", "_cancel_event_tasks"},
                             {"asyncio": asyncio, "Any": Any, "Message": object,
                              "ProtocolError": ValueError, "logger": Logger()})
        x = C()
        x._event_tasks = set()
        x._peer_role_allowed = lambda _: True
        x.handler = SimpleNamespace(guidance_event=lambda _: asyncio.sleep(.5))
        msg = SimpleNamespace(type="guidance.event", role="main_control")
        start = time.monotonic()
        await x._dispatch_event(msg)
        self.assertLess(time.monotonic() - start, .1)
        self.assertTrue(x._event_tasks)
        await x._cancel_event_tasks()

    async def test_foreign_refresh_cannot_stop_current_guidance(self):
        C = isolated_methods("engine.py", "InteractionEngine", {"handle_guidance_event"},
                             {"Any": Any, "mono_ms": lambda: time.monotonic_ns() // 1_000_000,
                              "CLOCK_ID": "aieyes-monotonic-boot"})

        class Fake(C):
            def __init__(self):
                self._guidance_records = {"risk": {"source": ("main", "aieyes-monotonic-boot")}}
                self._guidance_source = ("main", "aieyes-monotonic-boot")
                self._guidance_seen = {"risk": 1}
                self._guidance_cancelled = set()
                self._guidance_sequence = 1
                self._playback_priority = {"source_event_id": "risk"}
                self._guidance_pending = None
                self.contract = SimpleNamespace(peer_clock_ok=True,
                                                peer={"service": {"instance_id": "main"}})
                self.stops = 0

            def _record(self, *a, **k):
                pass

            def _silence_now(self):
                self.stops += 1

        x = Fake()
        before = x._guidance_records["risk"]
        await x.handle_guidance_event(SimpleNamespace(data={"event_id": "risk", "refresh": True},
                                                      producer={"role": "main_control", "instance_id": "alien"},
                                                      clock_id="aieyes-monotonic-boot", evidence_mode="live"))
        self.assertIs(x._guidance_records["risk"], before)
        self.assertEqual(x.stops, 0)
        self.assertEqual(x._playback_priority["source_event_id"], "risk")


if __name__ == "__main__":
    unittest.main()

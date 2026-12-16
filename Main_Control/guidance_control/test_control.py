import unittest
from unittest.mock import patch

from control import GuidanceControl


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.c = GuidanceControl(instance_id="test", fixture_mode=True)

    def evidence(self, now=100, text="向前一小段", route=False, priority="navigation"):
        d = {"clock_id": "fixture-clock", "sequence": now, "observed_mono_ms": now,
             "valid_until_mono_ms": now + 300,
             "space": {"schema": "synthetic-guidance-approval.v1", "approved": True,
                       "movement_permission": True, "state_id": f"space-{now}",
                       "source_ref": "synthetic-main-approval", "coordinate_frame": "body_forward",
                       "valid_until_mono_ms": now + 300, "text": text},
             "priority": priority}
        if route:
            d["route"] = {"schema": "synthetic-route-approval.v1", "approved": True,
                          "route_id": "route-1", "position_id": "position-1",
                          "source_ref": "synthetic-route", "text": "沿路线前进", "valid_until_mono_ms": now + 300,
                          "position_valid_until_mono_ms": now + 250}
        return {"type": "guidance.evidence", "timestamp_mono_ms": now,
                "clock_id": "fixture-clock", "producer": {"role": "test_fixture", "instance_id": "fixture-1"},
                "evidence_mode": "synthetic", "data": d}

    def intent(self, action, now=110, req=None, transcript=None, kind="local"):
        phrase = {"start_guidance": "带我走短路线" if kind == "route" else "开始引导",
                  "pause_guidance": "暂停", "resume_guidance": "继续", "end_guidance": "结束",
                  "repeat_guidance": "重复"}[action]
        return {"schema_version": "interaction.v0.1", "type": "control.intent",
                "message_id": f"m-{req or action}", "request_id": req or action,
                "session_id": "session-1", "timestamp_mono_ms": now, "deadline_mono_ms": now + 100,
                "clock_id": "fixture-clock", "producer": {"role": "test_fixture", "instance_id": "fixture-voice"},
                "evidence_mode": "synthetic",
                "data": {"action": action, "utterance_id": f"u-{req or action}",
                         "final_transcript": transcript or phrase, "asr_stage": "final",
                         "source_kind": "synthetic_fixture", "user_confirmed": True,
                         "target_ref": {"kind": kind, "route_id": "route-1" if kind == "route" else None,
                                        "name": "短路线" if kind == "route" else None}}}

    @staticmethod
    def cancel_ack(cancel, now=131):
        return {"type": "output.cancel.result", "schema_version": "interaction.v0.1",
                "evidence_mode": "synthetic", "clock_id": "fixture-clock", "status": "ok",
                "timestamp_mono_ms": now, "request_id": cancel["request_id"],
                "reply_to": cancel["message_id"],
                "producer": {"role": "test_fixture", "instance_id": "fixture-output"},
                "data": {"target_event_id": cancel["data"]["target_event_id"],
                         "device_stopped": True, "queue_cleared": True,
                         "background_compute_exited": False}}

    @staticmethod
    def playback_status(event, now, state="completed", segment=0):
        return {"type": "playback.status", "schema_version": "interaction.v0.1",
                "evidence_mode": "synthetic", "clock_id": "fixture-clock",
                "timestamp_mono_ms": now, "producer": {"role": "test_fixture", "instance_id": "fixture-output"},
                "data": {"source_event_id": event, "source_request_id": None,
                         "utterance_id": "u1", "segment_index": segment, "generation": None,
                         "priority": "navigation", "state": state,
                         "occurred_mono_ms": now, "start_basis": "device_write" if state == "started" else None,
                         "reason_code": None}}

    @staticmethod
    def types(out):
        return [x["type"] for x in out]

    def test_local_route_repeat_pause_resume_end_and_late_status(self):
        self.c.handle(self.evidence(route=True))
        out = self.c.handle(self.intent("start_guidance", kind="route"))
        self.assertIn("guidance.event", self.types(out))
        event = next(x for x in out if x["type"] == "guidance.event")["data"]["event_id"]
        self.assertEqual(self.c.mode, "active_route")
        out = self.c.handle(self.intent("repeat_guidance", 120))
        repeat_cancel = next(x for x in out if x["type"] == "output.cancel")
        self.assertEqual(self.types(out).count("guidance.event"), 1)
        self.assertIn("output.cancel", self.types(out))
        out = self.c.handle(self.intent("pause_guidance", 130))
        self.assertEqual(self.c.mode, "paused")
        self.assertEqual([x["data"]["text"] for x in out if x["type"] == "guidance.event"], [])
        self.assertEqual(next(x for x in out if x["type"] == "control.result")["data"]["operation_state"], "completed")
        self.assertTrue(next(x for x in out if x["type"] == "control.result")["data"]["output_cancel_pending"])
        for cancel in [x for x in out if x["type"] == "output.cancel"]:
            self.c.handle(self.cancel_ack(cancel))
        self.assertEqual(self.c.output_stop, "unknown")
        self.c.handle(self.cancel_ack(repeat_cancel))
        self.assertEqual(self.c.output_stop, "confirmed")
        self.assertEqual(self.types(self.c.handle(self.intent("pause_guidance", 131, req="pause-again"))).count("guidance.event"), 0)
        self.assertEqual(self.types(self.c.handle(self.evidence(140, priority="emergency"))).count("guidance.event"), 0)
        self.assertFalse(next(x for x in self.c.handle(self.intent("resume_guidance", 145)) if x["type"] == "control.result")["data"]["accepted"])
        self.c.handle(self.evidence(160, route=True))
        self.assertIn("guidance.event", self.types(self.c.handle(self.intent("resume_guidance", 170, req="resume-2"))))
        self.c.handle(self.intent("end_guidance", 180))
        self.assertEqual(self.c.mode, "idle")
        self.c.handle(self.playback_status(event, 181))
        self.assertEqual(self.c.mode, "idle")
        self.assertNotIn(event, self.c.playback)

    def test_negation_partial_expiry_and_permission(self):
        self.c.handle(self.evidence())
        self.assertFalse(next(x for x in self.c.handle(self.intent("start_guidance", transcript="不要开始")) if x["type"] == "control.result")["data"]["accepted"])
        partial = self.intent("start_guidance", req="partial")
        partial["data"]["asr_stage"] = "partial"
        self.assertFalse(next(x for x in self.c.handle(partial) if x["type"] == "control.result")["data"]["accepted"])
        self.c.last_evidence["space"]["approved"] = False
        self.assertEqual(next(x for x in self.c.handle(self.intent("start_guidance", req="unapproved")) if x["type"] == "control.result")["data"]["reason_code"], "SPACE_NOT_APPROVED")
        self.c.handle(self.evidence())
        self.assertEqual(next(x for x in self.c.handle(self.intent("start_guidance", now=500, req="expired")) if x["type"] == "control.result")["data"]["reason_code"], "STALE_STATE")

    def test_disconnect_cancel_ack_and_idempotency(self):
        self.c.handle(self.evidence())
        start = self.intent("start_guidance")
        first = self.c.handle(start)
        self.assertEqual(self.c.handle(start), [next(x for x in first if x["type"] == "control.result")])
        out = self.c.handle({"type": "guidance.connection", "timestamp_mono_ms": 120,
                             "data": {"connected": False}})
        cancel = next(x for x in out if x["type"] == "output.cancel")
        self.assertEqual(self.c.output_stop, "unknown")
        self.c.handle(self.cancel_ack(cancel, 121))
        self.assertEqual(self.c.output_stop, "unknown")
        self.c.handle({"type": "guidance.connection", "timestamp_mono_ms": 130,
                       "data": {"connected": True}})
        self.assertIsNone(self.c.last_evidence)

    def test_real_spatial_v2_cannot_authorize(self):
        msg = self.evidence()
        msg["data"]["space"].update(schema="spatial-check-result.v2", movement_permission=False)
        self.c.handle(msg)
        result = self.c.handle(self.intent("start_guidance"))
        self.assertNotIn("guidance.event", self.types(result))
        self.assertEqual(next(x for x in result if x["type"] == "control.result")["data"]["reason_code"], "SPACE_NOT_APPROVED")

    def test_emergency_and_expiry(self):
        self.c.handle(self.evidence())
        self.c.handle(self.intent("start_guidance"))
        danger = self.evidence(120)
        danger["data"]["priority"] = "emergency"
        danger["data"]["space"]["approved"] = False
        danger["data"]["danger"] = {"source_ref": "synthetic-risk", "state_id": "risk-1",
                                    "text": "请停下", "valid_until_mono_ms": 200}
        out = self.c.handle(danger)
        self.assertEqual(next(x for x in out if x["type"] == "guidance.event")["data"]["priority"], "emergency")
        out = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 500})
        self.assertEqual(next(x for x in out if x["type"] == "guidance.event")["data"]["priority"], "emergency")
        self.assertEqual(self.types(self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 501})).count("guidance.event"), 0)

    def test_live_scene_and_intent_guard(self):
        c = GuidanceControl(instance_id="live-test")
        with patch("control.time.monotonic_ns", return_value=100_000_000):
            c.handle({"type": "capabilities.result", "schema_version": "interaction.v0.1", "status": "ok",
                      "timestamp_mono_ms": 100, "clock_id": "host-clock", "evidence_mode": "live",
                      "producer": {"role": "main_control", "instance_id": "main-1"},
                      "data": {"scene_state": True}})
            c.handle({"type": "scene.result", "schema_version": "interaction.v0.1", "status": "ok",
                      "timestamp_mono_ms": 100, "clock_id": "host-clock", "evidence_mode": "live",
                      "producer": {"role": "main_control", "instance_id": "main-1"},
                      "data": {"state_id": "s1", "sequence": 1, "observed_mono_ms": 90,
                               "valid_until_mono_ms": 300, "coordinate_frame": "body_forward",
                               "navigation": {"decision": "pass", "movement_permission": True,
                                              "speech_fact": "向前一小段"}}})
            c.handle({"type": "capabilities.result", "schema_version": "interaction.v0.1", "status": "ok",
                      "timestamp_mono_ms": 100, "clock_id": "host-clock", "evidence_mode": "live",
                      "producer": {"role": "interaction", "instance_id": "player-1"},
                      "data": {"playback": True}})
            base = self.intent("start_guidance")
            base.update(producer={"role": "interaction", "instance_id": "voice-1"},
                        evidence_mode="live", clock_id="host-clock")
            base["data"].update(source_kind="final_asr", final_transcript="不要开始")
            self.assertEqual(next(x for x in c.handle(base) if x["type"] == "control.result")["data"]["reason_code"], "NEGATED_INTENT")
            base["request_id"] = "start-real"
            base["data"]["final_transcript"] = "开始引导"
            out = c.handle(base)
            self.assertIn("guidance.event", self.types(out))
            neg = self.intent("pause_guidance", req="neg-pause")
            neg.update(producer={"role": "interaction", "instance_id": "voice-1"},
                       evidence_mode="live", clock_id="host-clock")
            neg["data"].update(source_kind="final_asr", final_transcript="不要暂停")
            self.assertEqual(next(x for x in c.handle(neg) if x["type"] == "control.result")["data"]["reason_code"], "AMBIGUOUS_INTENT")
            correction = self.intent("pause_guidance", req="correction")
            correction.update(producer={"role": "interaction", "instance_id": "voice-1"},
                              evidence_mode="live", clock_id="host-clock")
            correction["data"].update(source_kind="final_asr", final_transcript="不是结束，是暂停")
            self.assertEqual(next(x for x in c.handle(correction) if x["type"] == "control.result")["data"]["operation_state"], "completed")
            self.assertEqual(c.mode, "paused")
            c.handle({"type": "output.cancel", "schema_version": "interaction.v0.1",
                      "timestamp_mono_ms": 100, "producer": {"role": "interaction"},
                      "data": {"scope": "ordinary_turn"}})
            self.assertEqual(c.mode, "paused")

    def test_replayed_evidence_and_route_deadline(self):
        self.c.handle(self.evidence(route=True))
        out = self.c.handle(self.intent("start_guidance", kind="route"))
        event = next(x for x in out if x["type"] == "guidance.event")
        self.assertEqual(event["data"]["valid_until_mono_ms"], 350)
        old = self.evidence(90, route=True)
        self.c.handle(old)
        self.assertEqual(self.c.last_evidence["sequence"], 100)
        out = self.c.handle({"type": "guidance.status.get", "timestamp_mono_ms": 360})
        self.assertIn("guidance.event", self.types(out))

    def test_playback_segment_and_cancel_identity(self):
        self.c.handle(self.evidence())
        out = self.c.handle(self.intent("start_guidance"))
        event = next(x for x in out if x["type"] == "guidance.event")["data"]["event_id"]
        self.c.handle(self.playback_status(event, 115, "completed", segment=0))
        self.c.handle(self.playback_status(event, 116, "started", segment=1))
        self.assertEqual(len(self.c.playback), 2)
        self.c.handle(self.playback_status(event, 117, "queued", segment=1))
        self.assertEqual(self.c.playback[f"{event}:u1:1"]["state"], "started")
        pause = self.c.handle(self.intent("pause_guidance", 120))
        cancel = next(x for x in pause if x["type"] == "output.cancel")
        bad = self.cancel_ack(cancel, 121)
        bad["reply_to"] = "wrong"
        with self.assertRaises(ValueError):
            self.c.handle(bad)
        self.assertEqual(self.c.output_stop, "unknown")
        self.c.handle(self.cancel_ack(cancel, 122))
        self.assertEqual(self.c.output_stop, "confirmed")

    def test_live_rejects_synthetic_scene_and_wrong_output_instance(self):
        c = GuidanceControl(instance_id="live-test")
        with patch("control.time.monotonic_ns", return_value=100_000_000):
            caps = {"type": "capabilities.result", "schema_version": "interaction.v0.1",
                    "status": "ok", "evidence_mode": "live", "clock_id": "host-clock",
                    "producer": {"role": "main_control", "instance_id": "main-1"},
                    "data": {"scene_state": True}}
            c.handle(caps)
            scene = {"type": "scene.result", "schema_version": "interaction.v0.1",
                     "status": "ok", "evidence_mode": "synthetic", "clock_id": "host-clock",
                     "producer": {"role": "main_control", "instance_id": "main-1"},
                     "data": {"state_id": "s1", "sequence": 1, "observed_mono_ms": 90,
                              "valid_until_mono_ms": 300, "coordinate_frame": "body_forward",
                              "navigation": {"decision": "pass", "movement_permission": True,
                                             "speech_fact": "向前一小段"}}}
            with self.assertRaises(ValueError):
                c.handle(scene)
            scene["evidence_mode"] = "live"
            c.handle(scene)
            output_caps = dict(caps, producer={"role": "interaction", "instance_id": "player-1"},
                               data={"playback": True})
            c.handle(output_caps)
            intent = self.intent("start_guidance")
            intent.update(producer={"role": "interaction", "instance_id": "voice-1"},
                          evidence_mode="live", clock_id="host-clock")
            intent["data"]["source_kind"] = "final_asr"
            out = c.handle(intent)
            event = next(x for x in out if x["type"] == "guidance.event")["data"]["event_id"]
            ack = self.playback_status(event, 100, "started")
            ack.update(evidence_mode="live", clock_id="host-clock",
                       producer={"role": "interaction", "instance_id": "old-player"})
            with self.assertRaises(ValueError):
                c.handle(ack)

    def test_route_conflicting_sentence_rejected(self):
        self.c.handle(self.evidence(route=True))
        bad = self.intent("start_guidance", kind="route", transcript="带我走短路线但先别走")
        result = self.c.handle(bad)
        self.assertFalse(next(x for x in result if x["type"] == "control.result")["data"]["accepted"])

    def test_output_disconnect_expires_event_and_requires_new_evidence(self):
        self.c.handle(self.evidence())
        out = self.c.handle(self.intent("start_guidance"))
        event = next(x for x in out if x["type"] == "guidance.event")["data"]["event_id"]
        out = self.c.handle({"type": "guidance.output_connection", "timestamp_mono_ms": 120,
                             "data": {"connected": False}})
        self.assertIn("output.cancel", self.types(out))
        self.assertIsNone(self.c.current_event_id)
        with self.assertRaises(ValueError):
            self.c.handle(self.playback_status(event, 121, "started"))
        self.c.handle({"type": "guidance.output_connection", "timestamp_mono_ms": 130,
                       "data": {"connected": True}})
        self.assertIsNone(self.c.last_evidence)
        self.c.handle(self.evidence(140))
        self.assertEqual(self.c.last_evidence["observed_mono_ms"], 140)

    def test_same_text_new_evidence_cancels_expired_event_without_replay(self):
        self.c.handle(self.evidence())
        out = self.c.handle(self.intent("start_guidance"))
        old = next(x for x in out if x["type"] == "guidance.event")["data"]["event_id"]
        self.c.handle(self.evidence(300))
        out = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 450})
        self.assertIn("output.cancel", self.types(out))
        self.assertNotIn("guidance.event", self.types(out))
        self.assertIsNone(self.c.current_event_id)
        self.assertTrue(self.c.events[old]["cancelled"])
        out = self.c.handle(self.intent("repeat_guidance", 460))
        self.assertIn("guidance.event", self.types(out))

    def test_live_capability_restart_and_same_instance_sequence(self):
        c = GuidanceControl(instance_id="live-test")
        with patch("control.time.monotonic_ns", return_value=100_000_000):
            cap = {"type": "capabilities.result", "schema_version": "interaction.v0.1",
                   "status": "ok", "evidence_mode": "live", "clock_id": "host-clock",
                   "producer": {"role": "main_control", "instance_id": "main-A"},
                   "data": {"scene_state": True}}
            c.handle(cap)
            scene = {"type": "scene.result", "schema_version": "interaction.v0.1", "status": "ok",
                     "evidence_mode": "live", "clock_id": "host-clock",
                     "producer": {"role": "main_control", "instance_id": "main-A"},
                     "data": {"state_id": "s1", "sequence": 5, "observed_mono_ms": 90,
                              "valid_until_mono_ms": 300, "coordinate_frame": "body_forward",
                              "navigation": {"decision": "pass", "movement_permission": True,
                                             "speech_fact": "向前一小段"}}}
            c.handle(scene)
            c.handle(cap)
            self.assertEqual(c.evidence_sequence, 5)
            changed = dict(cap, producer={"role": "main_control", "instance_id": "main-B"})
            c.handle(changed)
            self.assertIsNone(c.last_evidence)
            self.assertEqual(c.evidence_sequence, -1)

    def test_malformed_and_new_stale_evidence(self):
        with self.assertRaises(ValueError):
            self.c.handle([])
        self.c.handle(self.evidence())
        self.c.handle(self.intent("start_guidance"))
        for bad_data in ({"space": []}, {"space": {"valid_until_mono_ms": None}},
                         {"route": "bad"}, {"valid_until_mono_ms": "400"}):
            bad = self.evidence(120)
            bad["data"].update(bad_data)
            with self.assertRaises(ValueError):
                self.c.handle(bad)
            self.assertEqual(self.c.last_evidence["sequence"], 100)
        stale = self.evidence(120)
        stale["data"]["valid_until_mono_ms"] = 119
        out = self.c.handle(stale)
        self.assertIn("output.cancel", self.types(out))
        self.assertEqual(self.c.last_reason, "STALE_STATE")

    def test_scene_navigation_malformed(self):
        c = GuidanceControl(instance_id="live-test")
        with patch("control.time.monotonic_ns", return_value=100_000_000):
            c.handle({"type": "capabilities.result", "schema_version": "interaction.v0.1",
                      "status": "ok", "evidence_mode": "live", "clock_id": "host-clock",
                      "producer": {"role": "main_control", "instance_id": "main-1"},
                      "data": {"scene_state": True}})
            for malformed in ("bad", ["pass"]):
                with self.assertRaises(ValueError):
                    c.handle({"type": "scene.result", "schema_version": "interaction.v0.1",
                              "status": "ok", "evidence_mode": "live", "clock_id": "host-clock",
                              "producer": {"role": "main_control", "instance_id": "main-1"},
                              "data": {"navigation": malformed}})
            self.assertIsNone(c.last_evidence)


if __name__ == "__main__":
    unittest.main()

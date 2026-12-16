"""同一实际风险短句的交付状态与补发边界。"""

import unittest

from control import GuidanceControl
from test_control import ControlTest


class DangerDeliveryTest(unittest.TestCase):
    def setUp(self):
        self.h = ControlTest()
        self.h.setUp()
        self.c = GuidanceControl(instance_id="danger-test", fixture_mode=True,
                                 single_segment_confirmed=True)
        self.c.handle(self.h.evidence(100))
        self.c.handle(self.h.intent("start_guidance", 110))

    def risk(self, when, text="请停下，前方有阻挡。"):
        m = self.h.evidence(when)
        m["data"].update(priority="emergency", danger={"source_ref": f"frame-{when}",
                          "state_id": f"risk-{when}", "text": text,
                          "valid_until_mono_ms": when + 300})
        m["data"]["space"]["approved"] = False
        return m

    @staticmethod
    def dangers(output):
        return [x for x in output if x["type"] == "guidance.event" and
                x["data"]["priority"] == "emergency"]

    def ack(self, output, when):
        for cancel in [x for x in output if x["type"] == "output.cancel"]:
            self.c.handle(self.h.cancel_ack(cancel, when))

    def test_started_retries_on_new_risk_after_cancel_ack(self):
        first = self.c.handle(self.risk(200))
        event = self.dangers(first)[0]["data"]["event_id"]
        self.ack(first, 201)
        started = self.h.playback_status(event, 210, "started")
        started["data"]["priority"] = "emergency"
        self.c.handle(started)
        self.c.handle(self.risk(300))
        self.c.handle(self.risk(400))
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 500})
        self.ack(expired, 501)
        for when in (600, 700, 800, 900):
            out = self.c.handle(self.risk(when))
            self.assertEqual(len(self.dangers(out)), 1 if when == 700 else 0)
        self.assertEqual(self.c.danger_delivery["attempts"], 2)

    def test_withdraw_only_current_risk_and_allow_a_new_identically_worded_one(self):
        initial = self.c.handle(self.risk(200))
        first_id = self.dangers(initial)[0]["data"]["event_id"]
        self.ack(initial, 201)
        self.assertEqual(self.c.withdraw_observed_risk("unrelated-risk", 205), [])
        withdrawn = self.c.withdraw_observed_risk("risk-200", 210)
        self.assertEqual([x["data"]["target_event_id"] for x in withdrawn], [first_id])
        self.assertFalse(self.c.danger_active)
        self.assertIsNone(self.c.last_evidence)
        self.assertEqual(self.c.withdraw_observed_risk("risk-200", 211), [])
        self.ack(withdrawn, 212)
        second = self.dangers(self.c.handle(self.risk(225)))
        self.assertEqual(len(second), 1)
        self.assertNotEqual(second[0]["data"]["event_id"], first_id)

    def test_completed_stays_quiet_and_unknown_completion_is_conservative(self):
        first = self.c.handle(self.risk(200))
        event = self.dangers(first)[0]["data"]["event_id"]
        self.ack(first, 201)
        completed = self.h.playback_status(event, 210, "completed")
        completed["data"]["priority"] = "emergency"
        self.c.handle(completed)
        self.c.handle(self.risk(300))
        self.c.handle(self.risk(400))
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 500})
        self.ack(expired, 501)
        self.assertFalse(self.dangers(self.c.handle(self.risk(700))))
        self.assertEqual(self.c.danger_delivery["state"], "completed")

        other = GuidanceControl(instance_id="unknown", fixture_mode=True)
        other.handle(self.h.evidence(100))
        other.handle(self.h.intent("start_guidance", 110))
        first = other.handle(self.risk(200))
        event = self.dangers(first)[0]["data"]["event_id"]
        completed["data"]["source_event_id"] = event
        other.handle(completed)
        self.assertEqual(other.danger_delivery["state"], "completion_unverified")

    def test_no_ack_no_overlap_and_no_tick_frame_expires_old_event(self):
        first = self.c.handle(self.risk(200))
        self.ack(first, 201)
        expired = self.c.handle(self.risk(500))
        self.assertTrue(any(x["type"] == "output.cancel" for x in expired))
        self.assertFalse(self.dangers(expired))
        self.assertFalse(self.dangers(self.c.handle(self.risk(700))))
        self.assertEqual(self.c.danger_delivery["state"], "cancel_unconfirmed")

    def test_old_observation_after_ack_does_not_retry(self):
        first = self.c.handle(self.risk(200))
        self.ack(first, 201)
        self.c.handle(self.risk(300))
        self.c.handle(self.risk(400))
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 500})
        self.ack(expired, 501)
        old = self.risk(600)
        old["data"]["observed_mono_ms"] = 500
        self.assertFalse(self.dangers(self.c.handle(old)))
        self.assertEqual(self.c.danger_delivery["state"], "waiting_fresh_evidence")

    def test_retry_budget_and_new_risk_reset(self):
        first = self.c.handle(self.risk(200))
        self.ack(first, 201)
        self.c.handle(self.risk(400))
        for when, next_when in ((500, 700), (1000, 1200)):
            if when == 1000:
                self.c.handle(self.risk(900))
            expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": when})
            self.ack(expired, when + 1)
            self.assertEqual(len(self.dangers(self.c.handle(self.risk(next_when)))), 1)
        self.c.handle(self.risk(1400))
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 1500})
        self.ack(expired, 1501)
        self.assertFalse(self.dangers(self.c.handle(self.risk(1700))))
        self.assertEqual(self.c.danger_delivery["state"], "undelivered_exhausted")
        different = self.c.handle(self.risk(1800, "请停下，前方有移动物。"))
        self.assertEqual(len(self.dangers(different)), 1)
        self.assertEqual(self.c.danger_delivery["attempts"], 1)

    def test_clear_then_same_risk_and_navigation(self):
        first = self.c.handle(self.risk(200))
        self.ack(first, 201)
        clear = self.c.handle(self.h.evidence(300))
        self.ack(clear, 301)
        self.assertIsNone(self.c.danger_delivery)
        route = self.c.handle(self.h.evidence(400))
        self.assertFalse(self.dangers(route))
        again = self.c.handle(self.risk(500))
        self.assertEqual(len(self.dangers(again)), 1)
        self.assertEqual(self.c.danger_delivery["attempts"], 1)

    def test_pause_end_and_late_receipt_do_not_restore(self):
        first = self.c.handle(self.risk(200))
        self.ack(first, 201)
        event = self.dangers(first)[0]["data"]["event_id"]
        pause = self.c.handle(self.h.intent("pause_guidance", 220))
        self.assertIsNone(self.c.danger_delivery)
        self.assertFalse(self.dangers(self.c.handle(self.risk(300))))
        self.c.handle(self.h.intent("end_guidance", 320))
        self.ack(pause, 321)
        late = self.h.playback_status(event, 322, "completed")
        late["data"]["priority"] = "emergency"
        self.c.handle(late)
        self.assertEqual(self.c.mode, "idle")
        self.assertIsNone(self.c.danger_delivery)

    def test_tick_does_not_retry_and_fail_safe_is_separate(self):
        first = self.c.handle(self.risk(200))
        self.ack(first, 201)
        self.c.handle(self.risk(300))
        self.c.handle(self.risk(400))
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 500})
        self.ack(expired, 501)
        tick = self.dangers(self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 700}))
        self.assertFalse([x for x in tick if x["data"]["text"] == "请停下，前方有阻挡。"])
        self.assertEqual(self.c.danger_delivery["attempts"], 1)
        self.c.handle(self.h.evidence(800))
        self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 1200})
        self.assertIsNone(self.c.danger_delivery)

    def test_changed_danger_first_preempts_but_retry_waits_old_danger_ack(self):
        a = self.c.handle(self.risk(200, "危险A"))
        self.ack(a, 201)
        b = self.c.handle(self.risk(250, "危险B"))
        self.assertEqual(len(self.dangers(b)), 1)
        cancel_a = next(x for x in b if x["type"] == "output.cancel")
        self.c.handle(self.risk(400, "危险B"))
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 550})
        self.ack(expired, 551)
        self.assertFalse(self.dangers(self.c.handle(self.risk(750, "危险B"))))
        self.assertEqual(self.c.danger_delivery["state"], "cancel_unconfirmed")
        self.c.handle(self.h.cancel_ack(cancel_a, 751))
        self.assertEqual(len(self.dangers(self.c.handle(self.risk(800, "危险B")))), 1)

    def test_fail_safe_same_words_does_not_claim_observed_risk_episode(self):
        generic = "停下。"
        self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 500})
        self.assertEqual(self.c.danger_origin, "fail_safe")
        self.assertIsNone(self.c.danger_delivery)
        observed = self.c.handle(self.risk(600, generic))
        self.assertEqual(len(self.dangers(observed)), 1)
        self.assertEqual(self.c.danger_origin, "observation")
        self.assertEqual(self.c.danger_delivery["attempts"], 1)

    def test_expiry_fail_safe_does_not_wash_same_risk_budget_or_cancel(self):
        first = self.c.handle(self.risk(200, "危险A"))
        self.ack(first, 201)
        event = self.dangers(first)[0]["data"]["event_id"]
        started = self.h.playback_status(event, 210, "started")
        started["data"]["priority"] = "emergency"
        self.c.handle(started)
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 500})
        cancel_a = next(x for x in expired if x["type"] == "output.cancel")
        self.assertEqual(self.c.danger_origin, "fail_safe")
        self.assertEqual(self.c.danger_delivery["attempts"], 1)
        observed = self.c.handle(self.risk(510, "危险A"))
        self.assertFalse(self.dangers(observed))
        self.assertEqual(self.c.danger_delivery["attempts"], 1)
        self.assertEqual(self.c.danger_delivery["state"], "cancel_unconfirmed")
        self.c.handle(self.h.cancel_ack(cancel_a, 511))
        for cancel in [x for x in observed if x["type"] == "output.cancel"]:
            self.c.handle(self.h.cancel_ack(cancel, 512))
        retried = self.c.handle(self.risk(700, "危险A"))
        self.assertEqual(len(self.dangers(retried)), 1)
        self.assertEqual(self.c.danger_delivery["attempts"], 2)

    def test_danger_clear_changed_navigation_waits_cancel_and_new_frame(self):
        risk = self.c.handle(self.risk(200, "危险A"))
        self.ack(risk, 201)
        clear = self.c.handle(self.h.evidence(260, text="向左转"))
        cancel = next(x for x in clear if x["type"] == "output.cancel")
        self.assertFalse([x for x in clear if x["type"] == "guidance.event" and x["data"]["priority"] == "navigation"])
        blocked = self.c.handle(self.h.evidence(300, text="向左转"))
        self.assertFalse([x for x in blocked if x["type"] == "guidance.event" and x["data"]["priority"] == "navigation"])
        self.assertEqual(self.c.last_reason, "DANGER_CANCEL_UNCONFIRMED")
        self.c.handle(self.h.cancel_ack(cancel, 301))
        repeat_old = self.c.handle(self.h.intent("repeat_guidance", 302))
        self.assertEqual(next(x for x in repeat_old if x["type"] == "control.result")["data"]["reason_code"], "NEED_FRESH_EVIDENCE")
        fresh = self.c.handle(self.h.evidence(310, text="向左转"))
        self.assertEqual(len([x for x in fresh if x["type"] == "guidance.event" and x["data"]["priority"] == "navigation"]), 1)

    def test_repeat_during_active_risk_cannot_emit_navigation(self):
        danger = self.risk(200, "危险A")
        danger["data"]["space"]["approved"] = True
        self.c.handle(danger)
        result = self.c.handle(self.h.intent("repeat_guidance", 210))
        self.assertEqual(next(x for x in result if x["type"] == "control.result")["data"]["reason_code"], "DANGER_ACTIVE")
        self.assertFalse([x for x in result if x["type"] == "guidance.event" and x["data"]["priority"] == "navigation"])
        self.assertTrue(self.c.danger_active)


if __name__ == "__main__":
    unittest.main()

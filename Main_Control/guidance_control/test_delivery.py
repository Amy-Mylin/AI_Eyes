"""导航短句交付与有界补发的合成协议回归。"""

import unittest

from control import GuidanceControl
from test_control import ControlTest


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        self.helper = ControlTest()
        self.helper.setUp()
        self.c = GuidanceControl(instance_id="delivery-test", fixture_mode=True,
                                 single_segment_confirmed=True)
        self.c.handle(self.helper.evidence(100))
        start = self.c.handle(self.helper.intent("start_guidance", 110))
        self.first = next(x for x in start if x["type"] == "guidance.event")["data"]["event_id"]

    def event(self, output):
        return [x for x in output if x["type"] == "guidance.event" and x["data"]["priority"] == "navigation"]

    def expire_ack(self, when, *, ack=True, stopped=True):
        out = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": when})
        cancels = [x for x in out if x["type"] == "output.cancel"]
        self.assertTrue(cancels)
        if ack:
            for cancel in cancels:
                message = self.helper.cancel_ack(cancel, when + 1)
                if not stopped:
                    message["data"]["device_stopped"] = False
                self.c.handle(message)
        return cancels

    def test_started_only_retries_once_after_ack_new_evidence_and_interval(self):
        self.c.handle(self.helper.playback_status(self.first, 120, "started"))
        self.c.handle(self.helper.evidence(200))
        self.c.handle(self.helper.evidence(300))
        self.expire_ack(400)
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(500))))
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(600))))
        self.assertEqual(len(self.event(self.c.handle(self.helper.evidence(700)))), 1)
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(800))))
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(900))))
        record = self.c._delivery("向前一小段")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(record["state"], "submitted")

    def test_completed_single_segment_stays_quiet(self):
        self.c.handle(self.helper.playback_status(self.first, 120, "completed"))
        self.c.handle(self.helper.evidence(300))
        out = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 400})
        self.assertFalse([x for x in out if x["type"] == "output.cancel"])
        self.assertIsNone(self.c.current_event_id)
        for when in (500, 600, 700):
            self.assertFalse(self.event(self.c.handle(self.helper.evidence(when))))
        self.assertEqual(self.c._delivery("向前一小段")["state"], "completed")

    def test_no_cancel_ack_never_retries(self):
        self.c.handle(self.helper.evidence(300))
        self.expire_ack(400, ack=False)
        self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 1500})
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(1600))))
        self.assertEqual(self.c._delivery("向前一小段")["state"], "cancel_unconfirmed_timeout")

    def test_cancel_ack_without_device_stop_never_retries(self):
        self.c.handle(self.helper.evidence(300))
        self.expire_ack(400, stopped=False)
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(700))))
        self.assertEqual(self.c._delivery("向前一小段")["state"], "cancel_unconfirmed")

    def test_repeated_expiry_and_risk_do_not_reset_budget(self):
        self.c.handle(self.helper.evidence(300))
        self.expire_ack(400)
        second = self.event(self.c.handle(self.helper.evidence(700)))
        self.assertEqual(len(second), 1)
        self.expire_ack(1000)
        clear = self.c.handle(self.helper.evidence(1300))
        for cancel in [x for x in clear if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 1301))
        third = self.event(self.c.handle(self.helper.evidence(1400)))
        self.assertEqual(len(third), 1)
        self.expire_ack(1700)
        clear = self.c.handle(self.helper.evidence(1800))
        for cancel in [x for x in clear if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 1801))
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(1900))))
        self.assertEqual(self.c._delivery("向前一小段")["state"], "undelivered_exhausted")
        bad = self.helper.evidence(2000)
        bad["data"]["space"]["approved"] = False
        risk = self.c.handle(bad)
        self.assertTrue(any(x["type"] == "guidance.event" and x["data"]["priority"] == "emergency" for x in risk))
        clear = self.c.handle(self.helper.evidence(2100))
        for cancel in [x for x in clear if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 2101))
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(2200))))
        self.assertEqual(self.c._delivery("向前一小段")["attempts"], 3)

    def test_completed_prompt_reannounced_after_risk_recovery(self):
        self.c.handle(self.helper.playback_status(self.first, 120, "completed"))
        danger = self.helper.evidence(200)
        danger["data"].update(priority="emergency", danger={"source_ref": "test-risk", "state_id": "risk-1",
                               "text": "请停下", "valid_until_mono_ms": 400})
        danger["data"]["space"]["approved"] = False
        risk = self.c.handle(danger)
        for cancel in [x for x in risk if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 201))
        clear = self.c.handle(self.helper.evidence(300))
        self.assertFalse(self.event(clear))
        for cancel in [x for x in clear if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 301))
        recovered = self.c.handle(self.helper.evidence(400))
        self.assertEqual(len(self.event(recovered)), 1)
        self.assertEqual(self.c._delivery("向前一小段")["attempts"], 1)

    def test_unknown_or_multiple_segments_are_not_completed(self):
        unknown = GuidanceControl(instance_id="unknown-segment", fixture_mode=True)
        unknown.handle(self.helper.evidence(100))
        started_unknown = unknown.handle(self.helper.intent("start_guidance", 110))
        event_unknown = next(x for x in started_unknown if x["type"] == "guidance.event")["data"]["event_id"]
        unknown.handle(self.helper.playback_status(event_unknown, 120, "completed"))
        self.assertEqual(unknown._delivery("向前一小段")["state"], "completion_unverified")
        unknown.handle(self.helper.evidence(300))
        expired = unknown.handle({"type": "guidance.tick", "timestamp_mono_ms": 400})
        for cancel in [x for x in expired if x["type"] == "output.cancel"]:
            unknown.handle(self.helper.cancel_ack(cancel, 401))
        self.assertFalse(self.event(unknown.handle(self.helper.evidence(700))))

        other = GuidanceControl(instance_id="multi-segment", fixture_mode=True,
                                single_segment_confirmed=True)
        other.handle(self.helper.evidence(100))
        started = other.handle(self.helper.intent("start_guidance", 110))
        event = next(x for x in started if x["type"] == "guidance.event")["data"]["event_id"]
        other.handle(self.helper.playback_status(event, 120, "completed", segment=0))
        self.assertTrue(other._delivery("向前一小段")["completed"])
        other.handle(self.helper.playback_status(event, 121, "queued", segment=1))
        self.assertEqual(other._delivery("向前一小段")["state"], "completion_unverified")
        self.assertFalse(other._delivery("向前一小段")["completed"])

    def test_risk_cancel_without_ack_blocks_navigation(self):
        self.c.handle(self.helper.playback_status(self.first, 120, "started"))
        danger = self.helper.evidence(200)
        danger["data"].update(priority="emergency", danger={"source_ref": "risk", "state_id": "risk-1",
                               "text": "请停下", "valid_until_mono_ms": 400})
        danger["data"]["space"]["approved"] = False
        risk = self.c.handle(danger)
        for cancel in [x for x in risk if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 201))
        clear = self.c.handle(self.helper.evidence(300))
        self.assertTrue(any(x["type"] == "output.cancel" for x in clear))
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(700))))
        self.assertEqual(self.c.last_reason, "DANGER_CANCEL_UNCONFIRMED")

    def test_a_b_a_does_not_inherit_old_completion(self):
        self.c.handle(self.helper.playback_status(self.first, 120, "completed"))
        self.assertTrue(self.c._delivery("向前一小段")["completed"])
        self.c.handle(self.helper.evidence(200, text="向左一小段"))
        result = self.c.handle(self.helper.evidence(300, text="向前一小段"))
        self.assertEqual(len(self.event(result)), 1)
        record = self.c._delivery("向前一小段")
        self.assertEqual(record["state"], "submitted")
        self.assertFalse(record["completed"])
        self.assertNotIn("completion_basis", record)
        self.assertNotEqual(record["last_event_id"], self.first)

    def test_long_invalid_evidence_then_same_text_can_retry(self):
        self.c.handle(self.helper.playback_status(self.first, 120, "started"))
        bad = self.helper.evidence(200)
        bad["data"]["space"]["approved"] = False
        risk = self.c.handle(bad)
        for cancel in [x for x in risk if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 201))
        clear = self.c.handle(self.helper.evidence(300))
        for cancel in [x for x in clear if x["type"] == "output.cancel"]:
            self.c.handle(self.helper.cancel_ack(cancel, 301))
        self.assertEqual(len(self.event(self.c.handle(self.helper.evidence(700)))), 1)
        self.assertEqual(self.c._delivery("向前一小段")["attempts"], 2)

    def test_pause_and_end_drop_pending_retry_and_late_ack(self):
        self.c.handle(self.helper.playback_status(self.first, 120, "started"))
        self.c.handle(self.helper.evidence(300))
        expired = self.c.handle({"type": "guidance.tick", "timestamp_mono_ms": 400})
        old_cancel = next(x for x in expired if x["type"] == "output.cancel")
        pause = self.c.handle(self.helper.intent("pause_guidance", 410))
        self.assertEqual(self.c.mode, "paused")
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(700))))
        self.c.handle(self.helper.intent("end_guidance", 710))
        self.c.handle(self.helper.cancel_ack(old_cancel, 711))
        self.c.handle(self.helper.playback_status(self.first, 712, "completed"))
        self.assertEqual(self.c.mode, "idle")
        self.assertEqual(self.c.delivery_by_key, {})
        self.assertFalse(self.event(self.c.handle(self.helper.evidence(800))))

    def test_completion_capability_is_bound_when_event_is_issued(self):
        self.c.single_segment_confirmed = False
        self.c.handle(self.helper.playback_status(self.first, 120, "completed"))
        self.assertEqual(self.c._delivery("向前一小段")["state"], "completed")
        # 当前事件发出时已声明单片段，之后切换配置不改变该事件的完成判据。
        self.assertTrue(self.c._delivery("向前一小段")["completed"])

        other = GuidanceControl(instance_id="late-capability", fixture_mode=True)
        other.handle(self.helper.evidence(100))
        started = other.handle(self.helper.intent("start_guidance", 110))
        event = next(x for x in started if x["type"] == "guidance.event")["data"]["event_id"]
        other.single_segment_confirmed = True
        other.handle(self.helper.playback_status(event, 120, "completed"))
        self.assertEqual(other._delivery("向前一小段")["state"], "completion_unverified")

    def test_late_old_cancel_ack_cannot_overwrite_new_event(self):
        self.c.handle(self.helper.evidence(120))
        repeated = self.c.handle(self.helper.intent("repeat_guidance", 130))
        old_cancel = next(x for x in repeated if x["type"] == "output.cancel")
        new_event = next(x for x in repeated if x["type"] == "guidance.event")["data"]["event_id"]
        self.c.handle(self.helper.playback_status(new_event, 140, "started"))
        self.assertEqual(self.c._delivery("向前一小段")["state"], "started")
        self.c.handle(self.helper.cancel_ack(old_cancel, 150))
        self.c.handle(self.helper.cancel_ack(old_cancel, 151))
        record = self.c._delivery("向前一小段")
        self.assertEqual(record["state"], "started")
        self.assertEqual(record["last_event_id"], new_event)
        self.assertEqual(record["cancel_confirmed_ms"], -1)
        self.assertEqual(self.c.cancel_requests[old_cancel["request_id"]]["ack_ms"], 150)


if __name__ == "__main__":
    unittest.main()

"""有限行走引导控制。只交换 interaction.v0.1 消息，不操作音频或震动设备。"""

from __future__ import annotations

import copy
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from policy import GuidancePolicy


SCHEMA = "interaction.v0.1"
ACTIONS = {"start_guidance", "pause_guidance", "resume_guidance", "end_guidance", "repeat_guidance"}
PRIORITIES = {"navigation", "emergency", "information"}
PLAYBACK_STATES = {"queued", "started", "completed", "cancelled", "failed", "dropped_stale"}
NAV_MAX_ATTEMPTS = 3
NAV_RETRY_INTERVAL_MS = 500
CONTROL_CONFIRM_VALID_MS = 2500
CANCEL_RESOLVED = {"stopped", "never_dispatched"}


@dataclass
class GuidanceControl:
    instance_id: str = field(default_factory=lambda: f"guidance-{uuid.uuid4().hex[:12]}")
    fixture_mode: bool = False
    mode: str = "idle"
    local_observing: bool = False
    task_kind: str | None = None
    task_id: str | None = None
    task_generation: int = 0
    route_id: str | None = None
    epoch: int = 0
    sequence: int = 0
    last_evidence: dict[str, Any] | None = None
    evidence_floor_ms: int = -1
    current_event_id: str | None = None
    current_text: str | None = None
    last_guidance_text: str | None = None
    delivery_by_key: dict[str, dict[str, Any]] = field(default_factory=dict)
    single_segment_confirmed: bool = False
    recovery_pending: bool = False
    events: dict[str, dict[str, Any]] = field(default_factory=dict)
    controls: dict[str, dict[str, Any]] = field(default_factory=dict)
    cancel_requests: dict[str, dict[str, Any]] = field(default_factory=dict)
    output_stop: str = "unknown"
    playback: dict[str, dict[str, Any]] = field(default_factory=dict)
    connected: bool = False
    output_connected: bool = False
    pending_pause: str | None = None
    pending_pause_cancels: set[str] = field(default_factory=set)
    fail_safe_sent: bool = False
    clock_id: str | None = None
    evidence_mode: str | None = None
    evidence_producer: str | None = None
    evidence_sequence: int = -1
    main_handshake: bool = False
    output_instance: str | None = None
    output_revoked: bool = False
    main_guidance_refresh: bool = False
    output_guidance_refresh: bool = False
    danger_active: bool = False
    danger_text: str | None = None
    danger_origin: str | None = None
    danger_delivery: dict[str, Any] | None = None
    last_reason: str = "NOT_STARTED"
    policy: GuidancePolicy = field(default_factory=GuidancePolicy)
    policy_active: bool = False
    policy_deadline_ms: int = -1
    policy_expiry_stop_sent: bool = False
    policy_completed_keys: set[str] = field(default_factory=set)

    def _emit(self, typ: str, now: int, data: dict[str, Any], *, request_id: str | None = None,
              reply_to: str | None = None, session_id: str | None = None,
              status: str | None = None, error: dict[str, Any] | None = None) -> dict[str, Any]:
        self.sequence += 1
        item = {
            "schema_version": SCHEMA, "type": typ, "message_id": f"{self.instance_id}-{self.sequence}",
            "reply_to": reply_to, "request_id": request_id, "session_id": session_id,
            "producer": {"role": "main_control" if not self.fixture_mode else "test_fixture", "instance_id": self.instance_id},
            "clock_id": self.clock_id, "timestamp_mono_ms": now,
            "evidence_mode": self.evidence_mode or ("synthetic" if self.fixture_mode else "live"), "data": data,
        }
        if status is not None:
            item.update(status=status, error=error)
        return item

    def _valid_evidence(self, now: int, *, fresh_after_pause: bool = False) -> tuple[bool, str]:
        e = self.last_evidence
        if not e:
            return False, "DEPENDENCY_UNAVAILABLE"
        if not self.connected:
            return False, "DEPENDENCY_UNAVAILABLE"
        if self.output_revoked or (not self.fixture_mode and not self.output_connected):
            return False, "OUTPUT_UNAVAILABLE"
        if self.fixture_mode and self.evidence_mode != "synthetic":
            return False, "SPACE_NOT_APPROVED"
        if e.get("clock_id") != self.clock_id:
            return False, "CLOCK_UNVERIFIED"
        if not isinstance(e.get("observed_mono_ms"), int) or not isinstance(e.get("valid_until_mono_ms"), int):
            return False, "INVALID_PAYLOAD"
        if e["observed_mono_ms"] > now or e["valid_until_mono_ms"] <= now:
            return False, "STALE_STATE"
        if fresh_after_pause and e["observed_mono_ms"] <= self.evidence_floor_ms:
            return False, "STALE_STATE"
        space = e.get("space") or {}
        allowed_space = "synthetic-guidance-approval.v1" if self.fixture_mode else "interaction.scene.result.v0.1"
        if space.get("schema") != allowed_space:
            return False, "SPACE_NOT_APPROVED"
        # spatial-check-result.v2 的“通过候选”不是行动许可。
        if (space.get("approved") is not True or space.get("movement_permission") is not True
                or not space.get("state_id") or not space.get("source_ref")):
            return False, "SPACE_NOT_APPROVED"
        if space.get("coordinate_frame") != "body_forward":
            return False, "COORDINATE_UNVERIFIED"
        if not space.get("text") or not space.get("valid_until_mono_ms") or space["valid_until_mono_ms"] <= now:
            return False, "STALE_STATE"
        if self.task_kind == "route":
            route = e.get("route") or {}
            allowed_route = "synthetic-route-approval.v1" if self.fixture_mode else "main-route-approval.v1"
            if (route.get("schema") != allowed_route or not route.get("approved")
                    or not route.get("route_id") or not route.get("position_id")
                    or route.get("route_id") != self.route_id
                    or not route.get("source_ref") or not route.get("text")
                    or route.get("valid_until_mono_ms", -1) <= now
                    or route.get("position_valid_until_mono_ms", -1) <= now):
                return False, "ROUTE_NOT_CONFIRMED"
        return True, "OK"

    def _deadline(self, e: dict[str, Any]) -> int:
        values = [e["valid_until_mono_ms"], e["space"]["valid_until_mono_ms"]]
        if self.task_kind == "route":
            values.extend([e["route"]["valid_until_mono_ms"], e["route"]["position_valid_until_mono_ms"]])
        return min(values)

    def _delivery_key(self, text: str) -> str:
        return json.dumps([self.task_id, self.route_id, text], ensure_ascii=False)

    def _delivery(self, text: str) -> dict[str, Any]:
        key = self._delivery_key(text)
        return self.delivery_by_key.setdefault(key, {
            "attempts": 0, "state": "not_submitted", "completed": False,
            "last_issue_ms": -1, "last_observed_ms": -1,
            "cancel_confirmed_ms": -1, "last_event_id": None,
        })

    def _pending_delivery_cancels(self, key: str) -> list[str]:
        return [req for req, item in self.cancel_requests.items()
                if item["ack"] not in CANCEL_RESOLVED and
                self.events.get(item["target_event_id"], {}).get("delivery_key") == key]

    def _retry_navigation(self, now: int, e: dict[str, Any], text: str) -> list[dict[str, Any]]:
        record = self._delivery(text)
        if record["completed"]:
            record["state"] = "completed"
            return []
        if record["state"] == "completion_unverified":
            return []
        if record["attempts"] >= NAV_MAX_ATTEMPTS:
            record["state"] = "undelivered_exhausted"
            return []
        if (self._pending_delivery_cancels(self._delivery_key(text)) or
                any(v["task_generation"] == self.task_generation and v["ack"] not in CANCEL_RESOLVED
                    for v in self.cancel_requests.values())):
            record["state"] = "cancel_unconfirmed"
            return []
        if record["cancel_confirmed_ms"] < 0 or e["observed_mono_ms"] <= record["cancel_confirmed_ms"]:
            record["state"] = "waiting_fresh_evidence"
            return []
        if now - record["last_issue_ms"] < NAV_RETRY_INTERVAL_MS:
            record["state"] = "retry_interval"
            return []
        return [self._guidance(now, text, "navigation", e["space"]["state_id"], self._deadline(e))]

    def _danger_record(self, text: str) -> dict[str, Any]:
        record = self.danger_delivery
        if record is None or record["text"] != text:
            record = {"text": text, "attempts": 0, "limit": NAV_MAX_ATTEMPTS,
                      "state": "not_submitted", "completed": False,
                      "last_issue_ms": -1, "last_event_id": None,
                      "cancel_confirmed_ms": -1, "completion_basis": None}
            self.danger_delivery = record
        return record

    def _submit_danger(self, now: int, e: dict[str, Any], danger: dict[str, Any],
                       *, supersedes: str | None = None) -> dict[str, Any]:
        record = self._danger_record(danger["text"])
        event = self._guidance(now, danger["text"], "emergency", danger["state_id"],
                               min(e["valid_until_mono_ms"], danger["valid_until_mono_ms"]),
                               supersedes=supersedes)
        event_id = event["data"]["event_id"]
        self.events[event_id]["danger_text"] = danger["text"]
        self.events[event_id].update(
            first_data=copy.deepcopy(event["data"]),
            source_ref=danger["source_ref"], source_seq=e["sequence"],
            source_observed_ms=e["observed_mono_ms"],
            risk_segment_id=danger.get("risk_segment_id"),
            source_epoch=danger.get("source_epoch"),
            first_source_seq=e["sequence"], first_observed_ms=e["observed_mono_ms"])
        record.update(attempts=record["attempts"] + 1, state="submitted",
                      last_issue_ms=now, last_event_id=event_id,
                      state_id=danger["state_id"],
                      risk_segment_id=danger.get("risk_segment_id"))
        return event

    def _refresh_danger(self, now: int, e: dict[str, Any], danger: dict[str, Any]) -> list[dict[str, Any]]:
        if not (self.main_guidance_refresh and self.output_guidance_refresh and self.output_connected
                and not self.output_revoked and self.mode.startswith("active")):
            return []
        event_id = self.current_event_id
        event = self.events.get(event_id, {}) if event_id else {}
        record = self.danger_delivery or {}
        if (event.get("cancelled") or event.get("priority") != "emergency"
                or not danger.get("risk_segment_id")
                or type(danger.get("source_epoch")) is not int
                or event.get("risk_segment_id") != danger.get("risk_segment_id")
                or event.get("source_epoch") != danger.get("source_epoch")
                or event.get("state_id") != danger.get("state_id")
                or event.get("source_ref") != danger.get("source_ref")
                or record.get("last_event_id") != event_id
                or record.get("state") in {"completed", "completion_unverified", "cancel_unconfirmed",
                                            "cancel_unconfirmed_timeout"}
                or any(key.startswith(f"{event_id}:") and value.get("state") in
                       {"completed", "cancelled", "failed", "dropped_stale"}
                       for key, value in self.playback.items())):
            return []
        deadline = min(e["valid_until_mono_ms"], danger["valid_until_mono_ms"])
        observed = e["observed_mono_ms"]
        if (type(e.get("sequence")) is not int or type(observed) is not int or type(deadline) is not int
                or e["sequence"] <= event.get("source_seq", -1)
                or observed <= event.get("source_observed_ms", -1)
                or deadline <= event.get("valid_until", -1)
                or deadline > observed + 500 or deadline <= now or observed > now
                or event.get("valid_until", -1) <= now):
            return []
        data = copy.deepcopy(event["first_data"])
        data["sequence"] = self.sequence + 1
        data["valid_until_mono_ms"] = deadline
        data["refresh"] = True
        output = self._emit("guidance.event", now, data)
        event.update(valid_until=deadline, source_seq=e["sequence"], source_observed_ms=observed)
        return [output]

    def _retry_danger(self, now: int, e: dict[str, Any], danger: dict[str, Any]) -> list[dict[str, Any]]:
        record = self._danger_record(danger["text"])
        if record["completed"] or record["state"] == "completion_unverified":
            return []
        if record["attempts"] >= NAV_MAX_ATTEMPTS:
            record["state"] = "undelivered_exhausted"
            return []
        if any(v["ack"] not in CANCEL_RESOLVED and v["task_generation"] == self.task_generation and
               self.events.get(v["target_event_id"], {}).get("priority") == "emergency"
               for v in self.cancel_requests.values()):
            record["state"] = "cancel_unconfirmed"
            return []
        if record["cancel_confirmed_ms"] < 0 or e["observed_mono_ms"] <= record["cancel_confirmed_ms"]:
            record["state"] = "waiting_fresh_evidence"
            return []
        if now - record["last_issue_ms"] < NAV_RETRY_INTERVAL_MS:
            record["state"] = "retry_interval"
            return []
        return [self._submit_danger(now, e, danger)]

    def _navigation_after_danger_ready(self, e: dict[str, Any]) -> tuple[bool, str]:
        related = [v for v in self.cancel_requests.values()
                   if v["task_generation"] == self.task_generation and
                   self.events.get(v["target_event_id"], {}).get("priority") == "emergency"]
        if any(v["ack"] not in CANCEL_RESOLVED for v in related):
            return False, "DANGER_CANCEL_UNCONFIRMED"
        if related and e["observed_mono_ms"] <= max(v["ack_ms"] for v in related):
            return False, "NEED_FRESH_EVIDENCE"
        return True, "OK"

    def withdraw_observed_risk(self, state_id: str, now: int) -> list[dict[str, Any]]:
        """已接入的空间源撤销指定风险。仅撤旧依据，允许下个风险独立建段。"""
        if not self.mode.startswith("active") or self.danger_origin != "observation":
            return []
        last = (self.last_evidence or {}).get("danger") or {}
        if not state_id or state_id != last.get("state_id"):
            return []
        current = self.current_event_id
        if current and self.events[current].get("state_id") != state_id:
            return []
        outputs = self._cancel_events(now, "risk_withdrawn", target=current) if current else []
        self.danger_active = False
        self.danger_origin = self.danger_text = self.danger_delivery = None
        self.last_evidence = None
        self.fail_safe_sent = True
        self.last_reason = "RISK_WITHDRAWN"
        return outputs

    def note_never_dispatched(self, status: dict[str, Any]) -> list[dict[str, Any]]:
        """可信本机传输账本证明首发未进入 _send；不把它伪装成设备停声。"""
        data = status.get("data") or {}
        producer = status.get("producer") or {}
        event_id, message_id = data.get("event_id"), data.get("message_id")
        event = self.events.get(event_id)
        now = status.get("timestamp_mono_ms")
        expected_mode = self.evidence_mode or ("synthetic" if self.fixture_mode else "live")
        if (status.get("schema_version") != "main-local-delivery.v1"
                or status.get("type") != "guidance.delivery.status"
                or data.get("state") != "never_dispatched"
                or producer.get("role") != ("test_fixture" if self.fixture_mode else "main_control")
                or producer.get("instance_id") != self.instance_id
                or status.get("clock_id") != self.clock_id
                or status.get("evidence_mode") != expected_mode
                or type(now) is not int or not event
                or now < event.get("valid_until", 0)
                or event.get("first_message_id") != message_id
                or event.get("terminal_confirmed")):
            raise ValueError("untrusted never-dispatched status")
        request_id = data.get("request_id")
        if request_id is not None:
            request = self.cancel_requests.get(request_id)
            if (not request or request["target_event_id"] != event_id
                    or request["ack"] not in {"pending", "never_dispatched"}):
                raise ValueError("never-dispatched cancel target mismatch")
        event["never_dispatched"] = True
        event["cancelled"] = True
        if self.current_event_id == event_id:
            self.current_event_id = None
            self.current_text = None
        record_key = event.get("delivery_key")
        if record_key in self.delivery_by_key:
            record = self.delivery_by_key[record_key]
            if record["last_event_id"] == event_id:
                record.update(state="undelivered", cancel_confirmed_ms=now)
        if (event.get("danger_text") and self.danger_delivery and
                self.danger_delivery.get("last_event_id") == event_id):
            self.danger_delivery.update(state="undelivered", cancel_confirmed_ms=now)
        if request_id is not None:
            if request["ack"] == "pending":
                request.update(ack="never_dispatched", ack_ms=now,
                               background_compute_exited=None)
        out = []
        if (self.pending_pause and self.mode == "paused" and
                all(self.cancel_requests[x]["ack"] in CANCEL_RESOLVED
                    for x in self.pending_pause_cancels)):
            pause_req = self.pending_pause
            self.pending_pause = None
            self.pending_pause_cancels.clear()
            old = self.controls.get(pause_req)
            if old:
                result = copy.deepcopy(old)
                result["data"]["output_cancel_pending"] = False
                result["data"]["output_stop"] = self.output_stop
                result["timestamp_mono_ms"] = now
                self.controls[pause_req] = result
                out.append(result)
        return out + [{"type": "guidance.status", "data": self._status()}]

    def _cancel_events(self, now: int, reason: str, *, target: str | None = None) -> list[dict[str, Any]]:
        out = []
        for event_id, event in self.events.items():
            if target is not None and event_id != target:
                continue
            if event["epoch"] != self.epoch or event["cancelled"]:
                continue
            if event.get("terminal_confirmed"):
                event["cancelled"] = True
                continue
            if event.get("never_dispatched"):
                event["cancelled"] = True
                continue
            event["cancelled"] = True
            req = f"cancel-{self.instance_id}-{self.sequence + 1}"
            self.cancel_requests[req] = {"target_event_id": event_id, "ack": "pending", "reason": reason,
                                         "task_generation": self.task_generation, "background_compute_exited": None}
            key = event.get("delivery_key")
            if (key in self.delivery_by_key and self.delivery_by_key[key]["last_event_id"] == event_id
                    and not self.delivery_by_key[key]["completed"]
                    and self.delivery_by_key[key]["state"] != "completion_unverified"):
                self.delivery_by_key[key]["state"] = "cancel_unconfirmed"
            if (event.get("danger_text") and self.danger_delivery and
                    self.danger_delivery["last_event_id"] == event_id and
                    not self.danger_delivery["completed"] and
                    self.danger_delivery["state"] != "completion_unverified"):
                self.danger_delivery["state"] = "cancel_unconfirmed"
            item = self._emit("output.cancel", now, {
                "scope": "guidance_event", "target_request_id": None, "target_event_id": event_id,
                "old_generation": None, "new_generation": None, "reason": reason,
            }, request_id=req)
            item["deadline_mono_ms"] = now + 1000
            self.cancel_requests[req]["message_id"] = item["message_id"]
            self.cancel_requests[req]["deadline_mono_ms"] = item["deadline_mono_ms"]
            out.append(item)
        if out:
            self.output_stop = "unknown"
        self.current_event_id = None
        self.current_text = None
        return out

    def _guidance(self, now: int, text: str, priority: str, state_id: str,
                  valid_until: int, *, supersedes: str | None = None) -> dict[str, Any]:
        event_id = f"event-{self.instance_id}-{self.sequence + 1}"
        item = self._emit("guidance.event", now, {
            "event_id": event_id, "sequence": self.sequence + 1, "priority": priority,
            "issued_mono_ms": now, "valid_until_mono_ms": valid_until,
            "state_id": state_id, "text": text,
            "interrupt_policy": "preempt_ordinary" if priority == "emergency" else "replace_navigation",
            "supersedes_event_id": supersedes,
        })
        if self.fixture_mode:
            item["evidence_mode"] = "synthetic"
        self.events[event_id] = {"epoch": self.epoch, "cancelled": False, "valid_until": valid_until,
                                 "priority": priority, "state_id": state_id,
                                 "single_segment_confirmed": self.single_segment_confirmed,
                                 "first_message_id": item["message_id"]}
        self.current_event_id = event_id
        self.current_text = text if priority == "navigation" else None
        if priority == "navigation":
            self.last_guidance_text = text
            key = self._delivery_key(text)
            record = self._delivery(text)
            if record["completed"]:
                record.update(attempts=0, completed=False, state="not_submitted",
                              cancel_confirmed_ms=-1, last_issue_ms=-1)
                record.pop("completion_basis", None)
            record["attempts"] += 1
            record["last_issue_ms"] = now
            record["last_observed_ms"] = (self.last_evidence or {}).get("observed_mono_ms", -1)
            record["last_event_id"] = event_id
            record["state"] = "submitted"
            self.events[event_id]["delivery_key"] = key
        return item

    def _status(self) -> dict[str, Any]:
        e = self.last_evidence or {}
        return {"mode": self.mode, "task_kind": self.task_kind, "task_id": self.task_id,
                "epoch": self.epoch, "state_id": (e.get("space") or {}).get("state_id"),
                "source_ref": (e.get("space") or {}).get("source_ref"),
                "clock_id": self.clock_id, "evidence_mode": self.evidence_mode,
                "valid_until_mono_ms": e.get("valid_until_mono_ms"),
                "current_event_id": self.current_event_id, "current_text": self.current_text,
                "navigation_delivery": copy.deepcopy(self._delivery(self.last_guidance_text)) if self.last_guidance_text and self.task_id else None,
                "single_segment_confirmed": self.single_segment_confirmed,
                "output_stop": self.output_stop, "connected": self.connected,
                "output_connected": self.output_connected,
                "output_instance": self.output_instance,
                "danger_active": self.danger_active,
                "danger_delivery": copy.deepcopy(self.danger_delivery),
                "last_reason": self.last_reason,
                "playback": copy.deepcopy(self.playback),
                "pending_cancels": [k for k, v in self.cancel_requests.items() if v["ack"] == "pending"],
                "vibration_desired": "off" if self.mode in {"paused", "idle"} else "controlled_elsewhere",
            "local_observing": self.local_observing,
                "vibration_actual": "unknown"}

    def handle(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        if not isinstance(msg, dict):
            raise ValueError("JSON message must be an object")
        if msg.get("producer") is not None and not isinstance(msg["producer"], dict):
            raise ValueError("producer must be an object")
        if msg.get("data") is not None and not isinstance(msg["data"], dict):
            raise ValueError("data must be an object")
        now = msg.get("timestamp_mono_ms") if self.fixture_mode else time.monotonic_ns() // 1_000_000
        if not isinstance(now, int) or now < 0:
            raise ValueError("timestamp_mono_ms must be nonnegative integer")
        typ = msg.get("type")
        if typ == "capabilities.result":
            return self._capabilities(msg, now)
        if typ == "scene.result":
            return self._scene(msg, now)
        if typ == "guidance.policy_evidence":
            return self._policy_evidence(msg, now)
        if typ == "guidance.tick":
            return self._tick(now)
        if typ == "guidance.evidence":
            return self._evidence(msg, now)
        if typ == "control.intent":
            return self._intent(msg, now)
        if typ == "playback.status":
            return self._playback(msg, now)
        if typ == "output.cancel.result":
            return self._cancel_result(msg, now)
        if typ == "output.cancel":
            if (msg.get("schema_version") != SCHEMA or msg.get("producer", {}).get("role") != "interaction"
                    or msg.get("data", {}).get("scope") not in {"ordinary_turn", "ordinary_session"}):
                raise ValueError("only ordinary cancellation accepted from interaction")
            return [{"type": "guidance.status", "data": self._status()}]
        if typ == "guidance.connection":
            return self._connection(msg, now)
        if typ == "guidance.output_connection":
            if not self.fixture_mode and (msg.get("producer", {}).get("role") != "main_control" or msg.get("clock_id") != self.clock_id):
                raise ValueError("trusted output link update required")
            if msg.get("data", {}).get("connected") is True:
                if self.fixture_mode:
                    self.output_connected = True
                    self.output_revoked = False
                    self.single_segment_confirmed = msg.get("data", {}).get("guidance_single_segment") is True
                return [{"type": "guidance.status", "data": self._status()}]
            self.output_connected = False
            self.output_guidance_refresh = False
            self.output_revoked = True
            self.output_instance = None
            self.output_stop = "unknown"
            self.last_evidence = None
            self.evidence_floor_ms = now
            self.last_reason = "OUTPUT_UNAVAILABLE"
            return self._cancel_events(now, "output_disconnected") + [{"type": "guidance.status", "data": self._status()}]
        if typ == "guidance.status.get":
            return self._tick(now)
        raise ValueError(f"unsupported input type: {typ}")

    def _capabilities(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        p = msg.get("producer") or {}
        source_role = "test_fixture" if self.fixture_mode else "main_control"
        expected_mode = "synthetic" if self.fixture_mode else "live"
        if p.get("role") not in {source_role, "interaction"} or not msg.get("clock_id"):
            raise ValueError("trusted capabilities required")
        if msg.get("schema_version") != SCHEMA or msg.get("status") != "ok":
            raise ValueError("invalid capabilities")
        if msg.get("evidence_mode") != expected_mode or not p.get("instance_id"):
            raise ValueError("capability identity or evidence mode required")
        if p["role"] == "interaction":
            if not self.main_handshake or msg["clock_id"] != self.clock_id:
                raise ValueError("interaction clock mismatch")
            changed = self.output_instance is not None and self.output_instance != p["instance_id"]
            out = self._cancel_events(now, "output_restarted") if changed else []
            if changed:
                self.last_evidence = None
                self.evidence_floor_ms = now
            self.output_instance = p["instance_id"]
            self.output_connected = msg.get("data", {}).get("playback") is True
            self.output_guidance_refresh = msg.get("data", {}).get("guidance_refresh") is True
            self.single_segment_confirmed = msg.get("data", {}).get("guidance_single_segment") is True
            self.output_revoked = not self.output_connected
            return out + [{"type": "guidance.status", "data": self._status()}]
        changed = (self.clock_id is not None and self.clock_id != msg["clock_id"] or
                   self.evidence_producer is not None and self.evidence_producer != p["instance_id"])
        if changed:
            self.last_evidence = None
            self.evidence_floor_ms = now
            out = self._cancel_events(now, "main_restarted")
            self.output_connected = False
            self.output_guidance_refresh = False
            self.output_instance = None
            self.output_revoked = True
        else:
            out = []
        self.clock_id = msg["clock_id"]
        self.evidence_producer = msg["producer"].get("instance_id")
        if changed:
            self.evidence_sequence = -1
        self.main_handshake = bool(msg.get("data", {}).get("scene_state"))
        self.main_guidance_refresh = msg.get("data", {}).get("guidance_refresh") is True
        self.connected = self.main_handshake
        return out + [{"type": "guidance.status", "data": self._status()}]

    def _scene(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        if not self.main_handshake:
            raise ValueError("scene requires source handshake")
        p = msg.get("producer") or {}
        source_role = "test_fixture" if self.fixture_mode else "main_control"
        expected_mode = "synthetic" if self.fixture_mode else "live"
        if (msg.get("schema_version") != SCHEMA or msg.get("type") != "scene.result"
                or msg.get("status") != "ok" or msg.get("evidence_mode") != expected_mode
                or p.get("role") != source_role
                or p.get("instance_id") != self.evidence_producer or msg.get("clock_id") != self.clock_id):
            raise ValueError("untrusted scene result")
        d = msg.get("data") or {}
        if not isinstance(d.get("navigation") or {}, dict):
            raise ValueError("navigation must be an object")
        nav = d.get("navigation") or {}
        source_ref = f"scene:{p['instance_id']}:{d.get('state_id')}"
        approved = nav.get("movement_permission") is True and nav.get("decision") in {"pass", "proceed"}
        space = {"schema": "interaction.scene.result.v0.1", "approved": approved,
                 "movement_permission": nav.get("movement_permission"),
                 "state_id": d.get("state_id"), "source_ref": source_ref,
                 "coordinate_frame": d.get("coordinate_frame"),
                 "valid_until_mono_ms": d.get("valid_until_mono_ms"),
                 "text": nav.get("speech_fact") if approved else None}
        e = {"clock_id": self.clock_id, "sequence": d.get("sequence"),
             "observed_mono_ms": d.get("observed_mono_ms"),
             "valid_until_mono_ms": d.get("valid_until_mono_ms"), "space": space}
        if isinstance(nav.get("route"), dict):
            e["route"] = copy.deepcopy(nav["route"])
        if nav.get("decision") in {"pause", "stop", "emergency"} and nav.get("speech_fact"):
            e["priority"] = "emergency"
            e["danger"] = {"source_ref": source_ref, "state_id": d.get("state_id"),
                           "text": nav["speech_fact"], "valid_until_mono_ms": d.get("valid_until_mono_ms")}
            if isinstance(d.get("risk_segment_id"), str) and d["risk_segment_id"]:
                e["danger"]["risk_segment_id"] = d["risk_segment_id"]
                e["danger"]["source_epoch"] = d.get("source_epoch")
        internal = {"type": "guidance.evidence", "timestamp_mono_ms": now,
                    "producer": p, "clock_id": self.clock_id,
                    "evidence_mode": expected_mode, "data": e}
        return self._evidence(internal, now)

    def _policy_evidence(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        producer = msg.get('producer') or {}
        if (msg.get('schema_version') != SCHEMA or not self.main_handshake
                or producer.get('role') != ('test_fixture' if self.fixture_mode else 'main_control')
                or producer.get('instance_id') != self.evidence_producer
                or msg.get('clock_id') != self.clock_id
                or msg.get('evidence_mode') != ('synthetic' if self.fixture_mode else 'live')):
            raise ValueError('untrusted policy evidence')
        if not self.mode.startswith('active'):
            return [{'type': 'guidance.status', 'data': self._status()}]
        fact = (msg.get('data') or {}).get('fact')
        if not isinstance(fact, dict) or fact.get('clock_id') != self.clock_id:
            raise ValueError('policy clock or fact missing')
        decision = self.policy.observe(fact, now, fixture=self.fixture_mode)
        self.policy_active = True
        self.policy_deadline_ms = decision['valid_until_mono_ms']
        self.policy_expiry_stop_sent = (decision['kind'] in ('safety_stop', 'hard_stop')
            or decision['kind'] == 'silent' and self.policy.stopped_by_device and
            self.policy.last_moving_toward_unknown)
        current_id = self.current_event_id
        current = self.events.get(current_id, {}) if current_id else {}
        if decision['kind'] == 'silent':
            out = (self._cancel_events(now, 'policy_basis_withdrawn', target=current_id)
                   if current.get('policy_key') else [])
            return out + [{'type': 'guidance.status', 'data': self._status()}]
        key = f"{self.task_id}:{decision['key']}"
        if key in self.policy_completed_keys:
            out = (self._cancel_events(now, 'policy_already_delivered', target=current_id)
                   if current_id and current.get('policy_key') != key else [])
            return out + [{'type': 'guidance.status', 'data': self._status()}]
        if current.get('policy_key') == key and not current.get('cancelled'):
            if current['valid_until'] <= now:
                out = self._cancel_events(now, 'policy_original_deadline_expired',
                                          target=current_id)
                return out + [{'type': 'guidance.status', 'data': self._status()}]
            if current.get('terminal_confirmed'):
                return [{'type': 'guidance.status', 'data': self._status()}]
            refreshed = self._refresh_policy_event(now, current_id, current, decision, fact)
            return refreshed + [{'type': 'guidance.status', 'data': self._status()}]
        prior = [(event_id, event) for event_id, event in self.events.items()
                 if event.get('policy_key') == key]
        if decision['priority'] != 'emergency':
            pending = [request for request in self.cancel_requests.values()
                       if request['ack'] not in CANCEL_RESOLVED and
                       self.events.get(request['target_event_id'], {}).get('policy_key')]
            if pending:
                return [{'type': 'guidance.status', 'data': self._status()}]
            if prior:
                related = [request for request in self.cancel_requests.values()
                           if self.events.get(request['target_event_id'], {}).get('policy_key') == key]
                if (len(prior) >= NAV_MAX_ATTEMPTS or
                        now - max(event['policy_issue_ms'] for _, event in prior) < NAV_RETRY_INTERVAL_MS or
                        not related or
                        decision['observed_mono_ms'] <= max(request.get('ack_ms', -1)
                            for request in related)):
                    return [{'type': 'guidance.status', 'data': self._status()}]
        out = self._cancel_events(now, 'policy_action_changed') if current_id else []
        event = self._guidance(now, decision['text'], decision['priority'], key,
                               decision['valid_until_mono_ms'])
        self.events[event['data']['event_id']].update(
            policy_key=key, policy_session=fact['session_id'],
            policy_epoch=decision['source_epoch'], policy_sequence=decision['sequence'],
            policy_observed_ms=decision['observed_mono_ms'],
            policy_issue_ms=now,
            first_data=copy.deepcopy(event['data']))
        return out + [event, {'type': 'guidance.status', 'data': self._status()}]

    def _refresh_policy_event(self, now, event_id, event, decision, fact):
        deadline = decision['valid_until_mono_ms']
        if (not self.main_guidance_refresh or not self.output_guidance_refresh
                or not self.output_connected or self.output_revoked
                or event.get('policy_session') != fact['session_id']
                or event.get('policy_epoch') != decision['source_epoch']
                or decision['sequence'] <= event.get('policy_sequence', -1)
                or decision['observed_mono_ms'] <= event.get('policy_observed_ms', -1)
                or deadline <= event['valid_until'] or event['valid_until'] <= now
                or deadline > decision['observed_mono_ms'] + 500 or deadline <= now
                or any(k.startswith(f'{event_id}:') and v.get('state') in
                       {'completed', 'cancelled', 'failed', 'dropped_stale'}
                       for k, v in self.playback.items())):
            return []
        data = copy.deepcopy(event['first_data'])
        data.update(sequence=self.sequence + 1, valid_until_mono_ms=deadline,
                    refresh=True)
        output = self._emit('guidance.event', now, data)
        event.update(valid_until=deadline, policy_sequence=decision['sequence'],
                     policy_observed_ms=decision['observed_mono_ms'])
        return [output]

    def _tick(self, now: int) -> list[dict[str, Any]]:
        for request in self.cancel_requests.values():
            if request["ack"] == "pending" and request["deadline_mono_ms"] <= now:
                event = self.events.get(request["target_event_id"], {})
                if (event.get("danger_text") and self.danger_delivery and
                        self.danger_delivery["last_event_id"] == request["target_event_id"] and
                        not self.danger_delivery["completed"] and
                        self.danger_delivery["state"] != "completion_unverified"):
                    self.danger_delivery["state"] = "cancel_unconfirmed_timeout"
                key = self.events.get(request["target_event_id"], {}).get("delivery_key")
                if (key in self.delivery_by_key and
                        self.delivery_by_key[key]["last_event_id"] == request["target_event_id"]
                        and not self.delivery_by_key[key]["completed"]
                        and self.delivery_by_key[key]["state"] != "completion_unverified"):
                    self.delivery_by_key[key]["state"] = "cancel_unconfirmed_timeout"
        expired = []
        if self.current_event_id and self.events[self.current_event_id]["valid_until"] <= now:
            if self.events[self.current_event_id].get("terminal_confirmed"):
                self.current_event_id = None
                self.current_text = None
            else:
                expired = self._cancel_events(now, "expired_event")
        if self.mode.startswith("active"):
            if self.policy_active:
                if (now >= self.policy_deadline_ms and
                        self.policy.last_moving_toward_unknown and
                        not self.policy_expiry_stop_sent):
                    self.policy_expiry_stop_sent = True
                    expired.append(self._guidance(now, '停下。',
                                                  'emergency', 'policy-expired-boundary', now + 500))
                return expired + [{'type': 'guidance.status', 'data': self._status()}]
            if self.danger_active and self.last_evidence and self.last_evidence.get("priority") == "emergency":
                danger = self.last_evidence.get("danger") or {}
                if danger.get("valid_until_mono_ms", -1) > now:
                    return expired + [{"type": "guidance.status", "data": self._status()}]
            valid, reason = self._valid_evidence(now)
            if not valid:
                return expired + self._fail_safe(now, reason)
        return expired + [{"type": "guidance.status", "data": self._status()}]

    def _fail_safe(self, now: int, reason: str) -> list[dict[str, Any]]:
        self.last_reason = reason
        if self.fail_safe_sent:
            return [{"type": "guidance.status", "data": self._status()}]
        self.fail_safe_sent = True
        self.recovery_pending = True
        self.danger_active = True
        self.danger_text = "停下。"
        self.danger_origin = "fail_safe"
        out = self._cancel_events(now, reason)
        if self.mode.startswith("active") and not self.output_revoked and (self.fixture_mode or self.output_connected):
            out.append(self._guidance(now, "停下。", "emergency",
                                      f"control-failure-{reason}", now + 1500))
        return out + [{"type": "guidance.status", "data": self._status()}]

    def _evidence(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        producer = msg.get("producer") or {}
        mode = msg.get("evidence_mode")
        if not self.fixture_mode and (not self.main_handshake or producer.get("instance_id") != self.evidence_producer):
            raise ValueError("live evidence requires main control handshake")
        if producer.get("role") != ("test_fixture" if self.fixture_mode else "main_control"):
            raise ValueError("untrusted evidence producer")
        if mode not in ({"synthetic", "replay"} if self.fixture_mode else {"live"}):
            raise ValueError("evidence mode mismatch")
        e = msg.get("data") or {}
        if not isinstance(e.get("space") or {}, dict) or not isinstance(e.get("route") or {}, dict):
            raise ValueError("space and route must be objects")
        for field_name in ("sequence", "observed_mono_ms", "valid_until_mono_ms"):
            value = e.get(field_name)
            if type(value) is not int:
                raise ValueError(f"{field_name} must be integer")
        for section_name in ("space", "route", "danger"):
            section = e.get(section_name)
            if section is not None:
                if not isinstance(section, dict):
                    raise ValueError(f"{section_name} must be object")
                for field_name in ("valid_until_mono_ms", "position_valid_until_mono_ms"):
                    if field_name in section and type(section[field_name]) is not int:
                        raise ValueError(f"{section_name}.{field_name} must be integer")
        if not msg.get("clock_id") or e.get("clock_id") != msg.get("clock_id"):
            raise ValueError("clock identity missing")
        if self.clock_id and self.clock_id != msg["clock_id"]:
            self.last_evidence = None
            self.connected = False
            self.last_reason = "CLOCK_UNVERIFIED"
            return self._cancel_events(now, "clock_changed") + [{"type": "guidance.status", "data": self._status()}]
        instance = producer.get("instance_id")
        seq = e.get("sequence")
        if not instance or not isinstance(seq, int):
            raise ValueError("evidence instance and sequence required")
        if self.evidence_producer and instance != self.evidence_producer:
            self.connected = False
            self.last_evidence = None
            self.last_reason = "PRODUCER_CHANGED"
            return self._cancel_events(now, "producer_changed") + [{"type": "guidance.status", "data": self._status()}]
        if seq <= self.evidence_sequence or e.get("observed_mono_ms", -1) <= self.evidence_floor_ms:
            return [{"type": "guidance.status", "data": self._status()}]
        self.clock_id = msg["clock_id"]
        self.evidence_mode = mode
        self.evidence_producer = instance
        self.evidence_sequence = seq
        self.connected = True
        self.last_evidence = copy.deepcopy(e)
        self.last_reason = "EVIDENCE_RECEIVED"
        if e["valid_until_mono_ms"] <= now:
            return self._fail_safe(now, "STALE_STATE") if self.mode.startswith("active") else [{"type": "guidance.status", "data": self._status()}]
        if self.mode.startswith("active"):
            if (e.get("priority") == "emergency" and not self.output_revoked
                    and (self.fixture_mode or self.output_connected)
                    and (not self.fixture_mode or mode == "synthetic")):
                danger = e.get("danger") or {}
                if (danger.get("source_ref") and danger.get("state_id") and danger.get("text")
                        and isinstance(danger.get("valid_until_mono_ms"), int)
                        and danger["valid_until_mono_ms"] > now
                        and e.get("valid_until_mono_ms", -1) > now
                        and isinstance(e.get("observed_mono_ms"), int)
                        and e["observed_mono_ms"] <= now):
                    record = self.danger_delivery or {}
                    same_segment = (not danger.get("risk_segment_id") or
                                    danger.get("risk_segment_id") == record.get("risk_segment_id"))
                    same_risk = (self.danger_active and self.danger_origin == "observation"
                                 and self.danger_text == danger["text"] and same_segment
                                 and self.current_event_id is not None)
                    if same_risk:
                        if self.current_event_id and self.events[self.current_event_id]["valid_until"] <= now:
                            return self._cancel_events(now, "expired_event") + [{"type": "guidance.status", "data": self._status()}]
                        return self._refresh_danger(now, e, danger) + [{"type": "guidance.status", "data": self._status()}]
                    if (self.danger_active and self.danger_origin == "observation"
                            and self.danger_text == danger["text"] and self.current_event_id is None
                            and same_segment):
                        out = self._retry_danger(now, e, danger)
                        return out + [{"type": "guidance.status", "data": self._status()}]
                    if (self.danger_origin == "fail_safe" and self.danger_delivery and
                            self.danger_delivery["text"] == danger["text"]):
                        out = self._cancel_events(now, "risk_observed") if self.current_event_id else []
                        self.danger_active = True
                        self.danger_text = danger["text"]
                        self.danger_origin = "observation"
                        out.extend(self._retry_danger(now, e, danger))
                        return out + [{"type": "guidance.status", "data": self._status()}]
                    old = self.current_event_id
                    out = self._cancel_events(now, "emergency_preempt") if old else []
                    self.danger_active = True
                    self.danger_text = danger["text"]
                    self.danger_origin = "observation"
                    self.danger_delivery = None
                    self.recovery_pending = True
                    out.append(self._submit_danger(now, e, danger, supersedes=old))
                    return out + [{"type": "guidance.status", "data": self._status()}]
            valid, reason = self._valid_evidence(now)
            if not valid:
                return self._fail_safe(now, reason)
            self.fail_safe_sent = False
            self.local_observing = False
            was_danger = self.danger_active
            self.danger_active = False
            self.danger_text = None
            self.danger_origin = None
            self.danger_delivery = None
            priority = e.get("priority", "navigation")
            if priority not in PRIORITIES:
                raise ValueError("invalid priority")
            space = e["space"]
            text = space["text"] if priority != "emergency" else e.get("emergency_text")
            if not text:
                return [{"type": "guidance.status", "data": self._status()}]
            if priority == "navigation" and self.task_kind == "route":
                text = e["route"]["text"]
            if was_danger and self.current_event_id:
                return self._cancel_events(now, "danger_cleared") + [{"type": "guidance.status", "data": self._status()}]
            if priority == "navigation":
                ready, reason = self._navigation_after_danger_ready(e)
                if not ready:
                    self.last_reason = reason
                    return [{"type": "guidance.status", "data": self._status()}]
            if priority == "navigation" and text == self.last_guidance_text:
                if self.current_event_id and self.events[self.current_event_id]["valid_until"] <= now:
                    return self._cancel_events(now, "expired_event") + [{"type": "guidance.status", "data": self._status()}]
                if self.current_event_id:
                    return [{"type": "guidance.status", "data": self._status()}]
                record = self._delivery(text)
                if record["completed"] and self.recovery_pending:
                    if any(v["task_generation"] == self.task_generation and v["ack"] not in CANCEL_RESOLVED
                           for v in self.cancel_requests.values()):
                        record["state"] = "cancel_unconfirmed"
                        return [{"type": "guidance.status", "data": self._status()}]
                    record.update(attempts=0, completed=False, state="not_submitted",
                                  cancel_confirmed_ms=max(
                                      (v.get("ack_ms", -1) for v in self.cancel_requests.values()
                                       if v["task_generation"] == self.task_generation), default=-1),
                                  last_issue_ms=-NAV_RETRY_INTERVAL_MS)
                    record.pop("completion_basis", None)
                out = self._retry_navigation(now, e, text)
                if out:
                    self.recovery_pending = False
                    return out + [{"type": "guidance.status", "data": self._status()}]
                return [{"type": "guidance.status", "data": self._status()}]
            old = self.current_event_id
            out = self._cancel_events(now, "superseded") if old else []
            out.append(self._guidance(now, text, priority, space["state_id"],
                                      self._deadline(e),
                                      supersedes=old))
            if priority == "navigation":
                self.recovery_pending = False
            return out + [{"type": "guidance.status", "data": self._status()}]
        return [{"type": "guidance.status", "data": self._status()}]

    def _intent(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        req = msg.get("request_id")
        if not isinstance(req, str) or not req:
            raise ValueError("request_id required")
        if req in self.controls:
            return [copy.deepcopy(self.controls[req])]
        d = msg.get("data") or {}
        action = d.get("action")
        reason = "OK"
        utterance = "".join(str(d.get("final_transcript") or "").split()).strip("，。！!？?")
        if d.get("source_kind") in {"final_asr", "synthetic_fixture"}:
            # 只接受完整且明确的受限句式；纠正句只取最后的肯定目标。
            if utterance.startswith("不是") and "是" in utterance[2:]:
                utterance = utterance.rsplit("是", 1)[-1]
            recognized = None
            target = d.get("target_ref") if isinstance(d.get("target_ref"), dict) else {}
            route_name = target.get("name")
            route_words = {f"带我去{route_name}", f"带我走{route_name}"} if isinstance(route_name, str) and route_name else set()
            if utterance in {"开始", "开始引导"} or utterance in route_words:
                recognized = "start_guidance"
            elif utterance in {"暂停", "暂停引导"}:
                recognized = "pause_guidance"
            elif utterance in {"继续", "继续引导", "恢复引导"}:
                recognized = "resume_guidance"
            elif utterance in {"结束", "结束引导", "停止引导"}:
                recognized = "end_guidance"
            elif utterance in {"重复", "重复提示", "再说一遍", "重复刚才的提示"}:
                recognized = "repeat_guidance"
            if recognized != action:
                reason = "AMBIGUOUS_INTENT"
            elif action == "start_guidance" and ((target.get("kind") == "route") != (utterance in route_words)):
                reason = "AMBIGUOUS_INTENT"
        if (msg.get("schema_version") != SCHEMA or
                msg.get("producer", {}).get("role") != ("test_fixture" if self.fixture_mode else "interaction") or
                not isinstance(msg.get("producer", {}).get("instance_id"), str) or
                not isinstance(msg.get("message_id"), str) or not isinstance(msg.get("session_id"), str) or
                msg.get("clock_id") != self.clock_id or type(msg.get("deadline_mono_ms")) is not int):
            reason = "INVALID_PAYLOAD"
        elif msg.get("evidence_mode") != ("synthetic" if self.fixture_mode else "live"):
            reason = "INVALID_PAYLOAD"
        elif action not in ACTIONS or not isinstance(d.get("utterance_id"), str) or not d["utterance_id"] or d.get("user_confirmed") is not True:
            reason = "INVALID_PAYLOAD"
        elif d.get("source_kind") not in ({"synthetic_fixture"} if self.fixture_mode else {"final_asr", "button"}):
            reason = "INVALID_PAYLOAD"
        elif d.get("source_kind") != "button" and (not d.get("final_transcript") or d.get("asr_stage") != "final"):
            reason = "INVALID_PAYLOAD"
        elif msg["deadline_mono_ms"] <= now:
            reason = "DEADLINE_EXCEEDED"
        elif action == "start_guidance" and any(x in d.get("final_transcript", "") for x in ("不要开始", "别开始")):
            reason = "NEGATED_INTENT"
        elif action == "end_guidance" and any(x in d.get("final_transcript", "") for x in ("不要结束", "不是让你结束", "别结束")):
            reason = "NEGATED_INTENT"
        out: list[dict[str, Any]] = []
        if reason == "OK":
            if action == "start_guidance":
                kind = d.get("target_ref", {}).get("kind") if isinstance(d.get("target_ref"), dict) else "local"
                if kind not in {"local", "route"} or self.mode != "idle":
                    reason = "BUSY" if self.mode != "idle" else "INVALID_TARGET"
                else:
                    self.task_kind = kind
                    self.route_id = d.get("target_ref", {}).get("route_id") if kind == "route" else None
                    valid, reason = self._valid_evidence(now)
                    observing = (kind == "local" and not valid and self.main_handshake
                                 and self.connected and self.output_connected and not self.output_revoked
                                 and bool(self.clock_id) and (self.last_evidence is None or
                                 self.last_evidence.get("clock_id") == self.clock_id))
                    if valid or observing:
                        reason = "OK"
                        self.epoch += 1
                        self.task_generation += 1
                        self.policy_active = False
                        self.policy.reset()
                        self.policy_completed_keys.clear()
                        self.fail_safe_sent = observing
                        self.task_id = req
                        self.last_guidance_text = None
                        self.delivery_by_key.clear()
                        self.recovery_pending = False
                        self.mode = "active_route" if kind == "route" else "active_local"
                        self.local_observing = observing
                        if not observing:
                            e = self.last_evidence
                            text = e["route"]["text"] if kind == "route" else e["space"]["text"]
                            out.append(self._guidance(now, text, "navigation", e["space"]["state_id"],
                                                      self._deadline(e)))
                    else:
                        self.task_kind = None
                        self.route_id = None
            elif action == "pause_guidance":
                if self.mode == "paused":
                    reason = "ALREADY_PAUSED"
                elif not self.mode.startswith("active"):
                    reason = "NOT_ACTIVE"
                else:
                    self.evidence_floor_ms = now
                    out.extend(self._cancel_events(now, "user_paused"))
                    self.mode = "paused"
                    self.policy_active = False
                    self.policy.reset()
                    self.policy_completed_keys.clear()
                    self.local_observing = False
                    self.epoch += 1
                    self.fail_safe_sent = False
                    self.danger_active = False
                    self.danger_text = None
                    self.danger_origin = None
                    self.danger_delivery = None
                    self.recovery_pending = False
                    if self.last_guidance_text and self.task_id:
                        record = self._delivery(self.last_guidance_text)
                        if not record["completed"]:
                            record["state"] = "paused"
                    self.pending_pause = req if out else None
                    self.pending_pause_cancels = {k for k, v in self.cancel_requests.items()
                                                  if v["task_generation"] == self.task_generation and v["ack"] not in CANCEL_RESOLVED}
                    self.pending_pause = req if self.pending_pause_cancels else None
                    if self.output_connected and not self.output_revoked:
                        self.output_stop = "unknown"
                        out.append(self._guidance(now, "已暂停。", "information", "paused",
                                                  now + CONTROL_CONFIRM_VALID_MS))
            elif action == "resume_guidance":
                if self.mode != "paused":
                    reason = "NOT_PAUSED"
                else:
                    valid, reason = self._valid_evidence(now, fresh_after_pause=True)
                    observing = (self.task_kind == "local" and not valid and self.main_handshake
                                 and self.connected and self.output_connected and not self.output_revoked
                                 and bool(self.clock_id) and (self.last_evidence is None or
                                 self.last_evidence.get("clock_id") == self.clock_id))
                    if self.pending_pause:
                        reason = "OUTPUT_STOP_UNCONFIRMED"
                    elif valid or observing:
                        reason = "OK"
                        e = self.last_evidence
                        if not observing:
                            text = e["route"]["text"] if self.task_kind == "route" else e["space"]["text"]
                            record = self._delivery(text)
                            if record["attempts"] >= NAV_MAX_ATTEMPTS and not record["completed"]:
                                reason = "GUIDANCE_UNDELIVERED"
                                record["state"] = "undelivered_exhausted"
                            elif record["completed"]:
                                self.delivery_by_key.pop(self._delivery_key(text), None)
                        if reason == "OK":
                            out.extend(self._cancel_events(now, "resumed"))
                            self.epoch += 1
                            self.fail_safe_sent = observing
                            self.mode = "active_route" if self.task_kind == "route" else "active_local"
                            self.policy_active = False
                            self.policy.reset()
                            self.policy_completed_keys.clear()
                            self.local_observing = observing
                            self.danger_active = False
                            self.danger_text = None
                            self.danger_origin = None
                            self.danger_delivery = None
                            self.recovery_pending = False
                            if observing and self.output_connected and not self.output_revoked:
                                self.output_stop = "unknown"
                                out.append(self._guidance(now, "已继续，正在重新确认。", "information",
                                                          "resumed_observing", now + CONTROL_CONFIRM_VALID_MS))
                            elif not observing:
                                out.append(self._guidance(now, text, "navigation", e["space"]["state_id"],
                                                          self._deadline(e)))
            elif action == "end_guidance":
                if self.mode == "idle":
                    reason = "NOT_ACTIVE"
                else:
                    out.extend(self._cancel_events(now, "user_ended"))
                    self.epoch += 1
                    self.mode = "idle"
                    self.policy_active = False
                    self.policy.reset()
                    self.policy_completed_keys.clear()
                    self.local_observing = False
                    self.danger_active = False
                    self.danger_text = None
                    self.danger_origin = None
                    self.danger_delivery = None
                    self.pending_pause = None
                    self.pending_pause_cancels.clear()
                    self.fail_safe_sent = False
                    self.task_kind = self.task_id = self.route_id = None
                    self.last_guidance_text = None
                    self.delivery_by_key.clear()
                    self.recovery_pending = False
                    self.last_evidence = None
                    self.evidence_floor_ms = now
                    self.last_reason = "ENDED"
                    if self.output_connected and not self.output_revoked:
                        self.output_stop = "unknown"
                        out.append(self._guidance(now, "已结束。", "information", "ended",
                                                  now + CONTROL_CONFIRM_VALID_MS))
            elif action == "repeat_guidance":
                valid, reason = self._valid_evidence(now)
                if not self.mode.startswith("active"):
                    reason = "NOT_ACTIVE"
                elif self.danger_active and self.last_evidence and self.last_evidence.get("priority") == "emergency":
                    reason = "DANGER_ACTIVE"
                elif valid:
                    ready, danger_reason = self._navigation_after_danger_ready(self.last_evidence)
                    if not ready:
                        reason = danger_reason
                        valid = False
                if self.mode.startswith("active") and valid and reason == "OK":
                    old = self.current_event_id
                    e = self.last_evidence
                    text = e["route"]["text"] if self.task_kind == "route" else e["space"]["text"]
                    out.extend(self._cancel_events(now, "repeat"))
                    self.delivery_by_key.pop(self._delivery_key(text), None)
                    out.append(self._guidance(now, text, "navigation", e["space"]["state_id"],
                                              self._deadline(e),
                                              supersedes=old))
        accepted = reason == "OK"
        pending = accepted and action == "pause_guidance" and self.pending_pause == req
        result = self._emit("control.result", now, {
            "accepted": accepted, "operation_state": "completed" if accepted else "rejected",
            "actual_mode": self.mode, "reason_code": reason,
            "output_cancel_pending": pending,
            "observation_only": self.local_observing,
            "state_id": (self.last_evidence or {}).get("space", {}).get("state_id"),
            "output_stop": self.output_stop,
        }, request_id=req, reply_to=msg.get("message_id"), session_id=msg.get("session_id"),
            status="ok" if accepted else "rejected",
            error=None if accepted else {"code": reason, "message": reason, "retryable": reason in {"STALE_STATE", "DEPENDENCY_UNAVAILABLE"}})
        self.controls[req] = copy.deepcopy(result)
        self.last_reason = reason
        return out + [result, {"type": "guidance.status", "data": self._status()}]

    def _playback(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        d = msg.get("data") or {}
        event_id, state = d.get("source_event_id"), d.get("state")
        self._check_output_source(msg)
        if (state not in PLAYBACK_STATES or not event_id or not isinstance(d.get("utterance_id"), str)
                or not isinstance(d.get("segment_index"), int) or d["segment_index"] < 0
                or d.get("priority") not in PRIORITIES or not isinstance(d.get("occurred_mono_ms"), int)):
            raise ValueError("invalid playback status")
        key = f"{event_id}:{d['utterance_id']}:{d['segment_index']}"
        event = self.events.get(event_id)
        if event and event["cancelled"] and state == "cancelled":
            self.playback[key] = {"state": "cancelled", "occurred_mono_ms": d.get("occurred_mono_ms"),
                                  "start_basis": None, "reason_code": d.get("reason_code"),
                                  "evidence_mode": msg["evidence_mode"]}
            return [{"type": "guidance.status", "data": self._status()}]
        if not event or event["epoch"] != self.epoch or event["cancelled"] or event["valid_until"] <= now:
            return [{"type": "guidance.status", "data": self._status()}]
        if d["priority"] != event["priority"]:
            raise ValueError("playback priority mismatch")
        if "utterance_id" not in event:
            event["utterance_id"] = d["utterance_id"]
        elif event["utterance_id"] != d["utterance_id"]:
            event["multiple_utterances"] = True
        previous = self.playback.get(key, {}).get("state")
        if previous in {"completed", "cancelled", "failed", "dropped_stale"} or (previous == "started" and state == "queued"):
            return [{"type": "guidance.status", "data": self._status()}]
        if state == "started" and d.get("start_basis") not in {"device_write", "loopback_measurement", "estimated"}:
            raise ValueError("playback start basis required")
        # 接收回执仅记录播放器事实，不能把已结束任务或已取消提示重新激活。
        self.playback[key] = {"state": state, "occurred_mono_ms": d.get("occurred_mono_ms"),
                              "start_basis": d.get("start_basis"), "reason_code": d.get("reason_code"),
                              "evidence_mode": msg["evidence_mode"]}
        delivery_key = event.get("delivery_key")
        if delivery_key in self.delivery_by_key:
            record = self.delivery_by_key[delivery_key]
            if d["segment_index"] > 0 or event.get("multiple_utterances"):
                record["completed"] = False
                record["state"] = "completion_unverified"
            elif state == "queued":
                record["state"] = "queued"
            elif state == "started":
                record["state"] = "started"
            elif state == "completed":
                other_segments = any(k.startswith(f"{event_id}:") and not k.endswith(":0") for k in self.playback)
                if (event["single_segment_confirmed"] and d["segment_index"] == 0
                        and not other_segments and not event.get("multiple_utterances")):
                    record["completed"] = True
                    record["state"] = "completed"
                    record["completion_basis"] = "single_segment_playback_completed"
                else:
                    record["completed"] = False
                    record["state"] = "completion_unverified"
            elif state in {"failed", "dropped_stale", "cancelled"}:
                record["state"] = "undelivered"
        if state == "completed" and event["single_segment_confirmed"] and d["segment_index"] == 0:
            other_segments = any(k.startswith(f"{event_id}:") and not k.endswith(":0") for k in self.playback)
            if not other_segments and not event.get("multiple_utterances"):
                event["terminal_confirmed"] = True
                if event.get('policy_key'):
                    self.policy_completed_keys.add(event['policy_key'])
        if (event.get("danger_text") and self.danger_delivery and
                self.danger_delivery["last_event_id"] == event_id):
            record = self.danger_delivery
            if d["segment_index"] > 0 or event.get("multiple_utterances"):
                record["completed"] = False
                record["state"] = "completion_unverified"
            elif state in {"queued", "started"}:
                record["state"] = state
            elif state == "completed":
                other_segments = any(k.startswith(f"{event_id}:") and not k.endswith(":0") for k in self.playback)
                if event["single_segment_confirmed"] and d["segment_index"] == 0 and not other_segments:
                    record["completed"] = True
                    record["state"] = "completed"
                    record["completion_basis"] = "single_segment_playback_completed"
                else:
                    record["state"] = "completion_unverified"
            elif state in {"failed", "dropped_stale", "cancelled"}:
                record["state"] = "undelivered"
        if state in {"failed", "dropped_stale"}:
            self.last_reason = d.get("reason_code") or "OUTPUT_UNAVAILABLE"
            return self._cancel_events(now, "playback_failed") + [{"type": "guidance.status", "data": self._status()}]
        return [{"type": "guidance.status", "data": self._status()}]

    def _cancel_result(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        req = msg.get("request_id")
        self._check_output_source(msg)
        if msg.get("status") != "ok" or req not in self.cancel_requests:
            raise ValueError("untrusted or unknown cancel result")
        if msg.get("reply_to") != self.cancel_requests[req]["message_id"]:
            raise ValueError("cancel reply_to mismatch")
        d = msg.get("data") or {}
        if d.get("target_event_id") != self.cancel_requests[req]["target_event_id"]:
            raise ValueError("cancel target mismatch")
        if self.cancel_requests[req]["ack"] in CANCEL_RESOLVED:
            return [{"type": "guidance.status", "data": self._status()}]
        self.cancel_requests[req]["background_compute_exited"] = d.get("background_compute_exited")
        if d.get("device_stopped") is True and d.get("queue_cleared") is True:
            self.cancel_requests[req]["ack"] = "stopped"
            self.cancel_requests[req]["ack_ms"] = now
        else:
            self.cancel_requests[req]["ack"] = "unknown"
        delivery_key = self.events.get(d["target_event_id"], {}).get("delivery_key")
        if (delivery_key in self.delivery_by_key and
                self.delivery_by_key[delivery_key]["last_event_id"] == d["target_event_id"]
                and not self.delivery_by_key[delivery_key]["completed"]
                and self.delivery_by_key[delivery_key]["state"] != "completion_unverified"):
            record = self.delivery_by_key[delivery_key]
            if self.cancel_requests[req]["ack"] == "stopped" and not self._pending_delivery_cancels(delivery_key):
                record["cancel_confirmed_ms"] = now
                record["state"] = "undelivered"
            else:
                record["state"] = "cancel_unconfirmed"
        target = self.events.get(d["target_event_id"], {})
        if (target.get("danger_text") and self.danger_delivery and
                self.danger_delivery["last_event_id"] == d["target_event_id"] and
                not self.danger_delivery["completed"] and
                self.danger_delivery["state"] != "completion_unverified"):
            record = self.danger_delivery
            if self.cancel_requests[req]["ack"] == "stopped" and not any(
                    v["ack"] not in CANCEL_RESOLVED and v["task_generation"] == self.task_generation and
                    self.events.get(v["target_event_id"], {}).get("priority") == "emergency"
                    for v in self.cancel_requests.values()):
                record["cancel_confirmed_ms"] = now
                record["state"] = "undelivered"
            else:
                record["state"] = "cancel_unconfirmed"
        if self.danger_delivery and not self.danger_delivery["completed"] and self.danger_delivery["state"] != "completion_unverified":
            related = [v for v in self.cancel_requests.values()
                       if v["task_generation"] == self.task_generation and
                       self.events.get(v["target_event_id"], {}).get("priority") == "emergency"]
            if (related and any(v["target_event_id"] == self.danger_delivery["last_event_id"] for v in related)
                    and all(v["ack"] in CANCEL_RESOLVED for v in related)):
                self.danger_delivery["cancel_confirmed_ms"] = max(v["ack_ms"] for v in related)
                self.danger_delivery["state"] = "undelivered"
        targets = self.pending_pause_cancels or {req}
        same_task = self.cancel_requests[req]["task_generation"] == self.task_generation
        cancels_resolved = (same_task and self.mode in {"paused", "idle"} and
                            all(self.cancel_requests[x]["ack"] in CANCEL_RESOLVED for x in targets))
        if cancels_resolved and all(self.cancel_requests[x]["ack"] == "stopped" for x in targets):
            current = self.events.get(self.current_event_id, {}) if self.current_event_id else {}
            information_active = (current.get("priority") == "information" and
                                  not current.get("terminal_confirmed") and
                                  not current.get("cancelled"))
            if not information_active:
                self.output_stop = "confirmed"
        out = []
        if self.pending_pause and self.mode == "paused" and cancels_resolved:
            pause_req = self.pending_pause
            self.pending_pause = None
            self.pending_pause_cancels.clear()
            old = self.controls.get(pause_req)
            if old:
                result = copy.deepcopy(old)
                result["data"]["output_cancel_pending"] = False
                result["data"]["output_stop"] = self.output_stop
                result["timestamp_mono_ms"] = now
                self.controls[pause_req] = result
                out.append(result)
        return out + [{"type": "guidance.status", "data": self._status()}]

    def _check_output_source(self, msg: dict[str, Any]) -> None:
        p = msg.get("producer") or {}
        expected_mode = "synthetic" if self.fixture_mode else "live"
        expected_role = "test_fixture" if self.fixture_mode and self.output_instance is None else "interaction"
        if (msg.get("schema_version") != SCHEMA or msg.get("evidence_mode") != expected_mode
                or msg.get("clock_id") != self.clock_id or p.get("role") != expected_role
                or not p.get("instance_id") or self.output_revoked or (self.output_instance is not None and
                (not self.output_connected or p.get("instance_id") != self.output_instance))):
            raise ValueError("untrusted output status")

    def _connection(self, msg: dict[str, Any], now: int) -> list[dict[str, Any]]:
        connected = msg.get("data", {}).get("connected") is True
        if not connected:
            was_connected = self.connected
            self.connected = False
            self.last_evidence = None
            self.evidence_floor_ms = now
            self.last_reason = "DEPENDENCY_UNAVAILABLE"
            if was_connected and self.mode.startswith("active"):
                self.fail_safe_sent = False
            return self._fail_safe(now, "DEPENDENCY_UNAVAILABLE")
        # 重连仍需新的有效依据，不恢复旧提示。
        self.connected = True
        self.last_evidence = None
        self.clock_id = None
        self.evidence_producer = None
        self.evidence_sequence = -1
        self.main_handshake = False
        self.last_reason = "NEED_FRESH_EVIDENCE"
        return [{"type": "guidance.status", "data": self._status()}]

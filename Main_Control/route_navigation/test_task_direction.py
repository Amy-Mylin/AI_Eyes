"""任务方向来源、时间和epoch边界回归。"""
from __future__ import annotations

import copy
import unittest

import numpy as np

from navigation import LocalTracker, RouteNavigator, load_capture_frame, load_route
from task_direction import TaskDirectionProvider


def local(stamp=1000, frame="f1", epoch=1, mode="offline_replay"):
    return {"source_capture": "a", "run_id": "r", "session_id": "s", "stream_id": "c",
            "frame_id": frame, "rgb_frame_id": int(frame[1:]) if frame[1:].isdigit() else 1,
            "depth_frame_id": int(frame[1:]) if frame[1:].isdigit() else 1,
            "rgb_timestamp_ms": stamp, "depth_timestamp_ms": stamp + 10,
            "clock": "timestamp_domain.system_time", "depth_clock": "timestamp_domain.system_time",
            "coordinate_frame": "rgb_optical_x_right_y_down_z_forward", "reference_epoch": epoch,
            "tracking": "tracking", "T_anchor_camera": np.eye(4).tolist(),
            "valid_until_ms": stamp + 700, "evidence_mode": mode, "live_actionable": False}


def event(pose, vector=None):
    vector = vector or [1, 0, 0]
    return {"event_type": "task_reference_declared", "vector_source": "explicit_initial_task_reference",
            "source_category": "existing_task_initialization_reference", "is_explicit": True,
            "evidence_mode": "synthetic_state",
            "event_id": "event-1", "source_evidence_id": "task-entry-1", "vector_anchor": vector,
            "valid_until_ms": 1500,
            **{k: pose[k] for k in ("source_capture", "run_id", "session_id", "stream_id", "frame_id",
                                  "rgb_frame_id", "depth_frame_id", "rgb_timestamp_ms", "clock",
                                  "reference_epoch", "coordinate_frame")}}


class TaskDirectionTest(unittest.TestCase):
    def test_default_unknown_and_bare_begin_rejected(self):
        p = TaskDirectionProvider()
        self.assertEqual(p.observe(local())["task_status"], "unknown")
        begin = event(local())
        begin["event_type"] = "start_guidance"
        self.assertFalse(p.declare_initial(local(), [1, 0, 0], begin)["accepted"])
        huge = event(local(), [1e308, 0, 0])
        self.assertFalse(p.declare_initial(local(), [1e308, 0, 0], huge)["accepted"])

    def test_explicit_turn_loss_recover_epoch_and_idempotence(self):
        p = TaskDirectionProvider()
        original = local()
        declaration = event(original)
        self.assertTrue(p.declare_initial(original, [1, 0, 0], declaration)["accepted"])
        declaration["valid_until_ms"] = 9000
        declaration["vector_anchor"][0] = 9
        self.assertEqual(p.observe(original)["task_reference_deadline_ms"], 1500)
        self.assertEqual(p.declare_initial(original, [1, 0, 0], event(original))["reason"], "same_event_idempotent")
        changed = event(original, [0, 1, 0])
        self.assertEqual(p.declare_initial(original, [0, 1, 0], changed)["reason"], "event_id_payload_conflict")
        turned = local(1100, "f2")
        t = np.eye(4)
        t[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        turned["T_anchor_camera"] = t.tolist()
        a = p.observe(turned)
        self.assertEqual(a["task_direction"], [1, 0, 0])
        self.assertNotEqual(a["camera_forward_anchor"], [0, 0, 1])
        lost = local(1200, "f3")
        lost.update(tracking="lost", T_anchor_camera=None, valid_until_ms=None)
        self.assertTrue(p.observe(lost)["revoke_previous"])
        self.assertEqual(p.observe(local(1300, "f4"))["task_direction"], [1, 0, 0])
        self.assertEqual(p.observe(local(1400, "f5", 2))["reason"], "source_or_epoch_changed_reference_revoked")

    def test_time_identity_and_repeat(self):
        p = TaskDirectionProvider()
        first = local(mode="live")
        declaration = event(first)
        self.assertFalse(p.declare_initial(first, [1, 0, 0], declaration)["accepted"])
        self.assertFalse(p.declare_initial(first, [1, 0, 0], declaration, now_ms=999)["accepted"])
        self.assertFalse(p.declare_initial(first, [1, 0, 0], declaration, now_ms="bad")["accepted"])
        self.assertTrue(p.declare_initial(first, [1, 0, 0], declaration, now_ms=1000)["accepted"])
        self.assertEqual(p.observe(first)["task_status"], "unknown")
        self.assertEqual(p.observe(first, now_ms=1001)["task_status"], "development_declared")
        self.assertTrue(p.observe(first, now_ms=1002)["revoke_previous"])
        self.assertEqual(p.observe(local(1500, "f2", mode="live"), now_ms=1500)["task_status"], "unknown")
        wrong = event(local())
        wrong["clock"] = "wrong"
        self.assertFalse(TaskDirectionProvider().declare_initial(local(), [1, 0, 0], wrong)["accepted"])

    def test_original_deadline_and_real_records_without_declaration(self):
        p = TaskDirectionProvider()
        original = local()
        self.assertTrue(p.declare_initial(original, [1, 0, 0], event(original))["accepted"])
        self.assertEqual(p.observe(local(1499, "f2"))["task_status"], "development_declared")
        expired = p.observe(local(1500, "f3"))
        self.assertEqual(expired["reason"], "original_reference_or_pose_expired")
        self.assertTrue(expired["revoke_previous"])
        for name in ("dynamic_baseline_result.json", "task_direction_dynamic_v1/replay_result.json"):
            with self.subTest(name=name):
                import json
                from pathlib import Path
                data = json.loads((Path("Main_Control/route_navigation/evidence") / name).read_text(encoding="utf-8"))
                groups = [c["rows"] for c in data["captures"]] if name.startswith("dynamic") else [data["local_rows"]]
                for rows in groups:
                    self.assertEqual(TaskDirectionProvider().observe(rows[0])["task_status"], "unknown")

    def test_development_route_only(self):
        folder = "Scene_Capture/captures/20261109_165408"
        route = load_route("Main_Control/route_navigation/evidence/development_route.json")
        frame = load_capture_frame(folder, 76)
        local_pose = LocalTracker().update(frame)
        location = RouteNavigator(route).localize(frame)
        result = TaskDirectionProvider(route=route).observe(local_pose, location)
        self.assertEqual(result["task_status"], "development_candidate")
        self.assertFalse(result["live_actionable"])
        self.assertIsNone(result["body_forward_anchor"])
        self.assertEqual(result["task_reference_epoch"], route["reference_epoch"])
        changed = copy.deepcopy(route)
        changed["status"] = "verified_navigation_route"
        changed["verified_navigation_routes"] = 1
        with self.assertRaises(ValueError):
            TaskDirectionProvider(route=changed)

    def test_epoch_change_through_route_branch_revokes_old_declaration(self):
        p = TaskDirectionProvider()
        original = local()
        self.assertTrue(p.declare_initial(original, [1, 0, 0], event(original))["accepted"])
        self.assertEqual(p.observe(original)["task_status"], "development_declared")
        newer = p.observe(local(1100, "f2", epoch=2), route_location={})
        self.assertIsNone(p.declaration)
        self.assertTrue(newer["revoke_previous"])
        old = p.observe(local(1200, "f3", epoch=1))
        self.assertEqual(old["reason"], "reference_epoch_regressed")
        self.assertIsNone(old["task_direction"])


if __name__ == "__main__":
    unittest.main()

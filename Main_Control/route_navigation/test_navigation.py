"""关键失效边界回归；路线状态输入是明确的合成位置/方向/通路。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from navigation import Frame, LocalTracker, RouteNavigator, RouteRecorder, load_capture_frame, load_route, save_route_atomic


def fake_route():
    nodes = []
    for x in (0.0, 1.0, 2.0):
        t = np.eye(4)
        t[0, 3] = x
        nodes.append({"T_route_camera": t.tolist(), "uv": [], "des": [], "z": []})
    return {"route_id": "synthetic", "route_revision": "testrev", "source_capture": "a",
            "record_session_id": "s", "reference_epoch": 7, "nodes": nodes}


def location(x, frame_id, time=1000, status="localized", y=0):
    t = np.eye(4)
    t[0, 3] = x
    t[1, 3] = y
    return {"source_capture": "a", "run_id": "r", "session_id": "s", "stream_id": "c", "frame_id": frame_id,
            "rgb_timestamp_ms": time, "clock": "timestamp_domain.system_time", "reference_epoch": 7,
            "coordinate_frame": "rgb_optical_x_right_y_down_z_forward",
            "route_id": "synthetic", "route_revision": "testrev", "route_anchor_id": "synthetic:testrev:a:s:7",
            "route_status": status, "reason": "ok" if status == "localized" else "no_qualified_reference",
            "T_route_camera": t.tolist() if status == "localized" else None,
            "valid_until_ms": time + 700 if status == "localized" else None}


def body(frame_id, time):
    return {"frame_id": frame_id, "source_capture": "a", "run_id": "r", "session_id": "s", "stream_id": "c",
            "clock": "timestamp_domain.system_time", "route_reference_epoch": 7,
            "route_id": "synthetic", "route_revision": "testrev", "route_anchor_id": "synthetic:testrev:a:s:7",
            "route_coordinate_frame": "rgb_optical_x_right_y_down_z_forward", "valid_until_ms": time + 100}


def spatial(frame_id, time, **extra):
    return {"frame_id": frame_id, "source_capture": "a", "run_id": "r", "session_id": "s", "stream_id": "c",
            "clock": "timestamp_domain.system_time", "route_reference_epoch": 7,
            "route_id": "synthetic", "route_revision": "testrev", "route_anchor_id": "synthetic:testrev:a:s:7",
            "route_coordinate_frame": "rgb_optical_x_right_y_down_z_forward",
            "valid_until_ms": time + 100, "connected_passage_valid": True, **extra}


class NavigationStateTest(unittest.TestCase):
    def test_offline_global_time_keeps_pair_identity_and_live_strict(self):
        class StableVisual:
            def features(self, frame):
                return {"id": frame.frame_id}

            def estimate(self, reference, query, calibration):
                return np.eye(4), {"reason": "ok", "inliers": 50}

        f0, f1 = [load_capture_frame("Scene_Capture/captures/20261109_165408", i)
                  for i in (0, 1)]
        for frame in (f0, f1):
            frame.clock = frame.depth_clock = "timestamp_domain.global_time"
        tracker = LocalTracker(visual=StableVisual(), mode="offline_replay")
        first = tracker.update(f0)
        self.assertEqual(first["tracking"], "initializing")
        self.assertEqual(tracker.update(f1)["tracking"], "tracking")
        self.assertFalse(tracker.update(f1)["live_actionable"])
        self.assertIsNone(tracker.invalidate(f1.rgb_timestamp_ms + 699,
                                             clock="timestamp_domain.global_time"))
        stale_depth = copy.copy(f1)
        stale_depth.frame_id = "new-depth-stale"
        stale_depth.rgb_frame_id += 1
        stale_depth.depth_frame_id += 1
        stale_depth.rgb_timestamp_ms += 10
        stale_depth.depth_timestamp_ms = f1.depth_timestamp_ms - 1
        self.assertEqual(tracker.update(stale_depth)["reason"], "stale_or_reordered_frame")
        mixed = copy.copy(stale_depth)
        mixed.depth_clock = "timestamp_domain.system_time"
        self.assertEqual(tracker.update(mixed)["reason"], "rgb_depth_pair_invalid")
        renewed = tracker.update(f1)
        self.assertEqual(renewed["tracking"], "initializing")
        switched = copy.copy(f1)
        switched.frame_id = "system-new-domain"
        switched.rgb_frame_id += 2
        switched.depth_frame_id += 2
        switched.rgb_timestamp_ms += 20
        switched.depth_timestamp_ms += 20
        switched.clock = switched.depth_clock = "timestamp_domain.system_time"
        outcome = tracker.update(switched)
        self.assertEqual(outcome["tracking"], "initializing")
        self.assertEqual(outcome["reason"], "clock_domain_changed_new_anchor")
        self.assertTrue(outcome["revoke_previous"])
        self.assertEqual(tracker.invalidate(switched.rgb_timestamp_ms + 1,
                                            clock="timestamp_domain.global_time")["reason"],
                         "invalid_invalidation_clock")
        for bad_domain in ("timestamp_domain.hardware_clock", "global_time"):
            frame = copy.copy(f0)
            frame.clock = frame.depth_clock = bad_domain
            self.assertEqual(LocalTracker(visual=StableVisual()).update(frame)["reason"],
                             "rgb_depth_pair_invalid")
        self.assertEqual(LocalTracker(visual=StableVisual(), mode="live").update(
            f0, now_ms=f0.rgb_timestamp_ms)["reason"], "rgb_depth_pair_invalid")
        enabled = LocalTracker(visual=StableVisual(), mode="live",
                               allow_live_global_time=True)
        self.assertEqual(enabled.update(f0, now_ms=f0.rgb_timestamp_ms)["tracking"],
                         "initializing")
        self.assertEqual(enabled.update(f1, now_ms=f1.rgb_timestamp_ms)["tracking"],
                         "tracking")
        self.assertEqual(LocalTracker(visual=StableVisual(), mode="live",
                                      allow_live_global_time=True).update(
            f0, now_ms=f0.rgb_timestamp_ms + 700)["reason"],
            "live_frame_expired_or_clock_invalid")

    def test_start_progress_loss_restore_and_stale(self):
        nav = RouteNavigator(fake_route())
        a = nav.step(location(0.02, "1"), [1, 0, 0], body("1", 1000), spatial("1", 1000))
        self.assertTrue(a["actionable"])
        b = nav.step(location(1.05, "2", 1100), [1, 0, 0], body("2", 1100), spatial("2", 1100))
        self.assertEqual(b["segment_index"], 1)
        self.assertFalse(nav.step(location(1.05, "2", 1100))["actionable"])
        self.assertEqual(nav.step(location(1.05, "3", 1200, "lost"))["state"], "lost")
        self.assertFalse(nav.step(location(1.04, "4", 1300), [1, 0, 0], body("4", 1300), spatial("old", 1300))["actionable"])
        restored = nav.step(location(1.04, "5", 1400), [1, 0, 0], body("5", 1400), spatial("5", 1400))
        self.assertEqual(restored["reason"], "route_restored")

    def test_body_and_connected_reconnect_gate(self):
        nav = RouteNavigator(fake_route())
        self.assertEqual(nav.step(location(0.01, "1"))["reason"], "body_direction_unverified")
        self.assertEqual(nav.step(location(0.01, "2", 1100), [-1, 0, 0], body("2", 1100), spatial("2", 1100))["reason"], "body_direction_mismatch")
        self.assertEqual(nav.step(location(0.01, "3", 1200), [1, 0, 0], body("3", 1200), spatial("wrong", 1200))["reason"], "current_connected_passage_unverified")
        self.assertTrue(nav.step(location(0.01, "start", 1250), [1, 0, 0], body("start", 1250), spatial("start", 1250))["actionable"])
        devloc = location(0.5, "4", 1300, y=0.5)
        dev = nav.step(devloc, [0, -1, 0], body("4", 1300), spatial("4", 1300))
        self.assertEqual(dev["state"], "deviated")
        self.assertIsNotNone(dev["reconnect_request"])
        req = nav.reconnect_request(location(0.5, "5", 1400, y=0.5))
        reconnect = nav.step(location(0.5, "5", 1400, y=0.5), [0, -1, 0], body("5", 1400),
                             spatial("5", 1400, reconnect_path_valid=True, reconnect_request_id=req["request_id"],
                                     target_segment_index=req["target_segment_index"],
                                     target_route_position=req["target_route_position"],
                                     from_route_position=req["from_route_position"],
                                     connection_direction_route=req["suggested_connection_direction"]))
        self.assertEqual(reconnect["state"], "reconnecting")
        self.assertTrue(reconnect["actionable"])

    def test_pair_clock_calibration_and_expiry(self):
        frame = load_capture_frame("Scene_Capture/captures/20261109_165408", 0)
        tracker = LocalTracker()
        pair = copy.copy(frame)
        pair.depth_clock = "timestamp_domain.hardware_clock"
        self.assertEqual(tracker.update(pair)["reason"], "rgb_depth_pair_invalid")
        bad = copy.copy(frame)
        bad.calibration = copy.deepcopy(frame.calibration)
        bad.calibration["depth_scale_m"] = float("nan")
        self.assertIn("invalid_calibration", tracker.update(bad)["reason"])
        first = tracker.update(frame)
        self.assertEqual(first["tracking"], "initializing")
        self.assertEqual(first["evidence_mode"], "offline_replay")
        self.assertFalse(first["live_actionable"])
        prior = first["reference_epoch"]
        expired = tracker.invalidate(frame.rgb_timestamp_ms + 701)
        self.assertEqual(expired["reference_epoch"], prior + 1)
        self.assertEqual(expired["tracking"], "lost")
        self.assertEqual(expired["evidence_mode"], "offline_replay")
        self.assertFalse(expired["live_actionable"])

    def test_binding_negative_matrix_and_segment_projection(self):
        keys = {"source_capture": "wrong", "run_id": "wrong", "session_id": "wrong", "stream_id": "wrong",
                "frame_id": "wrong", "clock": "wrong", "route_reference_epoch": 99,
                "route_coordinate_frame": "wrong", "route_id": "other", "route_revision": "other",
                "route_anchor_id": "other"}
        for field, wrong in keys.items():
            with self.subTest(field=field):
                nav = RouteNavigator(fake_route())
                loc = location(0.01, "1")
                b, s = body("1", 1000), spatial("1", 1000)
                b[field] = wrong
                self.assertFalse(nav.step(loc, [1, 0, 0], b, s)["actionable"])
                nav = RouteNavigator(fake_route())
                s[field] = wrong
                self.assertFalse(nav.step(loc, [1, 0, 0], body("1", 1000), s)["actionable"])
        nav = RouteNavigator(fake_route())
        wrong_epoch = location(0.01, "1")
        wrong_epoch["reference_epoch"] = 77
        self.assertFalse(nav.step(wrong_epoch, [1, 0, 0], body("1", 1000), spatial("1", 1000))["actionable"])
        other_route = fake_route()
        other_route["route_id"] = "different_route"
        other_route["route_revision"] = "different_revision"
        other = RouteNavigator(other_route)
        self.assertFalse(other.step(location(0.01, "1"), [1, 0, 0], body("1", 1000), spatial("1", 1000))["actionable"])
        nav = RouteNavigator(fake_route())
        nav.step(location(0.01, "1"), [1, 0, 0], body("1", 1000), spatial("1", 1000))
        mid = nav.step(location(0.5, "2", 1100), [1, 0, 0], body("2", 1100), spatial("2", 1100))
        self.assertTrue(mid["actionable"])
        self.assertEqual(mid["distance_to_route_m"], 0.0)
        self.assertFalse(nav.step(location(0.6, "3", 1200), [1, 0, 0], body("3", 1200), spatial("3", 1200), now_ms=2000)["actionable"])

    def test_unsupported_clock_nan_reflection_and_start_gate(self):
        for field, wrong in (("clock", "wrong"), ("rgb_timestamp_ms", float("nan")),
                             ("valid_until_ms", float("inf"))):
            with self.subTest(field=field):
                loc = location(0, "1")
                loc[field] = wrong
                nav = RouteNavigator(fake_route())
                self.assertFalse(nav.step(loc, [1, 0, 0], body("1", 1000), spatial("1", 1000))["actionable"])
        loc = location(0, "1")
        loc["T_route_camera"][0][0] = -1
        self.assertEqual(RouteNavigator(fake_route()).step(loc)["reason"], "route_pose_invalid")
        nav = RouteNavigator(fake_route())
        far = nav.step(location(1.9, "1"), [1, 0, 0], body("1", 1000), spatial("1", 1000))
        self.assertEqual(far["reason"], "start_not_confirmed")
        self.assertFalse(far["live_actionable"])

    def test_record_provenance_package_and_calibration_reset(self):
        folder = "Scene_Capture/captures/20261109_165408"
        f0, f1, f2 = [load_capture_frame(folder, i) for i in range(3)]
        tracker = LocalTracker()
        tracker.update(f0)
        p1 = tracker.update(f1)
        self.assertEqual(p1["tracking"], "tracking")
        recorder = RouteRecorder("test")
        tampered = dict(p1, session_id="wrong")
        with self.assertRaises(ValueError):
            recorder.add(f1, tampered)
        recorder.add(f1, p1)
        changed = copy.copy(f2)
        changed.calibration = copy.deepcopy(f2.calibration)
        changed.calibration["color"]["fx"] += 0.1
        reset_pose = tracker.update(changed)
        self.assertEqual(reset_pose["tracking"], "initializing")
        self.assertEqual(reset_pose["reference_epoch"], p1["reference_epoch"] + 1)
        self.assertTrue(reset_pose["revoke_previous"])
        self.assertEqual(tracker.reset()["previous_epoch"], reset_pose["reference_epoch"])
        self.assertTrue(tracker.invalidate(float("nan"))["revoke_previous"])
        route_file = Path("Main_Control/route_navigation/evidence/development_route.json")
        real = load_route(route_file)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "broken.json"
            damaged = copy.deepcopy(real)
            damaged["nodes"][0]["T_route_camera"][0][0] = -1
            save_route_atomic(path, damaged)
            with self.assertRaises(ValueError):
                load_route(path)
            damaged = copy.deepcopy(real)
            damaged["nodes"][0]["des"][0] = [1, 2]
            save_route_atomic(path, damaged)
            with self.assertRaises(ValueError):
                load_route(path)
        navigator = RouteNavigator(real)
        ref = load_capture_frame(folder, 72, run_id="new")
        self.assertEqual(navigator.localize(ref)["reason"], "reference_frame_not_query")

    def test_turn_jump_reconfirmation_and_reconnect_pending(self):
        route = fake_route()
        coords = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 1)]
        for node, (x, y) in zip(route["nodes"], coords[:3]):
            node["T_route_camera"][0][3] = x
            node["T_route_camera"][1][3] = y
        for x, y in coords[3:]:
            t = np.eye(4)
            t[0, 3], t[1, 3] = x, y
            route["nodes"].append({"T_route_camera": t.tolist(), "uv": [], "des": [], "z": []})
        nav = RouteNavigator(route)
        self.assertTrue(nav.step(location(0.02, "1"), [1, 0, 0], body("1", 1000), spatial("1", 1000))["actionable"])
        turn = nav.step(location(1, "2", 1100, y=0.25), [0, 1, 0], body("2", 1100), spatial("2", 1100))
        self.assertTrue(turn["actionable"])
        self.assertEqual(turn["segment_index"], 1)
        nav.step(location(1, "3", 1200, status="lost"))
        jump = nav.step(location(2.8, "4", 1300, y=1), [1, 0, 0], body("4", 1300), spatial("4", 1300))
        self.assertEqual(jump["reason"], "progress_reconfirmation_required")
        self.assertFalse(jump["actionable"])
        nav2 = RouteNavigator(fake_route())
        nav2.step(location(0.02, "1"), [1, 0, 0], body("1", 1000), spatial("1", 1000))
        deviation = nav2.step(location(0.5, "2", 1100, y=0.5), [1, 0, 0], body("2", 1100), spatial("2", 1100))
        self.assertEqual(deviation["reason"], "body_direction_mismatch")
        req = nav2.reconnect_request(location(0.5, "3", 1200, y=0.5))
        approved = spatial("3", 1200, reconnect_path_valid=True, reconnect_request_id=req["request_id"],
                           target_segment_index=req["target_segment_index"],
                           target_route_position=req["target_route_position"],
                           from_route_position=req["from_route_position"],
                           connection_direction_route=req["suggested_connection_direction"])
        self.assertEqual(nav2.step(location(0.5, "3", 1200, y=0.5), [0, -1, 0], body("3", 1200), approved)["state"], "reconnecting")
        still_far = nav2.step(location(0.5, "4", 1300, y=0.5), [0, -1, 0], body("4", 1300), spatial("4", 1300))
        self.assertEqual(still_far["state"], "deviated")
        self.assertFalse(still_far["actionable"])

    def test_deadline_is_exclusive(self):
        for now, expected in ((1099, True), (1100, False), (1101, False)):
            with self.subTest(now=now):
                nav = RouteNavigator(fake_route())
                loc = location(0.02, "1")
                loc["valid_until_ms"] = 1100
                result = nav.step(loc, [1, 0, 0], body("1", 1000), spatial("1", 1000), now_ms=now)
                self.assertEqual(result["actionable"], expected)
        frame = load_capture_frame("Scene_Capture/captures/20261109_165408", 0)
        tracker = LocalTracker()
        tracker.update(frame)
        self.assertIsNone(tracker.invalidate(frame.rgb_timestamp_ms + 699))
        self.assertEqual(tracker.invalidate(frame.rgb_timestamp_ms + 700)["reason"], "pose_expired_no_new_frame")
        nav = RouteNavigator(fake_route())
        nav.step(location(0.02, "1"), [1, 0, 0], body("1", 1000), spatial("1", 1000))
        self.assertIsNone(nav.invalidate(1099))
        self.assertEqual(nav.invalidate(1100)["reason"], "route_expired_no_new_frame")
        self.assertTrue(nav.invalidate(1701, clock="wrong")["revoke_previous"])

    def test_frame_dtype_and_order_fail_closed(self):
        folder = "Scene_Capture/captures/20261109_165408"
        f0, f1 = load_capture_frame(folder, 0), load_capture_frame(folder, 1)
        tracker = LocalTracker()
        tracker.update(f0)
        bad = copy.copy(f1)
        bad.depth = f1.depth.astype(np.float32)
        result = tracker.update(bad)
        self.assertEqual(result["tracking"], "lost")
        self.assertTrue(result["revoke_previous"])
        self.assertEqual(tracker.update(f1)["tracking"], "tracking")
        stale = copy.copy(f1)
        stale.rgb_timestamp_ms += 1
        stale.depth_timestamp_ms += 1
        self.assertEqual(tracker.update(stale)["reason"], "frame_number_reordered")
        route = load_route("Main_Control/route_navigation/evidence/development_route.json")
        nav = RouteNavigator(route)
        q = load_capture_frame(folder, 76)
        self.assertEqual(nav.localize(q)["route_status"], "localized")
        self.assertEqual(nav.localize(load_capture_frame(folder, 77))["evidence_mode"], "offline_replay")
        self.assertEqual(nav.localize(q)["reason"], "stale_or_reordered_query")

    def test_conflicting_direct_and_incremental_pose_revokes(self):
        class TwoHypotheses:
            def features(self, frame):
                return {"frame_id": frame.frame_id}

            def estimate(self, reference, query, calibration):
                transform = np.eye(4)
                if query["frame_id"] == "f00001":
                    transform[0, 3] = 0.01
                elif reference["frame_id"] == "f00001":
                    transform[0, 3] = 0.3
                return transform, {"reason": "ok", "inliers": 50, "reprojection_median_px": 0.2}

        tracker = LocalTracker(visual=TwoHypotheses())
        folder = "Scene_Capture/captures/20261109_165408"
        tracker.update(load_capture_frame(folder, 0))
        self.assertEqual(tracker.update(load_capture_frame(folder, 1))["tracking"], "tracking")
        conflict = tracker.update(load_capture_frame(folder, 2))
        self.assertEqual(conflict["reason"], "conflicting_pose_hypotheses")
        self.assertEqual(conflict["tracking"], "lost")
        self.assertTrue(conflict["revoke_previous"])
        self.assertIn("increment_quality", conflict["quality"])
        self.assertIn("direct_anchor_quality", conflict["quality"])


if __name__ == "__main__":
    unittest.main()

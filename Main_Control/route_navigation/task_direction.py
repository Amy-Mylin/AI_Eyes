"""任务方向生产者：独立保留任务锚点，不把相机姿态或身体朝向混为一谈。"""
from __future__ import annotations

import hashlib
import copy
import json
from typing import Any, Callable

import numpy as np


IDENTITY = ("source_capture", "run_id", "session_id", "stream_id", "frame_id",
            "rgb_frame_id", "depth_frame_id", "rgb_timestamp_ms", "clock",
            "coordinate_frame", "reference_epoch")


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError, OverflowError):
        return False


def _time(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and bool(np.isfinite(value))


def _unit(value: Any) -> list[float] | None:
    try:
        v = np.asarray(value, float)
        if v.shape != (3,) or not np.all(np.isfinite(v)):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            norm = float(np.linalg.norm(v))
        if not np.isfinite(norm) or norm < 1e-6:
            return None
        return (v / norm).tolist()
    except (TypeError, ValueError):
        return None


def _pose(value: Any) -> np.ndarray | None:
    try:
        t = np.asarray(value, float)
        if (t.shape != (4, 4) or not np.all(np.isfinite(t)) or
            not np.allclose(t[3], [0, 0, 0, 1], atol=1e-4) or
            np.linalg.norm(t[:3, :3].T @ t[:3, :3] - np.eye(3)) > 0.03 or
            abs(np.linalg.det(t[:3, :3]) - 1) > 0.02):
            return None
        return t
    except (TypeError, ValueError):
        return None


def _revision(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class TaskDirectionProvider:
    """主控显式调用 declare_initial；可选回调用于项目已有的事件校验。"""
    def __init__(self, *, verify_initial_event: Callable[[dict[str, Any]], bool] | None = None,
                 route: dict[str, Any] | None = None):
        self.verify_initial_event = verify_initial_event
        if route is not None:
            if (route.get("status") != "development_recorded" or route.get("verified_navigation_routes") != 0 or
                route.get("route_revision") != _revision({k: v for k, v in route.items() if k != "route_revision"})):
                raise ValueError("unverified_or_changed_route_package")
        self.route = copy.deepcopy(route)
        self.declaration = None
        self.anchor_revision = None
        self.last_pose = None
        self.last_pose_time = None
        self.last_pose_identity = None
        self.was_available = False
        self.last_observed_identity = None
        self.last_observed_time = None
        self.max_epoch_by_source = {}

    def declare_initial(self, local_pose: dict[str, Any], vector_anchor: list[float],
                        declaration: dict[str, Any], *, now_ms: float | None = None) -> dict[str, Any]:
        """显式任务参考声明须绑定原始pose与主控认可的上游事件；start_guidance无效。"""
        vector = _unit(vector_anchor)
        current = local_pose.get("rgb_timestamp_ms") if now_ms is None else now_ms
        if vector is None or _pose(local_pose.get("T_anchor_camera")) is None or local_pose.get("tracking") not in ("initializing", "tracking"):
            return {"accepted": False, "reason": "initial_pose_or_vector_invalid"}
        if (declaration.get("event_type") != "task_reference_declared" or
            declaration.get("vector_source") != "explicit_initial_task_reference" or
            declaration.get("source_category") != "existing_task_initialization_reference" or
            declaration.get("evidence_mode") not in ("synthetic_state", "upstream_task_event") or
            declaration.get("is_explicit") is not True or
            not isinstance(declaration.get("event_id"), str) or not declaration["event_id"] or
            not isinstance(declaration.get("source_evidence_id"), str) or not declaration["source_evidence_id"] or
            any(declaration.get(k) != local_pose.get(k) for k in IDENTITY) or
            declaration.get("vector_anchor") != vector_anchor or
            local_pose.get("clock") != "timestamp_domain.system_time" or
            local_pose.get("coordinate_frame") != "rgb_optical_x_right_y_down_z_forward" or
            any(not isinstance(local_pose.get(k), str) or not local_pose[k] for k in IDENTITY[:5]) or
            not isinstance(local_pose.get("reference_epoch"), int) or local_pose["reference_epoch"] < 1 or
            not _time(local_pose.get("rgb_timestamp_ms")) or not _time(current) or current < local_pose["rgb_timestamp_ms"] or
            not _time(declaration.get("valid_until_ms")) or
            declaration["valid_until_ms"] <= current or
            not _time(local_pose.get("valid_until_ms")) or
            local_pose["valid_until_ms"] <= current):
            return {"accepted": False, "reason": "initial_declaration_provenance_invalid"}
        if local_pose.get("evidence_mode") == "live" and now_ms is None:
            return {"accepted": False, "reason": "live_declaration_requires_current_time"}
        if self.declaration is not None and declaration["event_id"] == self.declaration["event"]["event_id"]:
            if declaration != self.declaration["event"] or vector != self.declaration["vector"]:
                return {"accepted": False, "reason": "event_id_payload_conflict"}
            return {"accepted": True, "reason": "same_event_idempotent", "anchor_revision": self.anchor_revision,
                    "source_event_id": declaration["event_id"], "valid_until_ms": self.declaration["valid_until_ms"],
                    "live_actionable": False}
        if self.verify_initial_event is not None and self.verify_initial_event(declaration) is not True:
            return {"accepted": False, "reason": "initial_event_not_verified_by_upstream"}
        self.declaration = {"event": copy.deepcopy(declaration), "vector": vector,
                            "valid_until_ms": declaration["valid_until_ms"]}
        self.anchor_revision = _revision({"event": declaration, "pose_anchor": {k: local_pose.get(k) for k in IDENTITY},
                                          "vector": vector})
        self.was_available = False
        return {"accepted": True, "reason": "explicit_initial_reference_bound",
                "anchor_revision": self.anchor_revision, "source_event_id": declaration["event_id"],
                "valid_until_ms": declaration["valid_until_ms"], "live_actionable": False}

    def observe(self, local_pose: dict[str, Any], route_location: dict[str, Any] | None = None,
                *, now_ms: float | None = None) -> dict[str, Any]:
        stamp = local_pose.get("rgb_timestamp_ms")
        current = stamp if now_ms is None else now_ms
        out = {k: local_pose.get(k) for k in ("source_capture", "run_id", "session_id", "stream_id",
                                                "frame_id", "rgb_frame_id", "depth_frame_id",
                                                "rgb_timestamp_ms", "clock", "coordinate_frame", "reference_epoch")}
        out.update(schema="task-direction.v1", task_status="unknown", task_direction=None,
                   task_coordinate_frame_id=None, direction_source=None, reason="no_task_reference",
                   valid_until_ms=None, anchor_revision=self.anchor_revision,
                   camera_forward_anchor=None, camera_motion_trend_anchor=None,
                   body_forward_anchor=None, body_direction_status="unknown_no_source",
                   evidence_mode=local_pose.get("evidence_mode", "unknown"), live_actionable=False,
                   revoke_previous=True, task_reference_deadline_ms=None,
                   pose_valid_until_ms=local_pose.get("valid_until_ms"), source_event_id=None,
                   task_reference_epoch=None)
        if (not _time(stamp) or not _time(current) or current < stamp or
            (local_pose.get("evidence_mode") == "live" and now_ms is None) or
            local_pose.get("clock") != "timestamp_domain.system_time" or
            local_pose.get("coordinate_frame") != "rgb_optical_x_right_y_down_z_forward" or
            any(not isinstance(local_pose.get(k), str) or not local_pose[k] for k in IDENTITY[:5]) or
            not isinstance(local_pose.get("reference_epoch"), int) or local_pose["reference_epoch"] < 1):
            out["reason"] = "clock_or_time_invalid"
            return out
        observed_identity = tuple(local_pose.get(k) for k in IDENTITY[:4]) + (local_pose["reference_epoch"],)
        source_identity = observed_identity[:-1]
        known_epoch = self.max_epoch_by_source.get(source_identity, 0)
        if local_pose["reference_epoch"] < known_epoch:
            out["reason"] = "reference_epoch_regressed"
            return out
        self.max_epoch_by_source[source_identity] = max(known_epoch, local_pose["reference_epoch"])
        if self.declaration is not None:
            event = self.declaration["event"]
            if any(event.get(k) != local_pose.get(k) for k in IDENTITY[:4]) or event["reference_epoch"] != local_pose["reference_epoch"]:
                self.declaration = None
                out["reason"] = "source_or_epoch_changed_reference_revoked"
        if self.last_observed_identity == observed_identity and self.last_observed_time is not None and stamp <= self.last_observed_time:
            out["reason"] = "stale_or_reordered_pose"
            return out
        self.last_observed_identity, self.last_observed_time = observed_identity, stamp
        pose = (_pose(local_pose.get("T_anchor_camera")) if local_pose.get("tracking") in ("tracking", "initializing") else None)
        if pose is not None and _time(local_pose.get("valid_until_ms")) and current < local_pose["valid_until_ms"]:
            out["camera_forward_anchor"] = pose[:3, 2].tolist()
            identity = tuple(local_pose.get(k) for k in IDENTITY[:4]) + (local_pose.get("reference_epoch"),)
            if local_pose.get("tracking") == "tracking" and self.last_pose is not None and identity == self.last_pose_identity and stamp > self.last_pose_time:
                displacement = pose[:3, 3] - self.last_pose[:3, 3]
                out["camera_motion_trend_anchor"] = _unit(displacement) if np.linalg.norm(displacement) >= 0.01 else None
            self.last_pose, self.last_pose_time, self.last_pose_identity = pose, stamp, identity
        else:
            self.last_pose = self.last_pose_time = self.last_pose_identity = None
        if route_location is not None:
            route_out = self._from_route(out, local_pose, route_location, current)
            if out["reason"] == "source_or_epoch_changed_reference_revoked" and route_out["task_status"] == "unknown":
                route_out["reason"] = out["reason"]
            return route_out
        if self.declaration is None:
            return out
        event = self.declaration["event"]
        out["task_reference_deadline_ms"] = self.declaration["valid_until_ms"]
        out["source_event_id"] = event["event_id"]
        out["task_reference_epoch"] = event["reference_epoch"]
        if any(event.get(k) != local_pose.get(k) for k in IDENTITY[:4]) or event["reference_epoch"] != local_pose.get("reference_epoch"):
            self.declaration = None
            out["reason"] = "source_or_epoch_changed_reference_revoked"
            return out
        if local_pose.get("tracking") not in ("tracking", "initializing") or pose is None:
            out["reason"] = "local_pose_lost_same_epoch"
            return out
        if not _time(local_pose.get("valid_until_ms")):
            out["reason"] = "local_pose_deadline_invalid"
            return out
        deadline = min(self.declaration["valid_until_ms"], local_pose.get("valid_until_ms", -1))
        if not _time(deadline) or current >= deadline:
            out["reason"] = "original_reference_or_pose_expired"
            return out
        out.update(task_status="development_declared" if event["evidence_mode"] == "synthetic_state" else "confirmed_by_upstream_event",
                   task_direction=self.declaration["vector"],
                   task_coordinate_frame_id=f"local:{event['source_capture']}:{event['session_id']}:{event['reference_epoch']}:{self.anchor_revision}",
                   direction_source="explicit_initial_task_reference", reason="same_anchor_reference_valid",
                   valid_until_ms=deadline, revoke_previous=False)
        self.was_available = True
        return out

    def _from_route(self, out: dict[str, Any], local_pose: dict[str, Any],
                    location: dict[str, Any], current: float) -> dict[str, Any]:
        route = self.route
        if route is None:
            out["reason"] = "route_package_missing"
            return out
        for key in ("source_capture", "run_id", "session_id", "stream_id", "frame_id", "rgb_timestamp_ms", "clock"):
            if location.get(key) != local_pose.get(key):
                out["reason"] = "route_location_source_mismatch"
                return out
        if (location.get("route_status") != "localized" or not _time(location.get("valid_until_ms")) or
            current >= location["valid_until_ms"] or location.get("route_id") != route.get("route_id") or
            location.get("route_revision") != route.get("route_revision") or
            location.get("route_anchor_id") != f"{route['route_id']}:{route['route_revision']}:{route.get('source_capture')}:{route.get('record_session_id')}:{route['reference_epoch']}" or
            location.get("coordinate_frame") != "rgb_optical_x_right_y_down_z_forward" or
            location.get("reference_epoch") != route.get("reference_epoch")):
            out["reason"] = "route_location_invalid_or_expired"
            return out
        pose = _pose(location.get("T_route_camera"))
        if pose is None:
            out["reason"] = "route_pose_invalid"
            return out
        points = np.asarray([np.asarray(n["T_route_camera"], float)[:3, 3] for n in route["nodes"]])
        candidates = []
        for index, (a, b) in enumerate(zip(points[:-1], points[1:])):
            edge = b - a
            length = np.linalg.norm(edge)
            if length < 1e-3:
                continue
            foot = a + np.clip(np.dot(pose[:3, 3] - a, edge) / length**2, 0, 1) * edge
            candidates.append((np.linalg.norm(pose[:3, 3] - foot), index, edge / length))
        if not candidates:
            out["reason"] = "route_geometry_degenerate"
            return out
        distance, segment, direction = min(candidates, key=lambda item: item[0])
        if distance > 0.35:
            out["reason"] = "route_position_deviated"
            return out
        verified = route.get("status") == "verified_navigation_route" and route.get("verified_navigation_routes", 0) > 0
        out.update(task_status="confirmed_route_expected" if verified else "development_candidate",
                   task_direction=direction.tolist(),
                   task_coordinate_frame_id=location.get("route_anchor_id"),
                   direction_source="verified_saved_route_tangent" if verified else "development_saved_route_tangent",
                   reason="route_tangent_from_current_location", valid_until_ms=location["valid_until_ms"],
                   route_id=route["route_id"], route_revision=route["route_revision"],
                   route_segment_index=segment, revoke_previous=False,
                   task_reference_epoch=route["reference_epoch"],
                   task_reference_deadline_ms=location["valid_until_ms"],
                   pose_valid_until_ms=local_pose.get("valid_until_ms"))
        return out

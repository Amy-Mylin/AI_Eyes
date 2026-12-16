"""离线 RGB-D 局部位姿和开发路线复用。坐标均为 RGB 光学系：x 右、y 下、z 前。"""
from __future__ import annotations

import json
import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SYSTEM_TIME_DOMAIN = "timestamp_domain.system_time"
GLOBAL_TIME_DOMAIN = "timestamp_domain.global_time"


def _matrix_pose(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(rvec)
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = tvec.reshape(3)
    return out


def _pose_list(pose: np.ndarray | None) -> list[list[float]] | None:
    return None if pose is None else np.round(pose, 7).tolist()


def _finite_number(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError, OverflowError):
        return False


def _rigid(value: Any) -> bool:
    try:
        t = np.asarray(value, float)
        return (t.shape == (4, 4) and np.all(np.isfinite(t)) and
                np.allclose(t[3], [0, 0, 0, 1], atol=1e-4) and
                np.linalg.norm(t[:3, :3].T @ t[:3, :3] - np.eye(3)) < 0.03 and
                abs(np.linalg.det(t[:3, :3]) - 1) < 0.02)
    except (TypeError, ValueError):
        return False


def _calibration_key(calibration: dict[str, Any]) -> str:
    return json.dumps({**{k: calibration[k] for k in ("depth", "color", "depth_to_color", "depth_scale_m")},
                       "depth_geometry": calibration.get("depth_geometry", "raw_depth_optical")},
                      sort_keys=True, allow_nan=False)


def _route_revision(route: dict[str, Any]) -> str:
    payload = {k: v for k, v in route.items() if k != "route_revision"}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _route_anchor_id(route: dict[str, Any]) -> str:
    return f"{route['route_id']}:{route['route_revision']}:{route.get('source_capture')}:{route.get('record_session_id')}:{route['reference_epoch']}"


@dataclass
class Frame:
    source_capture: str
    run_id: str
    session_id: str
    stream_id: str
    frame_id: str
    rgb_frame_id: int
    depth_frame_id: int
    rgb_timestamp_ms: float
    depth_timestamp_ms: float
    clock: str
    depth_clock: str
    rgb: np.ndarray
    depth: np.ndarray
    calibration: dict[str, Any]
    depth_coordinate_frame: str = "raw_depth_optical"


def load_capture_frame(capture_dir: str | Path, index: int, run_id: str = "offline-replay",
                       session_id: str = "replay-1") -> Frame:
    folder = Path(capture_dir)
    meta = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
    sample = meta["samples"][index]
    frame_id = sample["id"]
    rgb = cv2.imread(str(folder / "rgb" / f"{frame_id}.png"), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(folder / "depth" / f"{frame_id}.png"), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        raise FileNotFoundError(frame_id)
    return Frame(folder.name, run_id, session_id, "d435i-rgbd", frame_id,
                 sample["rgb_frame"], sample["depth_frame"],
                 sample["rgb_timestamp_ms"], sample["depth_timestamp_ms"],
                 sample["rgb_clock"], sample["depth_clock"], rgb, depth, meta)


def _calibration(frame: Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    c = frame.calibration
    ci, di = c["color"], c["depth"]
    if frame.depth_coordinate_frame not in ("raw_depth_optical", "color_aligned") or c.get("depth_geometry", "raw_depth_optical") != frame.depth_coordinate_frame:
        raise ValueError("depth_geometry_mismatch")
    if (not isinstance(frame.rgb, np.ndarray) or frame.rgb.dtype != np.uint8 or frame.rgb.ndim != 3 or frame.rgb.shape[2] != 3 or
            not isinstance(frame.depth, np.ndarray) or frame.depth.dtype != np.uint16 or frame.depth.ndim != 2):
        raise ValueError("invalid_rgb_depth_dtype_or_shape")
    if frame.rgb.shape[:2] != (ci["height"], ci["width"]) or frame.depth.shape != (di["height"], di["width"]):
        raise ValueError("calibration_dimensions_mismatch")
    if ci["model"] not in ("distortion.inverse_brown_conrady", "distortion.none") or di["model"] not in ("distortion.brown_conrady", "distortion.none"):
        raise ValueError("unsupported_distortion_model")
    # 本批次畸变系数为零。非零畸变须实现相应 SDK 模型，不能近似当针孔。
    if np.any(np.asarray(ci["coeffs"]) != 0) or np.any(np.asarray(di["coeffs"]) != 0):
        raise ValueError("nonzero_distortion_requires_sdk_projection")
    kd = np.array([[di["fx"], 0, di["ppx"]], [0, di["fy"], di["ppy"]], [0, 0, 1]], float)
    kc = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1]], float)
    # librealsense 的九元 rotation 为列主序；T_color_depth 把深度点变换到彩色相机。
    ext = c["depth_to_color"]
    r = np.asarray(ext["rotation"], float).reshape(3, 3, order="F")
    t = np.asarray(ext["translation"], float)
    if frame.depth_coordinate_frame == "color_aligned" and (np.linalg.norm(r - np.eye(3)) > 1e-6 or np.linalg.norm(t) > 1e-6):
        raise ValueError("aligned_depth_requires_identity_mapping")
    if not all(np.all(np.isfinite(a)) for a in (kd, kc, r, t)) or not np.isfinite(c["depth_scale_m"]):
        raise ValueError("nonfinite_calibration")
    if min(kd[0, 0], kd[1, 1], kc[0, 0], kc[1, 1]) <= 0 or abs(np.linalg.det(r) - 1) > 0.01 or np.linalg.norm(r.T @ r - np.eye(3)) > 0.02 or not 0 < c["depth_scale_m"] < 0.02:
        raise ValueError("invalid_extrinsics_or_scale")
    return kd, kc, r, t, c["depth_scale_m"]


def color_depth_map(frame: Frame) -> np.ndarray:
    """投影原始深度至彩色图，冲突像素保留最近表面；无值为零。"""
    kd, kc, r, t, scale = _calibration(frame)
    z = frame.depth.astype(np.float32) * scale
    valid = (z >= 0.2) & (z <= 8.0)
    yy, xx = np.nonzero(valid)
    zz = z[yy, xx]
    xyz = np.stack(((xx - kd[0, 2]) * zz / kd[0, 0], (yy - kd[1, 2]) * zz / kd[1, 1], zz), axis=1)
    xyz_c = xyz @ r.T + t
    good = xyz_c[:, 2] > 0
    xyz_c = xyz_c[good]
    uv = np.rint(xyz_c[:, :2] * np.array([kc[0, 0], kc[1, 1]]) / xyz_c[:, 2:3] + np.array([kc[0, 2], kc[1, 2]])).astype(int)
    h, w = frame.rgb.shape[:2]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    values = np.full(h * w, np.inf, np.float32)
    np.minimum.at(values, uv[inside, 1] * w + uv[inside, 0], xyz_c[inside, 2])
    values[~np.isfinite(values)] = 0
    return values.reshape(h, w)


class VisualMap:
    def __init__(self, max_features: int = 1600):
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def project_depth(self, frame: Frame) -> np.ndarray:
        return color_depth_map(frame)

    def features(self, frame: Frame) -> dict[str, Any]:
        if np.count_nonzero(frame.depth) < 0.05 * frame.depth.size:
            raise ValueError("depth_coverage_insufficient")
        depth = self.project_depth(frame)
        # 投影是离散点，像素取整会留下空洞；仅用两像素内最近深度补齐特征采样。
        nearby = cv2.erode(np.where(depth > 0, depth, np.inf), np.ones((5, 5), np.uint8))
        depth = np.where(depth > 0, depth, np.where(np.isfinite(nearby), nearby, 0)).astype(np.float32)
        keypoints, descriptors = self.orb.detectAndCompute(cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2GRAY), None)
        uv = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
        ij = np.rint(uv).astype(int)
        z = depth[np.clip(ij[:, 1], 0, depth.shape[0] - 1), np.clip(ij[:, 0], 0, depth.shape[1] - 1)]
        return {"uv": uv, "des": descriptors, "z": z}

    def estimate(self, reference: dict[str, Any], query: dict[str, Any], calibration: dict[str, Any]) -> tuple[np.ndarray | None, dict[str, Any]]:
        if reference["des"] is None or query["des"] is None or len(reference["des"]) < 20 or len(query["des"]) < 20:
            return None, {"reason": "insufficient_features", "matches": 0}
        pairs = self.matcher.knnMatch(reference["des"], query["des"], k=2)
        reverse = self.matcher.knnMatch(query["des"], reference["des"], k=2)
        reverse_best = {m.queryIdx: m.trainIdx for m, n in reverse if m.distance < 0.72 * n.distance}
        matches = [m for m, n in pairs if m.distance < 0.72 * n.distance and reverse_best.get(m.trainIdx) == m.queryIdx]
        if len(matches) < 18:
            return None, {"reason": "too_few_matches", "matches": len(matches)}
        ref_uv = reference["uv"][[m.queryIdx for m in matches]]
        q_uv = query["uv"][[m.trainIdx for m in matches]]
        z = reference["z"][[m.queryIdx for m in matches]]
        z_query = query["z"][[m.trainIdx for m in matches]]
        good = (z >= 0.2) & (z <= 8)
        ref_uv, q_uv, z, z_query = ref_uv[good], q_uv[good], z[good], z_query[good]
        if len(z) < 16:
            return None, {"reason": "too_few_depth_matches", "matches": len(matches), "depth_matches": len(z)}
        original_depth_matches = len(z)
        flow = np.linalg.norm(q_uv - ref_uv, axis=1)
        low_flow = flow <= 0.75
        depth_agrees = (z_query > 0.2) & (np.abs(z_query - z) < 0.08)
        consistent = low_flow & depth_agrees
        flow_fraction = float(np.mean(consistent))
        spread_consistent = np.ptp(ref_uv[consistent], axis=0) if np.sum(consistent) >= 2 else np.zeros(2)
        depth_span = (float(np.percentile(z[consistent], 90) - np.percentile(z[consistent], 10))
                      if np.sum(consistent) >= 10 else 0.0)
        # 全图多区域、不同深度的低光流特征形成备选模型；不使用固定场景手工ROI。
        use_consistent = (len(z) >= 100 and np.sum(consistent) >= 80 and flow_fraction >= 0.7 and
                          spread_consistent[0] >= 250 and spread_consistent[1] >= 120 and depth_span >= 0.2)
        if use_consistent:
            ref_uv, q_uv, z, z_query = ref_uv[consistent], q_uv[consistent], z[consistent], z_query[consistent]
        ci = calibration["color"]
        k = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1]], float)
        xyz = np.stack(((ref_uv[:, 0] - ci["ppx"]) * z / ci["fx"],
                        (ref_uv[:, 1] - ci["ppy"]) * z / ci["fy"], z), axis=1).astype(np.float32)
        ok, rv, tv, inliers = cv2.solvePnPRansac(xyz, q_uv, k, None, iterationsCount=300,
                                                    reprojectionError=2.5, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < 12:
            return None, {"reason": "pnp_failed", "matches": len(matches), "depth_matches": len(z)}
        ids = inliers.reshape(-1)
        cv2.solvePnPRefineLM(xyz[ids], q_uv[ids], k, None, rv, tv)
        projected, _ = cv2.projectPoints(xyz[ids], rv, tv, k, None)
        errors = np.linalg.norm(projected.reshape(-1, 2) - q_uv[ids], axis=1)
        ratio = len(ids) / len(z)
        spread = np.ptp(q_uv[ids], axis=0)
        quality = {"matches": len(matches), "depth_matches": len(z), "inliers": len(ids),
                   "inlier_ratio": round(ratio, 3), "reprojection_median_px": round(float(np.median(errors)), 3),
                   "inlier_span_px": np.round(spread, 1).tolist(),
                   "motion_consensus": "distributed_low_flow_depth_consistent" if use_consistent else "general_pnp",
                   "pre_consensus_depth_matches": original_depth_matches,
                   "low_flow_depth_consistent_fraction": round(flow_fraction, 3)}
        query_xyz = (_matrix_pose(rv, tv)[:3, :3] @ xyz[ids].T).T + tv.reshape(1, 3)
        depth_ok = z_query[ids] > 0
        if np.sum(depth_ok) >= 12:
            depth_residual = float(np.median(np.abs(query_xyz[depth_ok, 2] - z_query[ids][depth_ok])))
            quality["depth_residual_median_m"] = round(depth_residual, 3)
            if depth_residual > 0.3:
                return None, {"reason": "query_depth_inconsistent", **quality}
        if ratio < 0.35 or np.median(errors) > 1.8 or min(spread) < 35:
            return None, {"reason": "weak_geometry", **quality}
        t = _matrix_pose(rv, tv)  # T_query_reference：参考相机坐标到查询相机坐标。
        shift = float(np.linalg.norm(t[:3, 3]))
        angle = float(np.linalg.norm(rv))
        quality.update(translation_m=round(shift, 4), rotation_deg=round(math.degrees(angle), 2))
        if shift > 1.5 or angle > math.radians(65):
            return None, {"reason": "implausible_jump", **quality}
        return t, {"reason": "ok", **quality}


class LocalTracker:
    def __init__(self, visual: VisualMap | None = None, mode: str = "offline_replay",
                 allow_live_global_time: bool = False):
        if mode not in ("offline_replay", "live"):
            raise ValueError("invalid_mode")
        self.mode = mode
        self.allow_live_global_time = allow_live_global_time is True
        self.visual = visual or VisualMap()
        self.epoch = 0
        self.anchor = None
        self.previous = None
        self.t_anchor_previous = None
        self.last_timestamp = None
        self.last_depth_timestamp = None
        self.last_clock = None
        self.source = None
        self.lost_count = 0
        self.calibration_key = None
        self.last_common = None
        self.last_frame_numbers = None

    def update(self, frame: Frame, now_ms: float | None = None) -> dict[str, Any]:
        common = {**_source(frame), "evidence_mode": self.mode, "live_actionable": False}
        if self.mode == "live" and (not _finite_number(now_ms) or not _finite_number(frame.rgb_timestamp_ms) or now_ms < frame.rgb_timestamp_ms - 50 or now_ms >= frame.rgb_timestamp_ms + 700):
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": "live_frame_expired_or_clock_invalid", "revoke_previous": True}
        old_epoch = self.epoch
        source_key = (frame.source_capture, frame.run_id, frame.session_id, frame.stream_id)
        if not all(isinstance(x, str) and x for x in (*source_key, frame.frame_id)):
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": "invalid_source_identity", "revoke_previous": True}
        if self.source is not None and self.source != source_key:
            self.reset()
        self.source = source_key
        if not _finite_number(frame.rgb_timestamp_ms) or not _finite_number(frame.depth_timestamp_ms):
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": "rgb_depth_pair_invalid", "revoke_previous": True}
        allowed_clock = (frame.clock == SYSTEM_TIME_DOMAIN or
                         (frame.clock == GLOBAL_TIME_DOMAIN and
                          (self.mode == "offline_replay" or
                           self.mode == "live" and self.allow_live_global_time)))
        if not allowed_clock or frame.depth_clock != frame.clock:
            if self.last_clock is not None:
                self.reset()
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": "rgb_depth_pair_invalid", "revoke_previous": True}
        domain_changed = self.last_clock is not None and frame.clock != self.last_clock
        if domain_changed:
            self.reset()
            self.source = source_key
        if (self.last_timestamp is not None and frame.rgb_timestamp_ms <= self.last_timestamp or
                self.last_depth_timestamp is not None and frame.depth_timestamp_ms <= self.last_depth_timestamp):
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": "stale_or_reordered_frame", "revoke_previous": True}
        if (not isinstance(frame.rgb_frame_id, int) or not isinstance(frame.depth_frame_id, int) or
            (self.last_frame_numbers is not None and
             (frame.rgb_frame_id <= self.last_frame_numbers[0] or frame.depth_frame_id <= self.last_frame_numbers[1]))):
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": "frame_number_reordered", "revoke_previous": True}
        if (not np.isfinite(frame.rgb_timestamp_ms) or not np.isfinite(frame.depth_timestamp_ms)
                or abs(frame.depth_timestamp_ms - frame.rgb_timestamp_ms) > 35):
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": "rgb_depth_pair_invalid", "revoke_previous": True}
        try:
            key = _calibration_key(frame.calibration)
            feat = self.visual.features(frame)
        except (ValueError, KeyError, TypeError, cv2.error) as exc:
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": f"invalid_calibration:{exc}", "revoke_previous": True}
        changed_calibration = self.calibration_key is not None and key != self.calibration_key
        if changed_calibration:
            self.reset()
            self.source = source_key
        self.calibration_key = key
        self.last_common = common
        self.last_timestamp = frame.rgb_timestamp_ms
        self.last_depth_timestamp = frame.depth_timestamp_ms
        self.last_clock = frame.clock
        self.last_frame_numbers = (frame.rgb_frame_id, frame.depth_frame_id)
        if self.anchor is None:
            if self.epoch == 0:
                self.epoch = 1
            self.anchor = self.previous = feat
            self.t_anchor_previous = np.eye(4)
            return {**common, "reference_epoch": self.epoch, "tracking": "initializing", "reason": "calibration_changed_new_anchor" if changed_calibration else "clock_domain_changed_new_anchor" if domain_changed else "anchor_only_no_motion_evidence", "T_anchor_camera": _pose_list(np.eye(4)), "quality": None, "valid_until_ms": frame.rgb_timestamp_ms + 700,
                    "revoke_previous": old_epoch > 0 and self.epoch != old_epoch, "previous_epoch": old_epoch if self.epoch != old_epoch else None}
        try:
            t_query_prev, quality = self.visual.estimate(self.previous, feat, frame.calibration)
        except (cv2.error, ValueError, TypeError) as exc:
            t_query_prev, quality = None, {"reason": f"pose_estimation_error:{exc}"}
        incremental_pose = self.t_anchor_previous @ np.linalg.inv(t_query_prev) if t_query_prev is not None else None
        try:
            t_query_anchor, anchor_quality = self.visual.estimate(self.anchor, feat, frame.calibration)
        except (cv2.error, ValueError, TypeError) as exc:
            t_query_anchor, anchor_quality = None, {"reason": f"anchor_estimation_error:{exc}"}
        direct_pose = np.linalg.inv(t_query_anchor) if t_query_anchor is not None and anchor_quality.get("inliers", 0) >= 40 else None
        conflicting_hypotheses = False
        if direct_pose is not None and incremental_pose is not None:
            disagreement = float(np.linalg.norm(direct_pose[:3, 3] - incremental_pose[:3, 3]))
            rotation_delta = direct_pose[:3, :3].T @ incremental_pose[:3, :3]
            disagreement_deg = math.degrees(math.acos(float(np.clip((np.trace(rotation_delta) - 1) / 2, -1, 1))))
            if disagreement > 0.15 or disagreement_deg > 15:
                conflicting_hypotheses = True
                quality = {"reason": "conflicting_pose_hypotheses", "increment_quality": quality,
                           "direct_anchor_quality": anchor_quality,
                           "direct_anchor_translation_disagreement_m": round(disagreement, 4),
                           "direct_anchor_rotation_disagreement_deg": round(disagreement_deg, 2)}
        t_anchor_camera = None if conflicting_hypotheses else (direct_pose if direct_pose is not None else incremental_pose)
        if t_anchor_camera is None:
            # 无可信增量时不延长旧位姿；下一张可尝试与最近可信帧重建联系。
            self.lost_count += 1
            if self.lost_count >= 4:
                self.reset()
                self.last_timestamp = frame.rgb_timestamp_ms
            return {**common, "reference_epoch": self.epoch, "tracking": "lost", "reason": quality["reason"], "quality": quality, "revoke_previous": True,
                    "previous_epoch": old_epoch if self.epoch != old_epoch else None}
        if direct_pose is not None:
            quality = {**anchor_quality, "pose_basis": "direct_same_epoch_anchor",
                       "increment_quality": quality}
        else:
            quality = {**quality, "pose_basis": "causal_previous_frame"}
        self.previous, self.t_anchor_previous = feat, t_anchor_camera
        self.lost_count = 0
        return {**common, "reference_epoch": self.epoch, "tracking": "tracking", "reason": "ok", "quality": quality,
                "T_anchor_camera": _pose_list(t_anchor_camera), "camera_forward_anchor": t_anchor_camera[:3, 2].tolist(),
                "valid_until_ms": frame.rgb_timestamp_ms + 700}

    def reset(self) -> dict[str, Any]:
        common = self.last_common or {"source_capture": None, "run_id": None, "session_id": None,
                                      "stream_id": None, "frame_id": None, "rgb_timestamp_ms": None,
                                      "depth_timestamp_ms": None, "clock": None, "depth_clock": None,
                                      "evidence_mode": self.mode, "live_actionable": False}
        old_epoch = self.epoch
        self.epoch += 1
        self.anchor = self.previous = self.t_anchor_previous = self.last_timestamp = None
        self.last_depth_timestamp = None
        self.last_clock = None
        self.source = None
        self.lost_count = 0
        self.calibration_key = None
        self.last_common = None
        self.last_frame_numbers = None
        return {**common, "reference_epoch": self.epoch, "previous_epoch": old_epoch,
                "tracking": "lost", "reason": "manual_or_source_reset", "revoke_previous": True,
                "T_anchor_camera": None, "camera_forward_anchor": None, "quality": None,
                "valid_until_ms": None}

    def invalidate(self, now_ms: float, clock: str = "timestamp_domain.system_time") -> dict[str, Any] | None:
        """调用方在没有新帧时用同时间域时钟检查旧位姿；不刷新观测时间。"""
        expected_clock = self.last_clock or SYSTEM_TIME_DOMAIN
        if clock != expected_clock or not _finite_number(now_ms) or (self.last_timestamp is not None and now_ms < self.last_timestamp):
            event = self.reset()
            event["reason"] = "invalid_invalidation_clock"
            return event
        if self.last_timestamp is None:
            return None
        if now_ms - self.last_timestamp >= 700:
            event = self.reset()
            event["reason"] = "pose_expired_no_new_frame"
            return event
        return None


def _source(frame: Frame) -> dict[str, Any]:
    return {"source_capture": frame.source_capture, "run_id": frame.run_id, "session_id": frame.session_id,
            "stream_id": frame.stream_id, "frame_id": frame.frame_id, "rgb_frame_id": frame.rgb_frame_id,
            "depth_frame_id": frame.depth_frame_id, "rgb_timestamp_ms": frame.rgb_timestamp_ms,
            "depth_timestamp_ms": frame.depth_timestamp_ms, "clock": frame.clock, "depth_clock": frame.depth_clock,
            "depth_coordinate_frame": frame.depth_coordinate_frame,
            "depth_to_color_mapping": "already_color_aligned_identity" if frame.depth_coordinate_frame == "color_aligned" else "sdk_raw_depth_to_color_extrinsic",
            "coordinate_frame": "rgb_optical_x_right_y_down_z_forward",
            "T_convention": "T_anchor_camera maps camera to current local anchor; T_query_reference maps reference to query",
            "camera_forward_anchor": None, "body_forward_anchor": None, "task_forward_anchor": None,
            "quality": None, "T_anchor_camera": None, "valid_until_ms": None,
            "revoke_previous": False, "previous_epoch": None}


class RouteRecorder:
    """只接受同一局部参考 epoch 的可信帧，保存开发路线参考特征。"""
    def __init__(self, route_id: str, visual: VisualMap | None = None):
        self.route_id = route_id
        self.visual = visual or VisualMap()
        self.nodes: list[dict[str, Any]] = []
        self.epoch = None
        self.source = None
        self.calibration_key = None

    def add(self, frame: Frame, local_pose: dict[str, Any]) -> None:
        if local_pose.get("tracking") != "tracking" or local_pose.get("frame_id") != frame.frame_id:
            raise ValueError("route_reference_requires_tracked_same_frame")
        for field in ("source_capture", "run_id", "session_id", "stream_id", "rgb_frame_id", "depth_frame_id",
                      "rgb_timestamp_ms", "depth_timestamp_ms", "clock", "depth_clock"):
            if local_pose.get(field) != getattr(frame, field):
                raise ValueError(f"route_reference_provenance_mismatch:{field}")
        if (not _rigid(local_pose.get("T_anchor_camera")) or not _finite_number(local_pose.get("valid_until_ms")) or
                local_pose["valid_until_ms"] < frame.rgb_timestamp_ms or local_pose.get("reference_epoch", 0) < 1 or
                local_pose.get("coordinate_frame") != "rgb_optical_x_right_y_down_z_forward"):
            raise ValueError("route_reference_invalid_pose_or_epoch")
        _calibration(frame)
        key = _calibration_key(frame.calibration)
        if self.calibration_key is None:
            self.calibration_key = key
        elif key != self.calibration_key:
            raise ValueError("route_reference_mixed_calibration")
        source = (frame.source_capture, frame.run_id, frame.session_id, frame.stream_id)
        if self.epoch is None:
            self.epoch, self.source = local_pose["reference_epoch"], source
        if self.epoch != local_pose["reference_epoch"] or self.source != source:
            raise ValueError("mixed_reference_epoch_or_source")
        if self.nodes and frame.rgb_timestamp_ms <= self.nodes[-1]["rgb_timestamp_ms"]:
            raise ValueError("route_reference_not_monotonic")
        feature = self.visual.features(frame)
        self.nodes.append({"frame_id": frame.frame_id, "rgb_frame_id": frame.rgb_frame_id,
                           "depth_frame_id": frame.depth_frame_id, "rgb_timestamp_ms": frame.rgb_timestamp_ms,
                           "T_route_camera": local_pose["T_anchor_camera"],
                           "uv": feature["uv"].tolist(),
                           "des": feature["des"].tolist() if feature["des"] is not None else [],
                           "z": feature["z"].tolist()})

    def package(self, calibration: dict[str, Any]) -> dict[str, Any]:
        if _calibration_key(calibration) != self.calibration_key:
            raise ValueError("route_package_calibration_mismatch")
        if len(self.nodes) < 2:
            raise ValueError("route_requires_two_reference_frames")
        points = np.array([np.asarray(n["T_route_camera"])[:3, 3] for n in self.nodes])
        length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
        if length < 0.04:
            raise ValueError("route_motion_too_small")
        package = {"schema_version": 1, "route_id": self.route_id, "status": "development_recorded",
                "verified_navigation_routes": 0, "source_capture": self.source[0], "record_run_id": self.source[1],
                "record_session_id": self.source[2], "stream_id": self.source[3],
                "reference_epoch": self.epoch, "coordinate_frame": "rgb_optical_x_right_y_down_z_forward",
                "T_convention": "T_route_camera maps camera to recorded local anchor",
                "calibration": {**{k: calibration[k] for k in ("depth", "color", "depth_to_color", "depth_scale_m")},
                                "depth_geometry": calibration.get("depth_geometry", "raw_depth_optical")},
                "camera_path_length_m": round(length, 4), "body_path_verified": False,
                "nodes": self.nodes}
        package["route_revision"] = _route_revision(package)
        return package


def save_route_atomic(path: str | Path, route: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(route, file, ensure_ascii=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_route(path: str | Path) -> dict[str, Any]:
    try:
        route = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"damaged_route_package:{exc}") from exc
    if route.get("schema_version") != 1 or route.get("status") != "development_recorded" or route.get("verified_navigation_routes") != 0:
        raise ValueError("unsupported_or_unverified_route_package")
    if len(route.get("nodes", [])) < 2:
        raise ValueError("route_nodes_missing")
    try:
        if route.get("route_revision") != _route_revision(route):
            raise ValueError("route_revision_mismatch")
        if not isinstance(route.get("route_id"), str) or not route["route_id"] or not isinstance(route.get("reference_epoch"), int) or route["reference_epoch"] < 1:
            raise ValueError("route_identity_invalid")
        _calibration_key(route["calibration"])
        color, depth = route["calibration"]["color"], route["calibration"]["depth"]
        if any(not isinstance(item["width"], int) or not isinstance(item["height"], int) or not 0 < item["width"] <= 8192 or not 0 < item["height"] <= 8192 for item in (color, depth)):
            raise ValueError("route_calibration_dimensions_invalid")
        calibration_probe = Frame("", "", "", "", "", 0, 0, 0, 0, "", "",
                                  np.empty((color["height"], color["width"], 3), np.uint8),
                                  np.empty((depth["height"], depth["width"]), np.uint16), route["calibration"],
                                  route["calibration"].get("depth_geometry", "raw_depth_optical"))
        _calibration(calibration_probe)
        if route.get("coordinate_frame") != "rgb_optical_x_right_y_down_z_forward":
            raise ValueError("route_coordinate_invalid")
        previous_time = -float("inf")
        seen = set()
        for node in route["nodes"]:
            if not _rigid(node.get("T_route_camera")):
                raise ValueError("route_node_pose_invalid")
            uv = np.asarray(node["uv"], float)
            des = np.asarray(node["des"])
            z = np.asarray(node["z"], float)
            if (uv.ndim != 2 or uv.shape[1] != 2 or z.shape != (len(uv),) or
                des.shape != (len(uv), 32) or not np.all(np.isfinite(uv)) or not np.all(np.isfinite(z)) or
                np.any(z < 0) or np.any(des < 0) or np.any(des > 255) or not np.issubdtype(des.dtype, np.integer)):
                raise ValueError("route_node_features_invalid")
            stamp = node["rgb_timestamp_ms"]
            if not _finite_number(stamp) or stamp <= previous_time or node["frame_id"] in seen:
                raise ValueError("route_node_order_invalid")
            previous_time = stamp
            seen.add(node["frame_id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"damaged_route_package:{exc}") from exc
    return route


class RouteNavigator:
    """路线重定位和行进状态。身体方向由外部独立提供，绝不由相机姿态推断。"""
    def __init__(self, route: dict[str, Any], visual: VisualMap | None = None, mode: str = "offline_replay"):
        if mode not in ("offline_replay", "live"):
            raise ValueError("invalid_mode")
        self.mode = mode
        self.route = route
        if "route_revision" not in self.route:
            self.route["route_revision"] = _route_revision(route)
        self.anchor_id = _route_anchor_id(self.route)
        self.visual = visual or VisualMap()
        self.features = [{"uv": np.asarray(n["uv"], np.float32),
                          "des": np.asarray(n["des"], np.uint8) if n["des"] else None,
                          "z": np.asarray(n["z"], np.float32)} for n in route["nodes"]]
        self.state = "awaiting_start"
        self.last_time = None
        self.session = None
        self.segment = 0
        self.last_route_pose = None
        self.started = False
        self.last_localize_identity = None
        self.last_localize_time = None
        self.last_localize_numbers = None
        self.last_action_deadline = None

    def _projection(self, location):
        position = np.asarray(location["T_route_camera"], float)[:3, 3]
        points = [np.asarray(n["T_route_camera"], float)[:3, 3] for n in self.route["nodes"]]
        candidates = []
        for index, (a, b) in enumerate(zip(points[:-1], points[1:])):
            edge = b - a
            length2 = float(np.dot(edge, edge))
            if length2 < 1e-6:
                continue
            fraction = float(np.clip(np.dot(position - a, edge) / length2, 0, 1))
            foot = a + fraction * edge
            candidates.append((float(np.linalg.norm(position - foot)), index, fraction,
                               foot, edge / math.sqrt(length2)))
        return min(candidates, key=lambda item: item[0]) if candidates else None

    def reconnect_request(self, location: dict[str, Any]) -> dict[str, Any] | None:
        """无副作用预览，供空间检查同帧答复；预览本身不允许行动。"""
        if (location.get("route_status") != "localized" or not _rigid(location.get("T_route_camera"))
                or location.get("route_id") != self.route["route_id"]
                or location.get("route_revision") != self.route["route_revision"]
                or location.get("route_anchor_id") != self.anchor_id
                or location.get("reference_epoch") != self.route["reference_epoch"]
                or location.get("coordinate_frame") != "rgb_optical_x_right_y_down_z_forward"
                or location.get("clock") != "timestamp_domain.system_time"
                or not _finite_number(location.get("rgb_timestamp_ms"))
                or any(not isinstance(location.get(key), str) or not location[key]
                       for key in ("source_capture", "run_id", "session_id", "stream_id", "frame_id"))):
            return None
        projected = self._projection(location)
        if projected is None or projected[0] <= 0.35:
            return None
        _, segment, _, target, _ = projected
        if not self.started or segment > self.segment + 1 or segment + 1 < self.segment:
            return None
        position = np.asarray(location["T_route_camera"], float)[:3, 3]
        connection = target - position
        connection /= np.linalg.norm(connection)
        request = {"target_segment_index": segment,
                   "from_route_position": position.tolist(), "target_route_position": target.tolist(),
                   "suggested_connection_direction": connection.tolist(),
                   "valid_until_ms": location.get("valid_until_ms"),
                   "reference_epoch": self.route["reference_epoch"],
                   "route_id": self.route["route_id"], "route_revision": self.route["route_revision"],
                   "route_anchor_id": self.anchor_id,
                   **{key: location[key] for key in ("source_capture", "run_id", "session_id", "stream_id",
                                                    "frame_id", "clock", "rgb_timestamp_ms")}}
        # 每帧与几何共同确定请求，旧请求即便改成新帧回执也不能复用。
        request["request_id"] = "reconnect:" + hashlib.sha256(json.dumps(
            request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        return request

    def localize(self, frame: Frame, now_ms: float | None = None) -> dict[str, Any]:
        source = {**_source(frame), "evidence_mode": self.mode, "live_actionable": False}
        def lost(reason, **more):
            return {**source, "route_status": "lost", "reason": reason, "reference_epoch": self.route["reference_epoch"],
                    "route_reference_epoch": self.route["reference_epoch"], "T_route_camera": None,
                    "route_id": self.route["route_id"], "route_revision": self.route["route_revision"],
                    "route_anchor_id": self.anchor_id,
                    "valid_until_ms": None, "revoke_previous": True, **more}
        if not _finite_number(frame.rgb_timestamp_ms) or not _finite_number(frame.depth_timestamp_ms):
            return lost("rgb_depth_pair_invalid")
        if self.mode == "live" and (not _finite_number(now_ms) or now_ms < frame.rgb_timestamp_ms - 50 or now_ms >= frame.rgb_timestamp_ms + 700):
            return lost("live_frame_expired_or_clock_invalid")
        if frame.clock != "timestamp_domain.system_time" or frame.depth_clock != frame.clock or abs(frame.depth_timestamp_ms - frame.rgb_timestamp_ms) > 35:
            return lost("rgb_depth_pair_invalid")
        identity = (frame.source_capture, frame.run_id, frame.session_id, frame.stream_id)
        if not all(isinstance(x, str) and x for x in (*identity, frame.frame_id)) or not isinstance(frame.rgb_frame_id, int) or not isinstance(frame.depth_frame_id, int):
            return lost("invalid_source_identity")
        if identity == self.last_localize_identity and self.last_localize_time is not None and frame.rgb_timestamp_ms <= self.last_localize_time:
            return lost("stale_or_reordered_query")
        if identity == self.last_localize_identity and self.last_localize_numbers is not None and (frame.rgb_frame_id <= self.last_localize_numbers[0] or frame.depth_frame_id <= self.last_localize_numbers[1]):
            return lost("frame_number_reordered")
        if frame.source_capture == self.route["source_capture"] and frame.frame_id in {n["frame_id"] for n in self.route["nodes"]}:
            return lost("reference_frame_not_query")
        try:
            _calibration(frame)
            if _calibration_key(frame.calibration) != _calibration_key(self.route["calibration"]):
                return lost("calibration_mismatch")
            query = self.visual.features(frame)
        except (KeyError, TypeError, ValueError, cv2.error) as exc:
            return lost(f"invalid_query_input:{exc}")
        self.last_localize_identity, self.last_localize_time = identity, frame.rgb_timestamp_ms
        self.last_localize_numbers = (frame.rgb_frame_id, frame.depth_frame_id)
        candidates = []
        for node, feat in zip(self.route["nodes"], self.features):
            try:
                t_query_ref, quality = self.visual.estimate(feat, query, frame.calibration)
            except (cv2.error, ValueError, TypeError):
                continue
            if t_query_ref is not None:
                pose = np.asarray(node["T_route_camera"]) @ np.linalg.inv(t_query_ref)
                candidates.append((pose, quality, node["frame_id"]))
        if not candidates:
            return lost("no_qualified_reference")
        candidates.sort(key=lambda x: (-x[1]["inliers"], x[1]["reprojection_median_px"]))
        best = candidates[0]
        # 多个强参考若给出互相矛盾的位置，宁可拒绝。单参考则标出证据较弱。
        strong = [c for c in candidates[1:] if c[1]["inliers"] >= 0.7 * best[1]["inliers"]]
        if any(np.linalg.norm(c[0][:3, 3] - best[0][:3, 3]) > 0.35 or
               math.degrees(math.acos(np.clip((np.trace(c[0][:3, :3].T @ best[0][:3, :3]) - 1) / 2, -1, 1))) > 20 for c in strong):
            return lost("ambiguous_reference_geometry", candidate_count=len(candidates))
        return {**source, "route_status": "localized", "reason": "ok", "reference_epoch": self.route["reference_epoch"],
                "route_reference_epoch": self.route["reference_epoch"],
                "route_id": self.route["route_id"], "route_revision": self.route["route_revision"],
                "route_anchor_id": self.anchor_id,
                "reference_frame_id": best[2], "candidate_count": len(candidates), "quality": best[1],
                "T_route_camera": _pose_list(best[0]), "valid_until_ms": frame.rgb_timestamp_ms + 700}

    def step(self, location: dict[str, Any], body_forward_route: list[float] | None = None,
             body_evidence: dict[str, Any] | None = None, spatial: dict[str, Any] | None = None,
             now_ms: float | None = None) -> dict[str, Any]:
        """空间证据须同来源、同帧、同路线epoch；回接还须逐请求匹配路径几何。"""
        frame_id, timestamp = location.get("frame_id"), location.get("rgb_timestamp_ms")
        self.last_action_deadline = None
        base = {"route_id": self.route["route_id"], "route_revision": self.route["route_revision"],
                "route_anchor_id": self.anchor_id, "frame_id": frame_id, "rgb_timestamp_ms": timestamp,
                "clock": location.get("clock"), "source_capture": location.get("source_capture"),
                "run_id": location.get("run_id"), "session_id": location.get("session_id"),
                "stream_id": location.get("stream_id"), "reference_epoch": self.route["reference_epoch"],
                "camera_forward_route": None, "body_forward_route": body_forward_route,
                "task_forward_route": None, "segment_index": self.segment, "reconnect_request": None,
                "actionable": False, "live_actionable": False, "evidence_mode": self.mode,
                "valid_until_ms": None,
                "revoke_previous": True, "previous_epoch": self.route["reference_epoch"]}
        evaluation_time = timestamp if now_ms is None else now_ms
        if any(not isinstance(location.get(key), str) or not location[key].strip()
               for key in ("source_capture", "run_id", "session_id", "stream_id", "frame_id")):
            self.state, self.last_route_pose = "lost", None
            return {**base, "state": "lost", "reason": "invalid_source_identity"}
        if (location.get("clock") != "timestamp_domain.system_time" or not _finite_number(timestamp) or
            not _finite_number(evaluation_time) or (self.mode == "live" and now_ms is None) or evaluation_time < timestamp - 50):
            self.state = "lost"
            return {**base, "state": "lost", "reason": "evaluation_clock_invalid"}
        session = (location["source_capture"], location["run_id"], location["session_id"], location["stream_id"])
        if self.session is not None and session != self.session:
            self.state, self.segment, self.last_time, self.started = "awaiting_start", 0, None, False
        self.session = session
        if self.last_time is not None and timestamp <= self.last_time:
            self.state = "lost"
            return {**base, "state": "lost", "reason": "stale_or_reordered_frame"}
        self.last_time = timestamp
        if (location.get("route_id") != self.route["route_id"] or
            location.get("route_revision") != self.route["route_revision"] or
            location.get("route_anchor_id") != self.anchor_id):
            self.state = "lost"
            return {**base, "state": "lost", "reason": "route_identity_mismatch"}
        if (location["route_status"] != "localized" or not _finite_number(location.get("valid_until_ms")) or
            float(location["valid_until_ms"]) <= evaluation_time or location.get("reference_epoch") != self.route["reference_epoch"] or
            location.get("coordinate_frame") != "rgb_optical_x_right_y_down_z_forward"):
            self.state, self.last_route_pose = "lost", None
            return {**base, "state": "lost", "reason": location.get("reason") if location["route_status"] != "localized" else "route_location_expired_or_epoch_mismatch"}
        if not _rigid(location.get("T_route_camera")):
            self.state = "lost"
            return {**base, "state": "lost", "reason": "route_pose_invalid"}
        pose = np.asarray(location["T_route_camera"], float)
        base["camera_forward_route"] = pose[:3, 2].tolist()
        self.last_route_pose = pose
        position = pose[:3, 3]
        projected = self._projection(location)
        if projected is None:
            self.state = "lost"
            return {**base, "state": "lost", "reason": "route_geometry_degenerate"}
        distance, segment, fraction, target, direction = projected
        base.update(task_forward_route=direction.tolist(), nearest_segment_index=segment,
                    segment_fraction=round(fraction, 3), distance_to_route_m=round(distance, 3))
        was_lost = self.state == "lost"
        if not self.started and (segment != 0 or fraction > 0.25 or distance > 0.35):
            self.state = "awaiting_start"
            return {**base, "state": "awaiting_start", "reason": "start_not_confirmed"}
        # 偏离时同样不能跳过未核路段，避免用侧向回接绕过进度门。
        if self.started and (segment > self.segment + 1 or segment + 1 < self.segment):
            self.state = "lost"
            return {**base, "state": "lost", "reason": "progress_reconfirmation_required"}
        if distance > 0.35:
            self.state = "deviated"
            connection = target - position
            connection /= max(np.linalg.norm(connection), 1e-9)
            base["reconnect_request"] = self.reconnect_request(location)
        binding = ("source_capture", "run_id", "session_id", "stream_id", "frame_id", "clock")
        def evidence_valid(value):
            return (isinstance(value, dict) and all(value.get(k) == location[k] for k in binding) and
                    value.get("route_reference_epoch") == self.route["reference_epoch"] and
                    value.get("route_id") == self.route["route_id"] and
                    value.get("route_revision") == self.route["route_revision"] and
                    value.get("route_anchor_id") == self.anchor_id and
                    value.get("route_coordinate_frame") == "rgb_optical_x_right_y_down_z_forward" and
                    _finite_number(value.get("valid_until_ms")) and float(value["valid_until_ms"]) > evaluation_time)
        if body_forward_route is None or not evidence_valid(body_evidence):
            return {**base, "state": self.state, "reason": "body_direction_unverified"}
        try:
            body = np.asarray(body_forward_route, float)
        except (TypeError, ValueError):
            return {**base, "state": self.state, "reason": "body_direction_invalid"}
        if body.shape != (3,) or not np.all(np.isfinite(body)) or np.linalg.norm(body) < 0.5:
            return {**base, "state": self.state, "reason": "body_direction_invalid"}
        expected_direction = connection if distance > 0.35 else direction
        if float(np.dot(body / np.linalg.norm(body), expected_direction)) < 0.7:
            return {**base, "state": self.state, "reason": "body_direction_mismatch"}
        if (not evidence_valid(spatial) or spatial.get("connected_passage_valid") is not True
                or spatial.get("movement_permission") is False):
            return {**base, "state": self.state, "reason": "current_connected_passage_unverified"}
        if self.state == "deviated" and distance > 0.35:
            req = base["reconnect_request"]
            if req is None:
                self.state = "lost"
                return {**base, "state": "lost", "reason": "reconnect_request_invalid"}
            def near3(value, expected, limit):
                try:
                    arr = np.asarray(value, dtype=float)
                except (TypeError, ValueError):
                    return False
                return arr.shape == (3,) and np.all(np.isfinite(arr)) and np.linalg.norm(arr - expected) < limit
            if (spatial.get("reconnect_path_valid") is True and spatial.get("reconnect_request_id") == req["request_id"] and
                spatial.get("target_segment_index") == segment and
                near3(spatial.get("target_route_position"), target, 1e-6) and
                near3(spatial.get("from_route_position"), position, 1e-6) and
                near3(spatial.get("connection_direction_route"), connection, 1e-6)):
                self.state = "reconnecting"
                self.last_action_deadline = min(location["valid_until_ms"], body_evidence["valid_until_ms"], spatial["valid_until_ms"])
                base["valid_until_ms"] = self.last_action_deadline
                return {**base, "state": "reconnecting", "reason": "current_reconnect_path_confirmed", "actionable": True, "revoke_previous": False}
            return {**base, "state": "deviated", "reason": "reconnect_requires_matching_path_check"}
        self.state = "on_route"
        self.started = True
        self.segment = max(self.segment, segment)
        base["segment_index"] = self.segment
        self.last_action_deadline = min(location["valid_until_ms"], body_evidence["valid_until_ms"], spatial["valid_until_ms"])
        base["valid_until_ms"] = self.last_action_deadline
        return {**base, "state": "on_route", "reason": "route_restored" if was_lost else "route_and_passage_confirmed", "actionable": True, "revoke_previous": False}

    def invalidate(self, now_ms: float, clock: str = "timestamp_domain.system_time") -> dict[str, Any] | None:
        invalid_clock = clock != "timestamp_domain.system_time" or not _finite_number(now_ms) or (self.last_time is not None and now_ms < self.last_time)
        evidence_expired = self.last_action_deadline is not None and _finite_number(now_ms) and now_ms >= self.last_action_deadline
        if invalid_clock or evidence_expired or (self.last_time is not None and now_ms - self.last_time >= 700):
            self.state = "lost"
            self.last_action_deadline = None
            return {"state": "lost", "reason": "invalid_invalidation_clock" if invalid_clock else "route_expired_no_new_frame", "actionable": False,
                    "live_actionable": False, "evidence_mode": self.mode, "route_id": self.route["route_id"],
                    "route_revision": self.route["route_revision"], "route_anchor_id": self.anchor_id,
                    "reference_epoch": self.route["reference_epoch"], "revoke_previous": True,
                    "previous_epoch": self.route["reference_epoch"]}
        return None


class NavigationPipeline:
    """主控单帧入口：局部位姿总先计算；路线可独立缺席或失效。"""
    def __init__(self, route: dict[str, Any] | None = None, mode: str = "offline_replay"):
        self.local = LocalTracker(mode=mode)
        self.route = RouteNavigator(route, mode=mode) if route is not None else None

    def locate_frame(self, frame: Frame, *, now_ms: float | None = None) -> dict[str, Any]:
        """位姿仅计算一次；主控可先取本帧回接请求，再交空间模块检查。"""
        return {"local_pose": self.local.update(frame, now_ms=now_ms),
                "route_location": self.route.localize(frame, now_ms=now_ms) if self.route else None,
                "navigation": None}

    def process_frame(self, frame: Frame, *, now_ms: float | None = None,
                      body_forward_route: list[float] | None = None,
                      body_evidence: dict[str, Any] | None = None,
                      spatial: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.locate_frame(frame, now_ms=now_ms)
        if self.route is not None:
            route_location = result["route_location"]
            result["navigation"] = self.route.step(route_location, body_forward_route, body_evidence, spatial, now_ms)
        return result

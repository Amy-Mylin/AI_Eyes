"""短路线回执核对：只筛掉失配或失效的证据，不补造身体和通路。"""

from __future__ import annotations

import copy
import math


_SOURCE = ("source_capture", "run_id", "session_id", "stream_id", "frame_id", "clock")
_ROUTE = ("route_id", "route_revision", "route_anchor_id")
_FRAME = "rgb_optical_x_right_y_down_z_forward"
_SYNTHETIC_IDENTITY = {"source_capture": "synthetic", "run_id": "synthetic-run",
                       "session_id": "synthetic-session", "stream_id": "synthetic-rgbd",
                       "route_id": "synthetic-rejoin", "route_revision": "synthetic-only"}
_SYNTHETIC_SOURCE = {"body": "synthetic-control-only:body",
                     "passage": "synthetic-control-only:passage"}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(not _finite(v) for v in value):
        return None
    return [float(v) for v in value]


def _distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _synthetic_receipt(value):
    mode = str(value.get("evidence_mode", "")).lower()
    origin = str(value.get("source_ref", "")).lower()
    return "synthetic" in mode or "synthetic" in origin or mode in ("mock", "injected")


def _receipt_reason(value, location, now_ms, synthetic, role):
    if not isinstance(value, dict):
        return "missing_receipt"
    for key in _SOURCE:
        if value.get(key) != location[key]:
            return f"source_mismatch:{key}"
    for key in _ROUTE:
        if value.get(key) != location[key]:
            return f"route_mismatch:{key}"
    if value.get("route_reference_epoch") != location["reference_epoch"]:
        return "route_reference_epoch_mismatch"
    if value.get("route_coordinate_frame") != _FRAME:
        return "route_coordinate_frame_mismatch"
    if value.get("rgb_timestamp_ms") != location["rgb_timestamp_ms"]:
        return "rgb_timestamp_mismatch"
    observed = value.get("observed_ms")
    if not _finite(observed) or abs(observed - location["rgb_timestamp_ms"]) > 35 or observed > now_ms:
        return "observation_clock_invalid"
    deadline = value.get("valid_until_ms")
    if not _finite(deadline) or deadline <= now_ms or deadline > location["valid_until_ms"] or deadline <= observed:
        return "receipt_expired_or_extended"
    if not synthetic and _synthetic_receipt(value):
        return "synthetic_receipt_on_recorded_input"
    # 无来源标识的字典即使字段齐全，也不能充当独立观测。
    if not isinstance(value.get("source_ref"), str) or not value["source_ref"].strip():
        return "receipt_provenance_missing"
    if not isinstance(value.get("evidence_mode"), str) or not value["evidence_mode"].strip():
        return "receipt_mode_missing"
    if value.get("verified") is not True:
        return "receipt_not_verified_by_source"
    if value.get("live_actionable") is not False or value.get("actionable") is True or value.get("movement_permission") is True:
        return "receipt_claims_live_permission"
    # 当前只登记独立合成控制的两种回执。实录暂无可信身体和通路源。
    if (synthetic and all(location.get(k) == v for k, v in _SYNTHETIC_IDENTITY.items())
            and value.get("evidence_mode") == "synthetic_state"
            and value.get("source_ref") == _SYNTHETIC_SOURCE[role]):
        return None
    return "unregistered_receipt_source_role_or_mode"


def _request_reason(request, location, now_ms):
    if request is None:
        return None
    if not isinstance(request, dict):
        return "reconnect_request_invalid"
    for key in (*_SOURCE, *_ROUTE, "rgb_timestamp_ms"):
        if request.get(key) != location[key]:
            return f"reconnect_request_mismatch:{key}"
    if request.get("reference_epoch") != location["reference_epoch"]:
        return "reconnect_request_epoch_mismatch"
    deadline = request.get("valid_until_ms")
    if not _finite(deadline) or deadline <= now_ms or deadline > location["valid_until_ms"]:
        return "reconnect_request_expired_or_extended"
    if not isinstance(request.get("request_id"), str) or not request["request_id"].strip():
        return "reconnect_request_id_missing"
    if type(request.get("target_segment_index")) is not int or request["target_segment_index"] < 0:
        return "reconnect_segment_invalid"
    origin = _vector(request.get("from_route_position"))
    target = _vector(request.get("target_route_position"))
    direction = _vector(request.get("suggested_connection_direction"))
    pose = location.get("T_route_camera")
    if (origin is None or target is None or direction is None or
            not isinstance(pose, (list, tuple)) or len(pose) != 4 or
            any(not isinstance(row, (list, tuple)) or len(row) != 4 for row in pose)):
        return "reconnect_geometry_invalid"
    camera = _vector([pose[0][3], pose[1][3], pose[2][3]])
    if camera is None or _distance(origin, camera) > 1e-6:
        return "reconnect_origin_mismatch"
    delta = [target[i] - origin[i] for i in range(3)]
    norm = math.sqrt(sum(v * v for v in delta))
    if norm < 1e-9 or _distance(direction, [v / norm for v in delta]) > 1e-6:
        return "reconnect_direction_mismatch"
    return None


def _spatial_request_reason(spatial, request):
    if spatial.get("reconnect_path_valid") is not True:
        return None
    if request is None:
        return "reconnect_request_missing"
    for request_key, receipt_key in (("request_id", "reconnect_request_id"),
                                     ("target_segment_index", "target_segment_index")):
        if spatial.get(receipt_key) != request[request_key]:
            return f"reconnect_receipt_mismatch:{receipt_key}"
    for request_key, receipt_key in (("from_route_position", "from_route_position"),
                                     ("target_route_position", "target_route_position"),
                                     ("suggested_connection_direction", "connection_direction_route")):
        actual, expected = _vector(spatial.get(receipt_key)), _vector(request[request_key])
        if actual is None or _distance(actual, expected) > 1e-6:
            return f"reconnect_receipt_mismatch:{receipt_key}"
    return None


def check_receipts(location, request, candidate, *, now_ms, synthetic=False):
    """返回原四键；diagnostics 逐项记录被拒理由，证据字段绝不改写。"""
    source_diagnostics = candidate.get("diagnostics") if isinstance(candidate, dict) else None
    result = {"body_forward_route": None, "body_evidence": None, "spatial": None,
              "diagnostics": {"upstream": copy.deepcopy(source_diagnostics), "location": None,
                              "request": None, "body": None, "spatial": None,
                              "actionable": False, "live_actionable": False}}
    diag = result["diagnostics"]
    if not isinstance(location, dict) or location.get("route_status") != "localized":
        diag["location"] = "route_location_unavailable"
        return result
    if (any(not isinstance(location.get(k), str) or not location[k] for k in (*_SOURCE, *_ROUTE)) or
            location["clock"] != "timestamp_domain.system_time" or
            location.get("coordinate_frame") != _FRAME or
            type(location.get("reference_epoch")) is not int or
            location.get("route_reference_epoch", location["reference_epoch"]) != location["reference_epoch"] or
            not _finite(location.get("rgb_timestamp_ms")) or
            not _finite(location.get("valid_until_ms")) or
            not _finite(now_ms) or now_ms < location["rgb_timestamp_ms"] - 50 or
            now_ms >= location["valid_until_ms"]):
        diag["location"] = "route_location_identity_clock_or_deadline_invalid"
        return result
    diag["location"] = "retained"
    diag["request"] = _request_reason(request, location, now_ms)
    if not isinstance(candidate, dict):
        diag["body"] = diag["spatial"] = "candidate_missing"
        return result
    body_reason = _receipt_reason(candidate.get("body_evidence"), location, now_ms, synthetic, "body")
    vector = _vector(candidate.get("body_forward_route"))
    if body_reason is None and (vector is None or math.sqrt(sum(v * v for v in vector)) < .5):
        body_reason = "body_vector_invalid"
    if body_reason is None:
        declared = _vector(candidate["body_evidence"].get("vector_route"))
        if declared is None:
            body_reason = "body_vector_receipt_missing"
        elif _distance(vector, declared) > 1e-6:
            body_reason = "body_vector_receipt_mismatch"
    diag["body"] = body_reason or "retained"
    if body_reason is None:
        result["body_forward_route"] = copy.deepcopy(candidate["body_forward_route"])
        result["body_evidence"] = copy.deepcopy(candidate["body_evidence"])
    spatial = candidate.get("spatial")
    spatial_reason = _receipt_reason(spatial, location, now_ms, synthetic, "passage")
    if spatial_reason is None and type(spatial.get("connected_passage_valid")) is not bool:
        spatial_reason = "connected_passage_result_missing"
    if spatial_reason is None:
        # 通路与停步都须有独立的同帧结论；明确否决不能被通路为真覆盖。
        if spatial.get("connected_passage_valid") is False or spatial.get("movement_permission") is False:
            spatial_reason = "passage_denied"
        elif spatial.get("stop_space_valid") is False:
            spatial_reason = "stopping_space_denied"
        elif spatial.get("stop_space_valid") is not True:
            spatial_reason = "stopping_space_missing"
        else:
            stop = spatial.get("stop_check")
            if not isinstance(stop, dict):
                spatial_reason = "stopping_evidence_missing"
            elif stop.get("status") == "受阻" or stop.get("in_time") is False:
                spatial_reason = "stopping_space_denied"
            elif stop.get("status") != "已观测" or stop.get("in_time") is not True:
                spatial_reason = "stopping_evidence_incomplete"
    if spatial_reason is None:
        path = spatial.get("path_check")
        if not isinstance(path, dict):
            spatial_reason = "passage_evidence_missing"
        elif path.get("status") == "受阻" or path.get("in_time") is False:
            spatial_reason = "passage_denied"
        elif path.get("status") != "已观测" or path.get("in_time") is not True:
            spatial_reason = "passage_evidence_incomplete"
    if spatial_reason is None:
        guarantee = spatial.get("static_until_ms")
        stop_through = spatial["stop_check"].get("through_ms")
        path_through = spatial["path_check"].get("through_ms")
        if (not _finite(guarantee) or guarantee <= now_ms or
                not _finite(stop_through) or not _finite(path_through) or
                stop_through < spatial["observed_ms"] or path_through < spatial["observed_ms"]):
            spatial_reason = "spatial_prediction_time_invalid"
        elif stop_through >= guarantee or path_through >= guarantee:
            spatial_reason = "spatial_prediction_exceeds_static_until"
    if spatial_reason is None and diag["request"] is not None:
        spatial_reason = diag["request"]
    if spatial_reason is None:
        spatial_reason = _spatial_request_reason(spatial, request)
    diag["spatial"] = spatial_reason or "retained"
    if spatial_reason is None:
        result["spatial"] = copy.deepcopy(spatial)
    return result

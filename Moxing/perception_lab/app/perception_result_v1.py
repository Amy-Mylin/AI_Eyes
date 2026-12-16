"""轻量文件回放结果协议；语义有效、时间有效与物理通行能力分开。"""
import hashlib
import math
from pathlib import Path
import numpy as np


class DiagnosticSampler:
    """只采样存档；模型mask、时序和有效性仍每帧产生。"""
    def __init__(self, mode):
        if mode not in ("full", "sampled"):
            raise ValueError("未知诊断模式")
        self.mode = mode
        self.last_saved_ns = None

    def collect(self, completed_ns, success=True):
        if not success:
            return False
        if self.mode == "full" or self.last_saved_ns is None or completed_ns-self.last_saved_ns >= 1_000_000_000:
            self.last_saved_ns = completed_ns
            return True
        return False


def result_record(model, source, run_id, frame_id, received_ns, completed_ns, timestamp, timing,
                  transform, mask=None, mask_path=None, mask_file_sha256=None, expired=False,
                  error=None, processing_received_ns=None, diagnostics_collected=True):
    descriptor = None
    if mask is not None:
        if mask.ndim != 2 or mask.dtype != np.uint8 or np.any(mask > 9):
            raise ValueError("协议mask必须为原图二维uint8十类，不能传叠加图或坏ID")
        if list(mask.shape) != list(transform.get("original_hw", [])):
            raise ValueError("mask尺寸必须与transform.original_hw一致")
        path = Path(mask_path) if mask_path is not None else None
        if path is not None and (path.is_absolute() or ".." in path.parts):
            raise ValueError("落盘mask必须使用run目录内相对路径")
        if not diagnostics_collected and (path is not None or mask_file_sha256 is not None):
            raise ValueError("未采样帧不能带旧mask路径或文件摘要")
        descriptor = {"path": path.as_posix() if path is not None else None,
            "file_sha256": mask_file_sha256,
            "array_sha256": hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest() if diagnostics_collected else None,
            "shape_hw": list(mask.shape), "channels": 1, "dtype": "uint8",
            "present_class_ids": np.unique(mask).tolist() if diagnostics_collected else None,
            "storage": "file" if path is not None else "memory_only", "diagnostics_collected": bool(diagnostics_collected)}
    valid = error is None and mask is not None
    pts_valid = timestamp.get("source_pts_valid", False)
    source_time = timestamp.get("source_pts_seconds") if pts_valid else None
    state = "error" if not valid else ("stale" if expired else "valid")
    unavailable = {"available": False, "value": None, "reason": "not_measured"}
    record = {"schema_version": "perception_result.v1", "label_schema_version": "pilot-v0.2",
        "run_id": run_id, "source_id": source["source_id"], "frame_id": frame_id,
        "source": source, "source_file_sha256": source["sha256"],
        "decoded_sequence": timestamp.get("decoder_frame_index_reported"),
        "source_timestamp_s": source_time, "time_domain": "file_media_presentation" if pts_valid else None,
        "timestamp_source": timestamp.get("source_pts_source") if pts_valid else None,
        "timestamp_valid": bool(pts_valid), "timestamp_invalid_reason": None if pts_valid else timestamp.get("reason", "decoder_timestamp_missing_or_nonmonotonic"),
        "estimated_timestamp_s": timestamp.get("estimated_timestamp_s"), "capture_timestamp_ns": None,
        "clock_id": run_id, "received_monotonic_ns": int(received_ns), "completed_monotonic_ns": int(completed_ns),
        "processing_received_monotonic_ns": processing_received_ns,
        "model_id": model.info["model_id"], "checkpoint_sha256": model.info["weight_sha256"], "model": model.info,
        "classes": model.info["names"], "image_hw": list(mask.shape) if mask is not None else transform.get("original_hw"),
        "coordinate_space": "image_pixels_top_left", "mask": descriptor, "input_transform": transform,
        "status": state, "status_reason": error if error else ("playback_display_age_over_300ms" if expired else "computation_valid_only"),
        "computed_valid": valid, "display_eligible": valid and not expired,
        "result_age_ms": (completed_ns-received_ns)/1e6,
        "age_basis": "host_receive_to_complete;not_exposure_age", "timing_ms": timing,
        "quality_accepted": False, "confidence": None, "instance_count": None,
        "depth": dict(unavailable), "distance": dict(unavailable), "passability": dict(unavailable),
        "timestamp_metadata": timestamp}
    validate_result(record)
    return record


def validate_result(record):
    if record["schema_version"] != "perception_result.v1" or record["label_schema_version"] != "pilot-v0.2":
        raise ValueError("协议版本与标签版本不符")
    if record["quality_accepted"] is not False or record["capture_timestamp_ns"] is not None:
        raise ValueError("文件回放不能伪称质量通过或曝光时刻")
    if record["computed_valid"]:
        mask = record["mask"]
        if (mask is None or mask["shape_hw"] != record["image_hw"]
                or record["image_hw"] != record["input_transform"].get("original_hw")
                or mask["channels"] != 1 or mask["dtype"] != "uint8"):
            raise ValueError("有效结果的mask/原图/变换坐标尺寸必须相同")
        if mask.get("diagnostics_collected") is False:
            if mask.get("storage") != "memory_only" or any(mask.get(k) is not None for k in ("path", "file_sha256", "array_sha256", "present_class_ids")):
                raise ValueError("非采样mask必须memory_only，诊断字段为null")
    if record["completed_monotonic_ns"] < record["received_monotonic_ns"]:
        raise ValueError("本run单调时钟逆序")
    processing = record.get("processing_received_monotonic_ns")
    if processing is not None and not record["received_monotonic_ns"] <= processing <= record["completed_monotonic_ns"]:
        raise ValueError("完成时钟须≥处理接收≥呈现接收")
    if record["timestamp_valid"]:
        value = record["source_timestamp_s"]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("有效PTS须为有限非负数")
    if not record["timestamp_valid"] and record["source_timestamp_s"] is not None:
        raise ValueError("无效源时间必须为null，不能用index/fps填充")
    for field in ("depth", "distance", "passability"):
        if record[field] != {"available": False, "value": None, "reason": "not_measured"}:
            raise ValueError("没有测量时不得提供物理量或通行判断")

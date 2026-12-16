"""真实抽帧上插入明确标记的故障；不计入原始112帧正常回放统计。"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from navigation import LocalTracker, RouteNavigator, load_capture_frame, load_route


CAPTURE = Path("Scene_Capture/captures/20261109_165408")
OUTPUT = Path(__file__).parent / "evidence" / "task_direction_dynamic_v1" / "failure_replay.json"


def injected(a, b, kind):
    frame = replace(a, frame_id=f"injected_{kind}_{a.frame_id}_{b.frame_id}",
                    rgb_frame_id=a.rgb_frame_id + 1, depth_frame_id=a.depth_frame_id + 1,
                    rgb_timestamp_ms=(a.rgb_timestamp_ms + b.rgb_timestamp_ms) / 2,
                    depth_timestamp_ms=(a.depth_timestamp_ms + b.depth_timestamp_ms) / 2)
    if kind == "black_rgb":
        frame.rgb = np.zeros_like(a.rgb)
        frame.depth = np.zeros_like(a.depth)
    elif kind == "missing_depth":
        frame.rgb = a.rgb.copy()
        frame.depth = np.zeros_like(a.depth)
    else:
        raise ValueError(kind)
    return frame


def run():
    frames = {i: load_capture_frame(CAPTURE, i) for i in range(71, 82)}
    tracker = LocalTracker()
    local = []
    def add(frame, label):
        local.append({"label": label, "injected": label.startswith("injected"), **tracker.update(frame)})
    add(frames[71], "real_71_anchor")
    add(frames[72], "real_72_tracking")
    add(injected(frames[72], frames[73], "black_rgb"), "injected_black_rgb")
    add(frames[73], "real_73_recovery")
    add(injected(frames[73], frames[74], "missing_depth"), "injected_missing_depth")
    add(frames[74], "real_74_recovery")
    local.append({"label": "injected_timeout", "injected": True,
                  **tracker.invalidate(frames[74].rgb_timestamp_ms + 701)})
    # f00075 的原时间早于注入超时点，不倒转回放时钟，改由 f00076 重建锚点。
    add(frames[76], "real_76_new_epoch_anchor")
    add(frames[77], "real_77_tracking")
    local.append({"label": "manual_reset", "injected": True, **tracker.reset()})
    add(frames[78], "real_78_manual_reset_anchor")
    add(frames[79], "real_79_tracking")
    new_session_start = replace(frames[80], session_id="injected_new_session")
    new_session_follow = replace(frames[81], session_id="injected_new_session")
    add(new_session_start, "injected_session_change_anchor")
    local[-1]["source_metadata_modified"] = True
    add(new_session_follow, "injected_session_change_tracking")
    local[-1]["source_metadata_modified"] = True
    nav = RouteNavigator(load_route(Path(__file__).parent / "evidence" / "development_route.json"))
    route = []
    for frame, label in ((frames[76], "real_76"),
                         (injected(frames[76], frames[77], "black_rgb"), "injected_black_rgb"),
                         (frames[77], "real_77_recovery"),
                         (injected(frames[77], frames[78], "missing_depth"), "injected_missing_depth"),
                         (frames[78], "real_78_recovery")):
        route.append({"label": label, "injected": label.startswith("injected"), **nav.localize(frame)})
    result = {"scope": "injected_faults_on_real_frames; not_original_capture_statistics",
              "clock": "timestamp_domain.system_time", "local_events": local, "route_events": route}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({"local": [(x["label"], x["tracking"], x["reason"], x["reference_epoch"]) for x in result["local_events"]],
                      "route": [(x["label"], x["route_status"], x["reason"]) for x in result["route_events"]]},
                     ensure_ascii=False))

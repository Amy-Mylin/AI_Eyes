"""路线存储、重叠路段和时钟的离线推演。所有注入均标注，运动输出不接设备。"""
import argparse
import copy
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


def run(root, output):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(9)
    module=root/"Main_Control/route_navigation"
    sys.path.insert(0,str(module))
    import navigation as nav
    from test_navigation import fake_route, location, body, spatial
    data=root/"Scene_Capture/captures/20261109_165408"
    evidence=module/"evidence/task_direction_dynamic_v1/positive165408_round2_safety"
    route=nav.load_route(evidence/"development_route.json")
    result={}
    # 使用官方存储接口；出错点只在临时目录的替换操作上注入。
    with tempfile.TemporaryDirectory() as t:
        target=Path(t)/"route.json"
        nav.save_route_atomic(target,route);before=target.read_bytes()
        result["saved_reopened"]=(nav.load_route(target)["route_revision"]==route["route_revision"])
        try:
            with patch.object(nav.os,"replace",side_effect=OSError("injected_before_replace")):
                nav.save_route_atomic(target,route)
        except OSError:
            result["injected_interrupted_save_preserved"]=(before==target.read_bytes() and nav.load_route(target)["route_revision"]==route["route_revision"])
        changed=json.loads(before)
        changed["nodes"][0]["T_route_camera"][0][3]+=0.01
        target.write_text(json.dumps(changed),encoding="utf8")
        try:nav.load_route(target)
        except ValueError as exc:result["injected_wrong_hash"]=str(exc)
    assert result["saved_reopened"] and result["injected_interrupted_save_preserved"]
    assert result["injected_wrong_hash"].endswith("route_revision_mismatch")

    # 复制完全相同的真实参考视觉证据到另一高度，模拟两处外观不可区分。
    cloned=copy.deepcopy(route)
    cloned["route_id"]="two_places_same_views_control";cloned.pop("route_revision")
    second=copy.deepcopy(cloned["nodes"])
    for n in second:
        n["T_route_camera"][1][3]-=3.3
        n["frame_id"]="duplicate_"+n["frame_id"]
    cloned["nodes"].extend(second)
    original=nav.RouteNavigator(route); twin=nav.RouteNavigator(cloned)
    flags=[]
    for i in (76,80,84,88,92,96,100,104,108,111):
        frame=nav.load_capture_frame(data,i)
        plain=original.localize(frame);ambiguous=twin.localize(frame)
        flags.append(dict(frame=i,original=plain["route_status"],cloned=ambiguous["route_status"],
                          cloned_reason=ambiguous["reason"]))
    result["injected_identical_second_location"]=flags
    assert not any(v["cloned"]=="localized" for v in flags) and any(v["original"]=="localized" for v in flags)

    frame=nav.load_capture_frame(data,76)
    frame.clock=frame.depth_clock="timestamp_domain.global_time"
    mismatch=nav.RouteNavigator(route).localize(frame)
    result["injected_clock_domain"]=dict(reason=mismatch["reason"],status=mismatch["route_status"])
    assert mismatch["route_status"]=="lost"

    # 用真实两帧及其已存迹线，仅对第二帧的时间制造十秒无观测间隙。
    document=json.loads((evidence/"replay_result.json").read_bytes())
    recorder=nav.RouteRecorder("injected_gap")
    for i in (72,75):
        f=nav.load_capture_frame(data,i);p=copy.deepcopy(document["local_rows"][i])
        if i==75:
            f.rgb_timestamp_ms+=10000;f.depth_timestamp_ms+=10000
            p["rgb_timestamp_ms"]+=10000;p["depth_timestamp_ms"]+=10000;p["valid_until_ms"]+=10000
        recorder.add(f,p)
    diagnostic=recorder.package(f.calibration)
    result["injected_missing_interval"]=dict(records=len(diagnostic["nodes"]),status=diagnostic["status"],
        seconds=round((diagnostic["nodes"][1]["rgb_timestamp_ms"]-diagnostic["nodes"][0]["rgb_timestamp_ms"])/1000,3),
        explicit_gap_field="gaps" in diagnostic,field_verified=diagnostic["verified_navigation_routes"])
    assert diagnostic["verified_navigation_routes"]==0

    # A→B→C→B→A 的重叠走廊；位姿、身体方向和当前通路都是测试输入。
    points=[0.,1.,2.,1.,0.]
    model=fake_route()
    base_node=copy.deepcopy(model["nodes"][0]); model["nodes"]=[]
    for x in points:
        n=copy.deepcopy(base_node);n["T_route_camera"][0][3]=x;model["nodes"].append(n)
    guide=nav.RouteNavigator(model)
    trace=[]
    for i,(x,sign) in enumerate([(0.02,1),(.8,1),(1.2,1),(1.95,1),(1.8,-1),(1.3,-1),(.8,-1),(.1,-1)]):
        fid="outback"+str(i);ts=1000+i*100
        rec=guide.step(location(x,fid,ts),[sign,0,0],body(fid,ts),spatial(fid,ts))
        trace.append(dict(x=x,heading=sign,nearest=rec.get("nearest_segment_index"),
                          reason=rec["reason"],candidate=rec["actionable"],live=rec["live_actionable"]))
    result["synthetic_out_and_back"]=trace
    assert any(r["candidate"] for r in trace[:4]) and not any(r["candidate"] for r in trace[4:])
    assert not any(r["live"] for r in trace)
    # 地点相同但不同次经过：B2 真实复认序列中屏蔽首次 B，比较两种进度规则。
    rows=list(csv.DictReader((output/"双向参考_rootsift/标线复认逐帧.csv").open(encoding="utf-8-sig")))
    def order_replay(check_unexpected,drop):
        route_order="CBAB"; cursor=-1; events=[]
        for row in rows:
            at=float(row["side_s"]);cue=row["twice"]
            if drop and 11.0<=at<=17.0:cue=""
            if not cue:continue
            if cursor==len(route_order)-1:break
            if cue==route_order[cursor+1]:
                cursor+=1;events.append([at,cue,cursor])
            elif check_unexpected and cursor>=0 and cue!=route_order[cursor]:
                return dict(state="needs_new_location_and_direction",events=events,conflict=[at,cue])
        return dict(state="completion_candidate" if cursor==3 else "incomplete",events=events)
    result["real_observations_order_analysis"]={
        "unmodified":order_replay(True,False),
        "missed_first_B_expected_only":order_replay(False,True),
        "missed_first_B_detect_unexpected":order_replay(True,True)}
    assert result["real_observations_order_analysis"]["unmodified"]["state"]=="completion_candidate"
    assert result["real_observations_order_analysis"]["missed_first_B_detect_unexpected"]["state"]=="needs_new_location_and_direction"
    result["production_code_sha256"]=hashlib.sha256((module/"navigation.py").read_bytes()).hexdigest()
    (output/"流程边界推演.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(result,ensure_ascii=False)[:5500])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.root,a.output)



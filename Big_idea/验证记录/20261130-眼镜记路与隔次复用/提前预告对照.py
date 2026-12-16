"""在转弯前存参考图，比较“能确认已到”与“能在转弯前预告”。独立进程记录、回放。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from 双目跨次复认 import StereoCapture, make_detector, best_label, sha, dump_csv

# A 的标线录像在这些时刻结束对应直行段。固定取末端前四帧，不从 B2 选时点。
ENDS = {"AB":13.75, "BC":20.60, "CB":28.55, "BA":34.65}
TEST_ROUTE = ("C","B","A","B")
# B2 侧拍给出的转身或停住开始时刻，只参与事后评分。
TURN_TIMES = (12.45,20.10,29.35)


def run(root, out, pkg, phase):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(9)
    sys.path.insert(0,str(root))
    from Main_Control.route_navigation.navigation import VisualMap
    raw=root/"联网链路测试/数据/20261128_111411_029fbccc_运动复验"
    docs=root/"A_Eyes_Online/联网链路测试/盒端复验/佩戴运动估计_20261128"
    artifact=pkg/"approach.npz"
    model=make_detector(root,"rootsift")
    if phase=="record":
        cam=StereoCapture(raw/"A_c5570f5f/raw",model)
        origin=json.loads((docs/"A_侧拍参照.json").read_bytes())["sensor_ns_at_side_zero"]
        arrays, refs={},[]
        for edge,end in ENDS.items():
            for offset in (3.0,2.3,1.6,.9):
                sec=round(end-offset,2)
                frame,f=cam.sample(round(origin+sec*1e9))
                for k in f:arrays[str(len(refs))+"_"+k]=f[k]
                refs.append(dict(edge=edge,sec=sec,pair=frame))
        pkg.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(artifact,**arrays)
        artifact.with_suffix(".json").write_text(json.dumps({"refs":refs,"hash":sha(artifact)}),encoding="utf8")
        return

    meta=json.loads(artifact.with_suffix(".json").read_bytes());assert sha(artifact)==meta["hash"]
    refs=[]
    with np.load(artifact,allow_pickle=False) as ar:
        for i,v in enumerate(meta["refs"]):
            refs.append((v["edge"],v["sec"],{k:ar[f"{i}_{k}"] for k in ("uv","des","z")}))
    anchor_rows=list(csv.DictReader((out/"双向参考_rootsift/标线复认逐帧.csv").open(encoding="utf-8-sig")))
    cam=StereoCapture(raw/"B_7be29ec9/raw",model)
    origin=json.loads((docs/"B2_侧拍参照.json").read_bytes())["sensor_ns_at_side_zero"]
    match=VisualMap();match.matcher=cv2.BFMatcher(cv2.NORM_L2)
    step=-1;last_edge="";warned=False
    events=[];rows=[]
    for a in anchor_rows:
        sec=float(a["side_s"])
        frame,f=cam.sample(round(origin+sec*1e9));assert frame==int(a["query_pair"])
        candidates=[]
        for edge,ref_sec,ref in refs:
            p,q=match.estimate(ref,f,cam.calib)
            if p is not None and q["translation_m"]<=.75:
                candidates.append((edge,q["inliers"],ref_sec))
        seen=best_label(candidates,True)
        hint_ref=next((v[2] for v in sorted(candidates,key=lambda v:-v[1]) if v[0]==seen),"")
        expected=TEST_ROUTE[step]+TEST_ROUTE[step+1] if 0<=step<len(TEST_ROUTE)-1 else ""
        near=a["twice"]
        action=""
        if step==-1 and near==TEST_ROUTE[0]:
            action="recognised_start";step=0
        elif expected:
            if near==TEST_ROUTE[step+1]:
                action="recognised_target"
                events.append(dict(type=action,edge=expected,seconds=sec))
                step+=1;warned=False
            elif seen==expected and last_edge==expected and not near and not warned:
                action="preview_next_checkpoint"
                events.append(dict(type=action,edge=expected,seconds=sec))
                warned=True
        rows.append(dict(sec=sec,pair=frame,edge_observation=seen,edge_ref_side_s=hint_ref,anchor=near,expected=expected,event=action))
        last_edge=seen
    dump_csv(out/"提前预告逐帧.csv",rows)
    score=[]
    for i,t in enumerate(TURN_TIMES):
        e=TEST_ROUTE[i]+TEST_ROUTE[i+1]
        group=[v for v in events if v["edge"]==e]
        preview=next((v["seconds"] for v in group if v["type"]=="preview_next_checkpoint"),None)
        arrival=next((v["seconds"] for v in group if v["type"]=="recognised_target"),None)
        score.append(dict(edge=e,side_turn_or_stop=t,preview_at=preview,
                          preview_lead_s=round(t-preview,2) if preview is not None else None,
                          confirmed_at=arrival,confirmation_after_s=round(arrival-t,2) if arrival is not None else None))
    result=dict(mode="offline_only_no_action",route=TEST_ROUTE,scope="已给定方向关系；A 实录覆盖往返，B2 方向序列不同",
                anchors="双向参考_rootsift",additional_refs=meta["refs"],reach_last=step==len(TEST_ROUTE)-1,
                comparisons=score,events=events,stored_bytes=artifact.stat().st_size)
    (out/"提前预告对照.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(score))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path);p.add_argument("pkg",type=Path)
    p.add_argument("phase",choices=("record","query"))
    a=p.parse_args();run(a.root,a.out,a.pkg,a.phase)


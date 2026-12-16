"""把另一段反向实拍作为补充参考，仅在未入库的两段回看画面上验证方向。"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from 走廊画面对照 import WINDOWS, read_frames, describe, pair_score


def run(root, output):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(9)
    lab = root / "Moxing/perception_lab"
    manifest = json.loads((lab/"data/xiamen_capture_v1/phone_source_registry.json").read_bytes())
    files = {v["id"]:lab/v["preferred_path"] for v in manifest["recording_families"]}
    windows = [w for w in WINDOWS if w[0] != "V005"]
    anchors = {"forward":("V004", list(range(0, 41, 4))), "reverse":("V005", [0,4,8,24,28,32])}
    sift = cv2.SIFT_create(nfeatures=700)
    clahe = cv2.createCLAHE(2, (8,8))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    bank = {}
    for direction,(vid, seconds) in anchors.items():
        images = read_frames(files[vid], seconds)
        bank[direction] = {s:describe(images[s],sift,clahe) for s in seconds}
    requests = {}
    for vid,begin,end,_ in windows:
        requests.setdefault(vid,set()).update(range(begin,end+1,2))
    images = {vid:read_frames(files[vid],ss) for vid,ss in requests.items()}
    rows = []
    for vid,begin,end,grp in windows:
        last = ""
        for t in range(begin,end+1,2):
            image=images[vid][t]
            q=describe(image,sift,clahe)
            score={direction:max(pair_score(r,q,image.shape,bf) for r in group.values())
                   for direction,group in bank.items()}
            a,b=sorted(score,key=score.get,reverse=True)
            found=a if score[a] and score[b]<.7*score[a] else ""
            rows.append(dict(clip=vid,scene=grp,sec=t,forward_score=score["forward"],reverse_score=score["reverse"],
                             decision=found,twice=found if found==last else ""))
            last=found
    with (output/"正反视角逐帧.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f, rows[0].keys());writer.writeheader();writer.writerows(rows)
    result={}
    for grp in sorted({r['scene'] for r in rows}):
        part=[r for r in rows if r['scene']==grp]
        result[grp]={"query":len(part),"bank_forward_only":sum(r["forward_score"]>0 for r in part),
                     **{method+"_"+dr:sum(r[method]==dr for r in part)
                         for method in ("decision","twice") for dr in ("forward","reverse","")}}
    # V005 回看参考没有覆盖 V002/V003 的末段。此补充是见到前一结果后提出的同一尽头对照。
    reciprocal = []
    for ref_id, ref_times, query_id, query_times in (
        ("V002", [60,64,68], "V003", [56,58,60,62,64]),
        ("V003", [56,60,64], "V002", [60,62,64,66,68,70])
    ):
        gallery=[describe(im,sift,clahe) for im in read_frames(files[ref_id],ref_times).values()]
        for sec,im in read_frames(files[query_id],query_times).items():
            desc=describe(im,sift,clahe)
            score=max(pair_score(r,desc,im.shape,bf) for r in gallery)
            reciprocal.append(dict(reference=ref_id,query=query_id,seconds=sec,inliers=score))
    result["post_hoc_endpoint_swap"]={"rows":reciprocal,
        "accepted":sum(r["inliers"]>0 for r in reciprocal),"total":len(reciprocal)}
    (output/"正反视角对照.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in result["post_hoc_endpoint_swap"].items() if k!="rows"},ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();run(args.root,args.output)


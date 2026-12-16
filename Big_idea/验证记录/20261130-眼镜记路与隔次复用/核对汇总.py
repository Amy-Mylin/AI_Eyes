"""核验本次实际用到的双目帧与归档摘要，并汇总以“到访次数”为单位的结果。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run(root,out):
    raw=root/"联网链路测试/数据/20261128_111411_029fbccc_运动复验"
    visits=[("C",0,7.1),("B",12.45,14.55),("A",20.1,23.75),("B",29.35,32.9)]
    first_ids=set();second_ids=set();table=[]
    for d in (".","rootsift","xfeat","双向参考_orb","双向参考_rootsift","双向参考_xfeat"):
        path=out/d
        obj=json.loads((path/"标线复认对照.json").read_bytes())
        samples=rows(path/"标线复认逐帧.csv")
        first_ids.update(v["pair"] for v in obj["references"])
        second_ids.update(int(v["query_pair"]) for v in samples)
        confirmations=[]
        for k,a,b in visits:
            good=[float(v["side_s"]) for v in samples if a<=float(v["side_s"])<=b and v["usable_side"]=="1" and v["twice"]==k and float(v["d_"+k])<=.75]
            confirmations.append(good[0] if good else None)
        table.append(dict(extractor=obj["extractor"],gallery=d,bytes=obj["cold_package_bytes"],
                        point_observations=obj["stats"]["twice"],visits_seen=sum(v is not None for v in confirmations),
                        first_seen_sec_per_visit=confirmations,
                        desktop_feature_plus_all_12_geometry_ms_p50=round(float(np.median([float(r["feature_ms"])+float(r["geometry_ms"]) for r in samples])),1)))
    preview=json.loads((out/"提前预告对照.json").read_bytes())
    first_ids.update(v["pair"] for v in preview["additional_refs"])
    side={float(v["side_s"]):v for v in rows(out/"双向参考_rootsift/标线复认逐帧.csv")}
    for s in preview["comparisons"]:
        for k in ["preview_at","confirmed_at"]:
            if s[k] is not None:
                v=side[s[k]];s[k+"_side_distance_m"]=v["d_"+s["edge"][-1]] if v["usable_side"]=="1" else None
    shifted=rows(out/"偏移025/双向参考_rootsift/标线复认逐帧.csv")
    shifted_preview=json.loads((out/"偏移025/提前预告对照.json").read_bytes())
    primary_images=set(second_ids)
    second_ids.update(int(v["query_pair"]) for v in shifted)
    assert all(v["preview_lead_s"]>0 for v in shifted_preview["comparisons"])
    verified={}
    for folder,indices in (("A_c5570f5f",first_ids),("B_7be29ec9",second_ids)):
        capture=raw/folder
        manifest=json.loads((capture/"raw_sha256.json").read_bytes())
        seeks=0
        for ch in ("cam0","cam1"):
            items=rows(capture/"raw"/(ch+".csv"))
            for index in indices:
                relative=ch+"/"+items[index]["file"]
                with (capture/"raw"/relative).open("rb") as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest()==manifest[relative],relative
                seeks+=1
        verified[folder]=dict(stereo_pairs=len(indices),verified_files=seeks)
    # 下列断言仅用于检查汇总分母、条件和数据身份。
    assert len(side)==66
    assert sum(v["usable_side"]=="1" for v in side.values())==65
    result=dict(verified_raw=verified,side_scored=65,near_marker_samples=56,visits=visits,
                alternatives=table,approach=preview["comparisons"],route_progress_observable=preview["reach_last"],
                primary_query_unique_pairs=len(primary_images), sub_sample_offset_s=.25,
                phase_shift_checks=shifted_preview["comparisons"])
    (out/"结果摘要.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(verified)
    for v in table:
        print(v["gallery"],v["visits_seen"],v["first_seen_sec_per_visit"],v["desktop_feature_plus_all_12_geometry_ms_p50"])
    print(preview["comparisons"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.root,a.output)


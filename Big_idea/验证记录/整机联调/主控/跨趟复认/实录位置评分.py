"""在推理结束后，按真实时标查 B2 侧拍鞋位。只读已公开的开发趟，不产生或修改行走指令。"""
import argparse
import hashlib
import json
import runpy
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
RAW = ROOT / '联网链路测试/数据/20261128_111411_029fbccc_运动复验'
SIDE = RAW / 'sideB.jsonl'
LABEL = ROOT / 'A_Eyes_Online/联网链路测试/盒端复验/佩戴运动估计_20261128/B2_侧拍参照.json'
METHOD = ROOT / 'Big_idea/验证记录/20261130-眼镜记路与隔次复用/双目跨次复认.py'
LOOKUP = {'P0':'A','P1':'B','P2':'C'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(path):
    path=path.resolve()
    # 先锁定 B③ 的输出，再读侧拍。历史脚位经过离线平滑，只用于事后计分。
    stamp = sha(path)
    rows = [json.loads(r) for r in path.read_bytes().splitlines() if r]
    assert rows and all(n['source_capture']=='B_7be29ec9' and n['clock']=='Global Time'
                        and not n['live_actionable'] and not n['movement_permission'] for n in rows)
    assert all(a['sensor_ns']<b['sensor_ns'] for a,b in zip(rows,rows[1:]))
    b = json.loads(LABEL.read_bytes())
    assert not b['independent_holdout'] and b['capture_id']==rows[0]['source_capture']
    sys.path.insert(0, str(RAW))
    import side_review
    scorer = runpy.run_path(str(METHOD))
    times, feet, valid = scorer['side_reference'](SIDE,b,side_review)
    assert np.all(np.diff(times)>0)
    # 按侧拍标注的行走和转身分段。每次到访的边界取前后行走区间在时间上的中点。
    origin = b['sensor_ns_at_side_zero']
    intervals = b['intervals']
    edges = [((h['start_ns']+h['end_ns'])/2-origin)/1e9 for h in intervals if h['kind']=='walk']
    assert len(edges)==3
    visits = ['C','B','A','B']
    report=[]
    for r in rows:
        t=(r['sensor_ns']-origin)/1e9
        k = int(np.argmin(abs(times-t)))
        phase=next((g['kind'] for g in intervals if g['start_ns']<=r['sensor_ns']<g['end_ns']),None)
        why = None
        if t < times[0] or t > times[-1] or phase is None:
            why='outside_reference'
        elif phase=='lost' or not valid[k] or not np.isfinite(feet[k]).all():
            why='feet_unavailable'
        elif abs(times[k]-t)>np.median(np.diff(times)):
            why='timing_gap'
        d={name:round(float(np.linalg.norm(feet[k]-np.asarray(xy))),4)
           for name,xy in scorer['MARKERS'].items()} if not why else {}
        ref=min(d,key=d.get) if d and min(d.values())<=.75 else None
        label=LOOKUP[r['landmark']] if r['landmark'] else None
        assert (r['status']=='confirmed')==bool(label)
        vis=int(np.searchsorted(edges,t))
        report.append(dict(id=r['frame_id'],t=round(t,4),visit=vis,status=r['status'],
                      reported=label,reference=ref,unscored=why,distances_m=d,
                      error_m=d.get(label),event=r.get('event'),revoke=r['revoke_previous']))
    by_visit=[]
    for i,name in enumerate(visits):
        window=[r for r in report if not r['unscored'] and r['visit']==i and r['reference']==name]
        hit=[r for r in window if r['reported']==name]
        by_visit.append(dict(name=name,near=len(window),correct=len(hit),
                             first_near_s=window[0]['t'] if window else None,
                             first_confirmed_s=hit[0]['t'] if hit else None))
    scored=[r for r in report if not r['unscored']]
    claims=[r for r in scored if r['reported']]
    assert sha(path)==stamp
    return dict(sources={x.relative_to(ROOT).as_posix():sha(x) for x in
                [path,LABEL,SIDE,METHOD,RAW/'side_review.py']},
                version=rows[0]['route_revision'],frames=len(report),scored=len(scored),
                not_scored=Counter(r['unscored'] for r in report if r['unscored']),
                confirmed_unscored=sum(bool(r['unscored'] and r['reported']) for r in report),
                near_n=sum(1 for r in scored if r['reference']),confirmed_scored=len(claims),
                confirmed_near_correct=sum(1 for r in claims if r['reported']==r['reference']),
                wrong_or_far=[r['id'] for r in claims if r['reported']!=r['reference']],
                visits=by_visit, evidence='offline_development_only', permission=False, rows=report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('events',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=resolve(args.events)
    with args.output.open('x',encoding='utf-8') as fp:
        json.dump(out,fp,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in out.items() if k not in ('sources','rows')},ensure_ascii=False))

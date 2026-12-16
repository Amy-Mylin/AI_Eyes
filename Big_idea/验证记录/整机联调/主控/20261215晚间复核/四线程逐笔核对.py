"""从工程根目录执行。只读已有开发记录与代码，不连接设备。"""
from pathlib import Path
import json,hashlib,sys
root = Path.cwd()
mc = root / 'A_Eyes_Online/Main_Control'
lab = mc.parent / '联网链路测试'
jr = root / 'Big_idea/验证记录/整机联调'
cross = lab / '短路线导航/跨趟复认'
u,z = mc / 'wearable_session',mc / 'short_route'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

from statistics import median
from collections import Counter
base=root/'Big_idea/验证记录/受控走廊摆障/同源四图_B①'
four=base/'四线程实机'
def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
s=read(four/'summary.json')
assert s['opencv_threads']['requested']==s['opencv_threads']['actual']==4
def key(t):return t['session'],t['epoch'],t['seq']
def index(rows):
    groups={key(t):t for t in rows}
    assert len(groups)==len(rows)
    return groups
submitted=index([p for p in lines(four/'pairing.jsonl') if p['route_submitted']])
timing=index(lines(four/'timing.jsonl'))
delivered=index([r for r in lines(four/'route.jsonl') if 'group' in r])
assert set(timing)==set(submitted)
assert len(submitted)==s['cleanup']['stereo']['counts']['submitted']
assert set(delivered)=={k for k in timing if timing[k]['terminal']=='delivered'}
def summarize(row):
    return dict(n=len(row),median_ms=round(median(row)/1e6,3),max_ms=round(max(row)/1e6,3))
cases=[]
for k,r in timing.items():
    line=submitted[k]
    assert line['same_pair_delivered'] and line['four_paired'] and r['near_deadline_ns']==line['near_deadline_ns']
    assert r['near_withdrawn_ns']==line['near_withdrawn_ns'] and r['deadline_ns']==r['observed_ns']+900_000_000
    assert r['near_deadline_ns']==r['observed_ns']+500_000_000
    assert r['taken_ns']-r['enqueued_ns']==r['elapsed_ns']['queue']
    assert r['compute_end_ns']-r['compute_begin_ns']==r['elapsed_ns']['calculation']
    case=dict(seq=k[-1],terminal=r['terminal'],computed_ms=round(r['elapsed_ns']['calculation']/1e6,3),
              near_state=line['near_status'],route_state=None)
    if k in delivered:
        reply=delivered[k]
        at=r['parent_ns']
        assert at==reply['delivered_ns'] and line['group_id']==reply['group']['group_id']
        assert r['observed_ns']==reply['observed_ns'] and line['session']==reply['session']
        assert r['within_route_deadline']==(at<r['deadline_ns'])
        near_still_valid=(at<r['near_deadline_ns'] and
                (r['near_withdrawn_ns'] is None or at<r['near_withdrawn_ns']))
        assert near_still_valid==r['within_near_deadline']
        assert (line['joint']=='computed')==near_still_valid
        case.update(same_time=near_still_valid,route_state=reply['status'],reason=reply['reason'],
                    age_ms=round((at-r['observed_ns'])/1e6,3),
                    remaining_ms=round((r['near_deadline_ns']-at)/1e6,3))
    cases.append(case)
overlap=sum(1 for q in cases if q.get('same_time'))
assert s['pairing']['joint_computed']==overlap
stages={n:summarize([t['elapsed_ns'][n] for t in timing.values() if t['elapsed_ns'].get(n)!=None])
        for n in ('exposure_to_offer','queue','calculation','feature','after_feature','age_at_parent')}
out=dict(threads=4,submissions=len(submitted),returned=len(delivered),both_current=overlap,
    count_by_returned_state=Counter(q['route_state'] for q in cases if q['route_state']),
    obsolete_seq=[q['seq'] for q in cases if q['terminal']=='generation_processing'],
    withdrawn_before_route_return=[q['seq'] for q in cases if q.get('same_time') is False],
    missing_in_timing=len(set(submitted)-set(timing)),extra_in_timing=len(set(timing)-set(submitted)),
    matched_location_and_near=s['pairing']['joint_usable'],stage_costs=stages,details=cases,
    allfiles={k:sha(four/k) for k in ('summary.json','pairing.jsonl','route.jsonl','timing.jsonl')},
    movement_permission=False)
print(json.dumps(out,ensure_ascii=False,indent=2))

"""按 Orin 同一次并发回放的单调时钟，对照首个接近信号、停步和即时走向。"""
from pathlib import Path
import collections,json,math,bisect,statistics,hashlib,csv
root=Path(__file__).resolve().parents[5]
loc=root/'A_Eyes_Online/联网链路测试/短路线导航/双目惯性接入'
orun=root/'Big_idea/验证记录/受控走廊摆障/S2_双红外惯性恢复'
old=root/'联网链路测试/数据/20261128_111411_029fbccc_运动复验'
ref=root/'A_Eyes_Online/联网链路测试/盒端复验/佩戴运动估计_20261128/B2_侧拍参照.json'
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(ln) for ln in p.read_bytes().splitlines() if ln.strip()]

p=orun/'OpenVINS复接/并发复验'
m=lines(p/'逐帧位姿与方向.jsonl')
v=lines(p/'路线发布.jsonl')
s=read(p/'并发摘要.json')
lbl=read(ref)
assert not lbl['independent_holdout'] and not s['hardware_started']
assert s['temp_removed'] and all(x['rc']==0 and not x['remaining'] for x in s['exit_validation'].values())
assert len(v)==108 and len(m)==858
mo=[q['output_host_ns'] for q in m]
assert all(x<y for x,y in zip(mo,mo[1:]))
assert all(x['published_monotonic_ns']<y['published_monotonic_ns'] for x,y in zip(v,v[1:]))
assert all(x['source_capture']==lbl['capture_id'] and x['sensor_ns']==m[int(x['frame_id'])]['sensor_ns'] for x in v)
assert all(x['validity_deadline_host_ns']==x['replayed_observed_host_ns']+300_000_000 for x in m)
def available(r,t):
    return r['pose_status']=='tracked' and r['localized'] and r['direction_available'] and r['output_host_ns']<=t<r['validity_deadline_host_ns']
def assess(row):
    k=int(row['frame_id'])
    original=m[k]
    t=row['published_monotonic_ns']
    idx=bisect.bisect_right(mo,t)-1
    assert idx>=0 and mo[idx]<=t
    current=m[idx]
    lag=t-original['replayed_observed_host_ns']
    assert lag>=0 and row['route_deadline_ns']==row['received_monotonic_ns']+900_000_000
    return dict(source_frame=k,event=row['event'],edge=row['observed_approach'],
        checkpoint=row['landmark'],route_input_age_ms=round((t-row['received_monotonic_ns'])/1e6,3),
        route_on_time=t<row['route_deadline_ns'],from_exposure_ms=round(lag/1e6,3),
        same_frame_fresh=t<original['validity_deadline_host_ns'],same_frame_heading_valid=available(original,t),
        latest_frame=idx,latest_heading_age_ms=round((t-current['replayed_observed_host_ns'])/1e6,3),
        latest_heading_valid=available(current,t),
        equivalent_sensor_ns=original['sensor_ns']+lag)
visits=[assess(r) for r in v if r['event'] in ('start_confirmed','next_checkpoint_confirmed')]
assert [r['checkpoint'] for r in visits]==['mark_c','mark_b','mark_a','mark_b']
edges={}
for r in v:
    if r.get('preview_opportunity'):edges.setdefault(r['observed_approach'],assess(r))
phases=[b for a,b in zip(lbl['intervals'],lbl['intervals'][1:]) if a['kind'] in ('walk','walk_head_turn') and b['kind'] not in ('walk','walk_head_turn')]
assert len(edges)==len(phases)==3
for i,(k,phase) in enumerate(zip(edges,phases)):
    e=edges[k]
    e['reference_phase']=phase['kind']
    e['seconds_before_phase']=round((phase['start_ns']-e['equivalent_sensor_ns'])/1e9,4)
    visits[i+1]['seconds_after_phase']=round((visits[i+1]['equivalent_sensor_ns']-phase['start_ns'])/1e9,4)
out=dict(mode='same_device_concurrent_replay',first_approaches=edges,visits=visits,
         joint_same_frame_direction=sum(r['same_frame_heading_valid'] for r in edges.values()),
         joint_latest_heading=sum(r['latest_heading_valid'] for r in edges.values()),
         actual_new_capture=False,movement_permission=False,
         source={name:digest(p/name) for name in ('路线发布.jsonl','逐帧位姿与方向.jsonl','并发摘要.json')})
print(json.dumps(out,indent=2,ensure_ascii=False))

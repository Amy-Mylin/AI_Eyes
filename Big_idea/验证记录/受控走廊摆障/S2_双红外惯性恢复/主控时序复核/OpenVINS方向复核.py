"""两次 Orin 旧档复验的时间核对。侧拍只在回放完结后评分。无方向时不补值。"""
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

base=orun/'OpenVINS复接'
b2='B_7be29ec9'
raw=old/b2
label=read(ref)
assert not label['independent_holdout'] and label['capture_id']==b2
visual=read(loc.parent/'逐帧入口/B2_cached.summary.json')
manifest=digest(raw/'raw_sha256.json')
assert visual['input_sha256']['capture_manifest']==manifest
with (raw/'raw/cam0.csv').open(encoding='utf-8-sig') as fp: cam=list(csv.DictReader(fp))
def info(directory):
    meta=read(directory/'回放摘要.json')
    source=directory/'逐帧位姿与方向.jsonl'
    assert meta['input']['manifest_hash']==manifest and meta['output_sha256']==digest(source)
    assert not meta['hardware_started'] and meta['provenance']['timing_source']=='recorded_arrivals'
    a=lines(source)
    assert len(cam)==len(a)==858
    pub=[]
    valid=[]
    for item,stereo in zip(a,cam):
        assert (int(stereo['sensor_ns'])==item['sensor_ns'] and int(stereo['frame'])==
                item['original_left_frame']==item['original_right_frame'] and not item['movement_permission'])
        assert item['validity_deadline_host_ns']==item['replayed_observed_host_ns']+300_000_000
        lag=item['output_host_ns']-item['replayed_observed_host_ns']
        assert abs(lag-item['latency_ms']*1e6)<2
        pub.append(item['sensor_ns']+lag)
        xy=item['direction_xy']
        valid.append(bool(item['localized'] and item['pose_status']=='tracked' and item['direction_available']
                    and xy and abs(math.hypot(*xy)-1)<1e-4 and 0<=lag<300_000_000))
    assert all(x<y for x,y in zip(pub,pub[1:]))
    def end(i):return min(pub[i+1] if i+1<len(a) else 2**63,a[i]['sensor_ns']+300_000_000)
    def point(t):
        i=bisect.bisect_right(pub,t)-1
        return i if i>=0 and valid[i] and end(i)>t else None
    segments=[]
    for iv in label['intervals']:
        lo,hi=iv['start_ns'],iv['end_ns']
        duration=hi-lo
        active=sum(max(0,min(hi,end(i))-max(lo,pub[i])) for i in range(len(a)) if valid[i])
        counts=collections.Counter(r['reason'] for r,t in zip(a,pub) if lo<=t<hi)
        s=dict(action=iv['kind'],seconds=iv['side_s'],available_percent=round(active/duration*100,2),direction_ms=round(active/1e6,2),reasons=counts)
        if iv['kind']=='still':
            at_stop=point(lo)
            s.update(directly_after_walking=at_stop is not None,
                     last_active_to_ms=round((max([min(hi,end(i)) for i in range(len(a)) if valid[i]
                     and pub[i]<hi and end(i)>lo],default=lo)-lo)/1e6,2) if active else None)
        segments.append(s)
    common=[]
    for ev in visual['events']:
        stamp=ev['sensor_ns'];j=int(ev['frame_id'])
        assert a[j]['sensor_ns']==stamp
        t=ev['published_equivalent_sensor_ns']
        who=point(t)
        common.append(dict(frame=j,event=ev['event'],edge=ev['edge'],matching_motion_valid=valid[j],
            at_visual_result=who,overlap_same_frame=bool(valid[j] and t<end(j)),
            age_at_visual_ms=round((t-stamp)/1e6,3)))
    walking=[z for z in segments if z['action'] in ('walk','walk_head_turn')]
    return dict(source_hash=meta['output_sha256'],version=meta['provenance'],
        published=len(a),epochs=collections.Counter(x['epoch'] for x in a),pose_states=collections.Counter(x['pose_status'] for x in a),
        with_direction=sum(valid),p95_ms=meta['delay_p95_ms'],labeled_walk_only_percent=round(sum(z['direction_ms'] for z in walking)/sum((z['seconds'][1]-z['seconds'][0])*10 for z in walking),2),
        phases=segments,visual_events=common)
def compare():
    archive=info(base)
    current=info(base/'默认配置')
    for field in ('estimator_sha256','travel_code_sha256','heading_code_sha256'):
        assert archive['version'][field]==current['version'][field]
    return dict(scope='B2 archived input. Separate motion and place replays, no parallel live proof.',
        action=False,annotation_sha256=digest(ref),visual_digest=digest(loc.parent/'逐帧入口/B2_cached.summary.json'),
        recorded_config=archive,device_default=current)

def develop_metrics():
    # 只用侧拍已标走动的区间。角度沿用已封存的起点对齐，仅供开发诊断。
    rows=lines(base/'默认配置'/'逐帧位姿与方向.jsonl')
    assert {x['epoch'] for x in rows}=={1}
    ref_times=[x[0] for x in label['ground_bearings']]
    yaw=label['world_to_reference_yaw_deg']
    def nearest(t):
        i=bisect.bisect_left(ref_times,t)
        j=min((k for k in [i-1,i] if 0<=k<len(ref_times)),key=lambda k:abs(t-ref_times[k]))
        if abs(t-ref_times[j])<=75_000_000:return label['ground_bearings'][j][1]
    def q90(errors):
        elapsed=sum(w for err,w in errors)
        if elapsed==0:return None
        acc=0
        for err,w in sorted(errors):
            acc+=w
            if acc>=elapsed*.9:return round(err,3)
    total=valid=0
    angle_errors=[]
    by_segment=[]
    for iv in label['intervals']:
        if iv['kind'] not in ('walk','walk_head_turn','turn'):continue
        lo,hi=iv['start_ns'],iv['end_ns']
        total+=hi-lo
        seg=[]
        for i,r in enumerate(rows):
            t=r['sensor_ns']
            if not lo<=t<hi or not r['direction_available'] or r['pose_status']!='tracked' or not 0<=r['latency_ms']<=300:continue
            w=min(hi,rows[i+1]['sensor_ns'],t+150_000_000)-t
            valid+=w
            expected=nearest(t)
            if expected is None: continue
            err=abs((r['azimuth_deg']+yaw-expected+180)%360-180)
            angle_errors.append((err,w))
            seg.append((err,w))
        by_segment.append(dict(phase=iv['kind'],seconds=iv['side_s'],scored_s=round(sum(pair[1]for pair in seg)/1e9,4),approx_angle_p90_deg=q90(seg)))
    return dict(source_time_covered_pct=round(valid*100/total,3),annotated_s=round(total/1e9,4),
        angle_evaluable_s=round(sum(w for err,w in angle_errors)/1e9,4),approx_angle_p90_deg=q90(angle_errors),
        reference_yaw_deg=yaw,unverified=label['unverified'],by_segment=by_segment)

def check_yaw_reference():
    t=lines(base/'默认配置'/'逐帧位姿与方向.jsonl')
    with (old/'direction_followup/final_B/poses.csv').open(encoding='utf8') as f:
        previous=list(csv.DictReader(f))
    checks=[]
    for pt in label['anchor_checks']:
        if pt['yaw'] is None:continue
        i=pt['frame']
        assert t[i]['sensor_ns']==pt['sensor_ns']==int(previous[i]['sensor_ns'])
        q=[t[i]['pose'][k] for k in ('qx','qy','qz','qw')]
        p=[float(previous[i][k]) for k in ('qx','qy','qz','qw')]
        dot=abs(sum(x*y for x,y in zip(p,q)))/(math.hypot(*q)*math.hypot(*p))
        angle=math.degrees(2*math.acos(min(1.0,dot)))
        assert angle<.01
        checks.append(dict(frame=i,attitude_difference_deg=round(angle,6)))
    return checks
if __name__=='__main__':
    result=compare()
    result['anchor_crosscheck']=check_yaw_reference()
    result['current_offline_angle_check']=develop_metrics()
    for data in (result['recorded_config'],result['device_default']):
        entries=[r for r in data['phases'] if r['action'] in ('walk','walk_head_turn','turn')]
        data['published_coverage_all_walking_including_turns_pct']=round(sum(v['direction_ms'] for v in entries)/sum((v['seconds'][1]-v['seconds'][0])*10 for v in entries),2)
    print(json.dumps(result,ensure_ascii=False,indent=2))

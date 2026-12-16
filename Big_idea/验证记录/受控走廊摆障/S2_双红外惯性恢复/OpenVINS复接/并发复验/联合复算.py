"""本机只读复核 B2 并发数值，分别算发布时因果、同帧和原帧截止。"""
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math

D=Path(__file__).resolve().parent
MS=1_000_000
BASE='../../../../../../A_Eyes_Online/联网链路测试/短路线导航/逐帧入口/B2_cached.summary.json'
SIDE='../../../../../../A_Eyes_Online/联网链路测试/短路线导航/逐帧入口/box_published_score.json'


def read(p):
    return json.loads(p.read_bytes())


def rowfile(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def q(values,*,b3=False):
    s=sorted(values)
    return dict(n=len(s),median=s[(len(s)-1)//2],
        p95=s[int(.95*(len(s)-1)) if b3 else math.ceil(.95*len(s))-1],maximum=s[-1]) if s else dict(n=0)


def reflection(r,route_ns,route_frame):
    if r is None:return dict(status='no_published_frame')
    pub=r['output_host_ns']
    age=None if r['replayed_observed_host_ns'] is None else (route_ns-r['replayed_observed_host_ns'])/MS
    state=('unpublished' if pub>route_ns else
      'deadline_missing' if r['validity_deadline_host_ns'] is None else
      'expired' if route_ns>=r['validity_deadline_host_ns'] else
      'direction_unavailable' if not r['direction_available'] or not r['localized'] else 'valid')
    frame=r['original_left_frame']
    return dict(status=state,seq=frame,delta_frames=frame-route_frame,
        time_relation='same_frame' if frame==route_frame else 'later_source' if frame>route_frame else 'older_source',
        raw_sensor_ns=r['sensor_ns'],epoch=r['epoch'],reason=r['reason'],pose_status=r['pose_status'],
        publish_ns=pub,deadline_ns=r['validity_deadline_host_ns'],age_at_location_ms=age,
        available_direction_xy=r['direction_xy'] if state=='valid' else None)


def analyze():
    proof=read(D/'03_证据回收.json')['output']
    assert not proof['remaining'] and proof['restored'] and proof['temp_removed']
    for k,meta in proof['files'].items():
        assert (D/k).stat().st_size==meta['size'] and sha(D/k)==meta['sha256']
    s=read(D/'并发摘要.json')
    solo=read(D.parent/'默认配置/回放摘要.json')
    loc_base=read((D/BASE).resolve())
    assert s['default_preflight']==solo['default_preflight']
    assert s['vio']['input']['manifest_hash']==solo['input']['manifest_hash']
    assert s['vio']['provenance']['settings_sha256']==solo['provenance']['settings_sha256']
    assert s['vio']['provenance']['estimator_sha256']==solo['provenance']['estimator_sha256']
    assert s['route']['input_sha256']['package']==loc_base['input_sha256']['package']
    assert s['route']['input_sha256']['runner']==loc_base['input_sha256']['runner']
    assert all(v['rc']==0 and not v['remaining'] for v in s['exit_validation'].values())
    ff=rowfile(D/'双路实际供帧.jsonl')
    tr=rowfile(D/'路线发布.jsonl')
    vv=rowfile(D/'逐帧位姿与方向.jsonl')
    old_vv=rowfile(D.parent/'默认配置/逐帧位姿与方向.jsonl')
    assert len(ff)==len(vv)==len(old_vv)==858
    assert [x['frame'] for x in ff]==list(range(858))
    pub=[r['output_host_ns'] for r in vv]
    assert all(a<=b for a,b in zip(pub,pub[1:]))
    assert all(r['output_host_ns']>=min(f['vio_left_feed_ns'],f['vio_right_feed_ns'])
               for r,f in zip(vv,ff,strict=True))
    assert [r['sensor_ns'] for r in vv]==[r['sensor_ns'] for r in ff]==[r['sensor_ns'] for r in old_vv]
    start=s['origin_ns']
    raw_origin=s['first_original_host_ns']
    assert all(r['due_ns']==start+r['original_pair_host_ns']-raw_origin for r in ff)
    common=[(v['replayed_observed_host_ns'],old['replayed_observed_host_ns'])
            for v,old in zip(vv,old_vv,strict=True)
            if v['replayed_observed_host_ns'] is not None and old['replayed_observed_host_ns'] is not None]
    delta=Counter(a-b for a,b in common)
    assert len(delta)==1 and len(common)==858
    first_edges=set()
    joined=[]
    reused={}
    for r in tr:
        if r.get('frame_id') is None:continue
        frame=int(r['frame_id'])
        ft=ff[frame]
        assert ft['submitted'] and ft['sensor_ns']==r['sensor_ns']
        assert ft['due_ns']==r['route_due_ns']
        r_time=r['published_monotonic_ns']
        deadline=r['route_deadline_ns']
        if deadline is not None:
            received=r['received_monotonic_ns']
            assert deadline-received==900_000_000 and received<=r_time
        reached=r.get('event') in ('start_confirmed','next_checkpoint_confirmed') and r.get('landmark')
        edge=r.get('observed_approach')
        first_edge=r.get('preview_opportunity') and edge and edge not in first_edges
        if first_edge:first_edges.add(edge)
        if not (reached or first_edge):continue
        i=bisect_right(pub,r_time)-1
        latest=vv[i] if i>=0 else None
        # 另外约束走向输入不晚于地点所用原帧。后一张图的走向不填回旧地点结果。
        frame_bound=vv[min(i,frame)] if i>=0 else None
        same=vv[frame]
        result=dict(event='confirmed_visit' if reached else 'first_approach',
            name=r.get('landmark') if reached else edge,route_original_frame=frame,
            route_sensor_ns=r['sensor_ns'],route_publish_ns=r_time,route_deadline_ns=deadline,
            route_age_ms=(r_time-r['received_monotonic_ns'])/MS if deadline is not None else None,
            route_fresh=deadline is not None and r_time<deadline,
            latest_at_publication=reflection(latest,r_time,frame),
            no_later_source=reflection(frame_bound,r_time,frame),
            same_frame=reflection(same,r_time,frame))
        for k in ('latest_at_publication','no_later_source','same_frame'):
            v=result[k]
            if v['status']=='valid':
                assert v['publish_ns']<=r_time<v['deadline_ns']
        joined.append(result)
    assert all(x['no_later_source'].get('delta_frames',0)<=0 for x in joined)
    states=Counter(r['pose_status']for r in vv)
    directional=sum(r['direction_available'] for r in vv)
    assert states==s['vio']['states'] and directional==s['vio']['directional']
    assert all(v['movement_permission'] is False for v in vv)
    sequential=dict(vio_states=solo['states'],directional=solo['directional'],vio_age_p95=solo['delay_p95_ms'],
                    route_states=loc_base['status_counts'],route_latency=loc_base['latency_ms'])
    return dict(count=858,parallel_elapsed_s=(s['finished_ns']-start)/1e9,
        origin_ns=start,matched_originals=len(common),same_sensor_epoch_offset=next(iter(delta)),
        first_feeds_ms={k:(ff[0][k]-start)/MS for k in ('vio_left_feed_ns','vio_right_feed_ns','feed_ns')},
        first_route_vs_vio_pair_ms=(ff[0]['feed_ns']-ff[0]['vio_both_feed_ns'])/MS,
        vio_feed_lag_ms=q([(r['vio_both_feed_ns']-r['due_ns'])/MS for r in ff]),
        route_feed_lag_ms=q([(r['feed_ns']-r['due_ns'])/MS for r in ff]),
        route_lag_from_vio_ms=q([(r['feed_ns']-r['vio_both_feed_ns'])/MS for r in ff]),
        route_rejections=dict(Counter(r['reason'] for r in tr if r['status']=='rejected')),
        route=s['route'],vio=dict(states=states,directional=directional,p95=s['vio']['delay_p95_ms']),
        joined=joined,solo=sequential,separate_900ms_clock='original_route_queue_received',
        no_future_input_joint=sum(x['route_fresh'] and x['no_later_source']['status']=='valid' for x in joined),
        same_frame_joint=sum(x['route_fresh'] and x['same_frame']['status']=='valid' for x in joined),
        confirmed_visits=[x['name'] for x in joined if x['event']=='confirmed_visit'])


def side_timing(summary):
    """已存侧拍标注仅用于回放后估算发布先后，不进入算法。"""
    ref=(D/SIDE).resolve()
    legs=read(ref)['comparisons']['cached']['legs']
    observations=rowfile(D/'逐帧位姿与方向.jsonl')
    visits=[x for x in summary['joined'] if x['event']=='confirmed_visit']
    previews={x['name']:x for x in summary['joined'] if x['event']=='first_approach'}
    proof=[]
    for i,leg in enumerate(legs):
        near=previews.get(leg['leg'])
        visit=visits[i+1] if i+1<len(visits) else None
        def relative(result):
            if result is None:return None
            row=observations[result['route_original_frame']]
            assert row['sensor_ns']==result['route_sensor_ns']
            when=leg['side_phase_sensor_ns']-row['sensor_ns']+row['replayed_observed_host_ns']
            return (result['route_publish_ns']-when)/1e9
        lead=relative(near)
        proof.append(dict(leg=leg['leg'],side_phase_sensor_ns=leg['side_phase_sensor_ns'],
            side_phase_kind=leg['side_phase_kind'],solo_preview_lead=leg['preview_published_lead_s'],
            concurrent_preview_lead=-lead if lead is not None else None,
            concurrent_confirm_after=relative(visit)))
    return dict(scope='software_candidates_against_existing_side_timecode',
        input_sha256=sha(ref),hardware_heard=None,events=proof)


if __name__=='__main__':
    assert __debug__
    summary=analyze()
    payload=(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    path=D/'04_联合时序复算.json'
    if path.exists():assert path.read_bytes()==payload
    else:
        with path.open('xb')as f:f.write(payload)
    side=(json.dumps(side_timing(summary),ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    path=D/'05_原侧拍时标对照.json'
    if path.exists():assert path.read_bytes()==side
    else:
        with path.open('xb')as f:f.write(side)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

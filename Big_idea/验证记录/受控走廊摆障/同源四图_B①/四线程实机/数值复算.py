"""本机独立核对四线程一次执行。无 SDK、网络或原始现场内容。"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import statistics
from math import ceil
from itertools import groupby

D=Path(__file__).resolve().parent
PIN='9a51b24426ba45bcdfad49a315ec85a72220f0ac263c2b68929becfcaf9440b7'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def doc(n):
    f,=D.glob(f'{n:02d}_*.json')
    v=read(f)
    assert v['ssh_exitcode']==0 and not v['stderr']
    return v['output']


def lines(name):
    return list(map(json.loads,(D/(name+'.jsonl')).read_bytes().splitlines()))


def key(row):
    return tuple(row[n] for n in ('session','epoch','seq'))


def compare(a,b,expected):
    left,right=Counter(map(key,a)),Counter(map(key,b))
    dup=lambda counts:[k for k,v in counts.items() if v!=1]
    return dict(markers=len(a),timing_rows=len(b),expected=expected,
        duplicate_markers=dup(left),duplicate_times=dup(right),
        marker_only=sorted(left.keys()-right.keys()),timing_only=sorted(right.keys()-left.keys()),
        verified=left==right and not dup(left) and len(a)==len(b)==expected)


def ms(v):
    return None if v is None else round(v/1e6,6)


def describe(values):
    x=sorted(values)
    if not x:return dict(n=0)
    return dict(n=len(x),min=ms(x[0]),median=ms(statistics.median(x)),p95=ms(x[ceil(.95*len(x))-1]),max=ms(x[-1]))


def verify():
    if not __debug__:raise RuntimeError('请保留断言')
    machine,before,install,setup,cli,after,raw,final=map(doc,range(1,9))
    assert PIN==install['zip_sha256']==cli['package_sha256']==raw['package']==sha(D.parent/'负载计时/native_four_timed.zip')
    assert len(install['files'])==17 and all(install['files'].values())
    assert install['static_verified'] and install['preflight']['streams_started']==0
    assert before['ready'] and setup['ready'] and before['references']==final['references']
    assert setup['route_precheck']['step']==-1 and setup['route_precheck']['synthetic_text_only']
    assert setup['route_precheck']['feature_sets']==14 and setup['streams_started']==0
    assert all(setup[k]==v for k,v in after.items())
    assert final['restored'] and final['other_session_processes']==0 and all(final['compared'].values())
    previous=read(D.parent/'实机静置/02_温度锁权限与开发包.json')['output']
    assert all(before[k]==previous[k] for k in ('sdk','usb','video','references','boot','service','locks'))
    assert int(raw['ticket'])==cli['started_ns'] and len(raw['inventory'])==24
    for name,v in raw['proof'].items():
        assert sha(D/name)==v['sha256'] and (D/name).read_bytes()==v['content'].encode()
    s=read(D/'summary.json')
    assert s==cli['records'][-1] and cli['argv'][5:9]==['--seconds','10','--opencv-threads','4']
    assert cli['returncode']==1 and not cli['timed_out'] and not cli['outer_kill'] and not cli['stderr_bytes']
    assert s['opencv_threads']['requested']==s['opencv_threads']['actual']==4
    assert s['origin']=='device_rgbd' and s['boot_id']==machine['boot']==final['boot']
    assert not any(s[n] for n in ('forced','errors','output_authorized','movement_permission',
                                  'live_actionable','diagnostic_complete','joint_usable_verified'))
    c=s['cleanup']
    assert c['stopped'] and c['restored'] and c['before']==c['after']==after['settings']
    assert c['stereo']['joined'] and s['exitcode']==0 and s['exited']
    pairs,trace,route,changes=map(lines,('pairing','timing','route','changes'))
    st=c['stereo']['counts']
    quota=st['submitted']
    marked=[p for p in pairs if p['route_submitted']]
    audit=compare(marked,trace,quota)
    assert audit['verified'],audit
    assert not compare(marked[:-1],trace,quota)['verified']
    assert not compare(marked,trace[:-1],quota)['verified']
    assert not compare(marked,trace[:-1]+trace[:1],quota)['verified']
    assert [p['seq'] for p in pairs]==list(range(1,len(pairs)+1))
    assert len(set(v['group_id'] for v in pairs))==len(pairs)
    for x in pairs+route:
        assert all(x[k]==s['source'][k] for k in ('origin','session','boot_id','epoch','profile_sha256'))
        assert x['calibration_id']==setup['stereo_profile_sha256']
    accepted=[]
    last=None
    sampled=[]
    pair_rejects=Counter()
    for i,g in enumerate(pairs):
        payload={k:g[k] for k in ('kind','seq','origin','session','boot_id','epoch','profile_sha256',
            'calibration_id','native','missing','received_four','depth_minus_number',
            'depth_minus_global_ns','depth_minus_sensor_us')}
        assert hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()==g['group_id']
        assert g['received_four'] and all(n['present'] for n in g['native'].values())
        assert all(n['domain']=='timestamp_domain.global_time' for n in g['native'].values())
        if not g['same_pair_delivered']:
            last=None
            pair_rejects[g['reason']]+=1
            continue
        assert g['near_delivered'] and g['four_paired'] and g['basis']=='verified_offset'
        assert g['continuous']>=3 and i>=2
        for k in ('depth','left','right'):
            window=[v['native'][k] for v in pairs[i-2:i+1]]
            for a,b in zip(window,window[1:]):
                assert a['number']+1==b['number']
                assert 1e9<(b['global_ns']-a['global_ns'])*30<3e9
                assert 1e6<(b['sensor_us']-a['sensor_us'])*30<3e6
        for v in pairs[i-2:i+1]:
            d,l,r=(v['native'][k] for k in ('depth','left','right'))
            assert l['number']==r['number'] and d['number']-l['number']==g['offset']==1
            assert d['sensor_us']==l['sensor_us']==r['sensor_us']>0
            assert d['global_ns']==l['global_ns']==r['global_ns']>0
        assert abs(g['native']['depth']['global_ns']-g['native']['color']['global_ns'])<=35_000_000
        t=g['native']['left']['global_ns']
        if last is None or t-last>=500_000_000:
            sampled.append(key(g))
            last=t
        accepted.append(g)
    assert sampled==list(map(key,marked))
    assert len(accepted)==st['valid_pairs']==s['pairing']['matched_four']
    assert len(accepted)-len(sampled)==st['sample_skips']
    assert pair_rejects==s['pairing']['reasons']
    stretches=[]
    for ok,block in groupby(pairs,key=lambda r:r['same_pair_delivered']):
        if not ok:continue
        values=list(block)
        dt=values[-1]['native']['depth']['global_ns']-values[0]['native']['depth']['global_ns']
        stretches.append([values[0]['seq'],values[-1]['seq'],len(values),round((len(values)-1)*1e9/dt,5) if dt else None])
    near=[z for z in pairs if z['near_delivered']]
    assert len(near)==s['counts']['observation']
    ages=[q['near_delivered_ns']+500_000_000-q['near_deadline_ns'] for q in near]
    assert min(ages)>=0 and max(ages)==s['max_age_ns']<500_000_000
    assert not any(x.get('candidate_id') for x in changes)
    withdrawals=[x for x in changes if x['kind']=='withdraw']
    assert len(withdrawals)==s['counts']['withdraw']
    replies=[v for v in route if v.get('group') is not None]
    sent=[v for v in trace if v['terminal']=='delivered']
    receipt_audit=compare(sent,replies,len(sent))
    assert receipt_audit['verified']
    by_key={key(v):v for v in replies}
    periods={'exposure_to_frameset':('observed_ns','read_ns'),'frameset_to_offer':('read_ns','received_ns'),
       'exposure_to_offer':('observed_ns','received_ns'),'offer_to_enqueue':('received_ns','enqueued_ns'),
       'queue':('enqueued_ns','taken_ns'),'initialization':('init_begin_ns','init_end_ns'),
       'calculation':('compute_begin_ns','compute_end_ns'),'feature':('feature_begin_ns','feature_end_ns'),
       'after_feature':('feature_end_ns','compute_end_ns'),'result_wait':('produced_ns','polled_ns'),
       'transport':('polled_ns','parent_ns'),'age_at_parent':('observed_ns','parent_ns'),'total':('observed_ns','ended_ns')}
    events=[]
    overlaps=set()
    for e in trace:
        p=pairs[e['seq']-1]
        assert key(p)==key(e) and p['same_pair_delivered']
        assert e['deadline_ns']==e['observed_ns']+900_000_000 and e['near_deadline_ns']==p['near_deadline_ns']
        assert e['near_withdrawn_ns']==p['near_withdrawn_ns']
        assert e['generation']==sum(not x['four_paired'] for x in pairs[:e['seq']-1])
        d={k:e[b]-e[a] for k,(a,b) in periods.items() if a in e and b in e}
        assert d==e['elapsed_ns'] and min(d.values())>=0
        assert e['compute_begin_ns']<=e['feature_begin_ns']<=e['feature_end_ns']<=e['compute_end_ns']
        x=dict(seq=e['seq'],generation=e['generation'],terminal=e['terminal'],init=e['init'],
               feature_count=e['feature_count'],elapsed_ms={k:ms(v) for k,v in d.items()},
               near_status=p['near_status'])
        overlaps.update(z['seq'] for z in near if e['compute_begin_ns']<=z['near_delivered_ns']<e['compute_end_ns'])
        if e['terminal']=='generation_processing':
            assert key(e) not in by_key
            trigger=next(a for a in route if a['seq']>e['seq'] and
                a.get('group') is None and e['compute_begin_ns']<=a['produced_ns']<=e['compute_end_ns'])
            assert pairs[trigger['seq']-1]['reason']==trigger['reason']
            x.update(invalidated_at_seq=trigger['seq'],invalidation_reason=trigger['reason'])
        else:
            r=by_key[key(e)]
            y=r['group']
            assert r['source_capture']==r['session_id']==p['session'] and r['run_id']==p['boot_id']
            assert y['group_id']==p['group_id'] and y['four_paired']
            for side in ('left','right'):
                assert r[side+'_frame']==p['native'][side]['number']
                assert r[side+'_sensor_ns']==p['native'][side]['global_ns']
            for side in ('depth','color'):
                assert y[side+'_frame']==p['native'][side]['number'] and y[side+'_ms']==p['native'][side]['ms']
            assert all(e[k]==r[k] for k in ('observed_ns','received_ns','produced_ns','deadline_ns'))
            t=r['delivered_ns']
            assert e['parent_ns']==t and e['polled_ns']<=e['pipe_read_ns']<=t
            assert e['within_route_deadline']==(t<e['deadline_ns'])
            assert r['status']=='unlocated' and r['reason']=='no_route_position_evidence'
            assert r['route_revision']==setup['route_precheck']['revision']
            assert not any(r[k] for k in ('movement_permission','output_authorized','live_actionable','arrival_confirmed'))
            revoked=p['near_withdrawn_ns']
            alive=bool(p['near_delivered_ns']<=t<p['near_deadline_ns'] and (revoked is None or t<revoked))
            assert alive==e['within_near_deadline']
            assert p['joint']==('computed' if alive else 'visual_only')
            if not alive:
                cancellation=next(a for a in withdrawals if a['at_ns']==revoked)
                x.update(withdraw_seq=cancellation['seq'],withdraw_before_return_ms=ms(t-revoked))
            x.update(route_status=r['status'],near_valid_at_return=alive,route_on_time=t<r['deadline_ns'],
                     route_slack_ms=ms(r['deadline_ns']-t),near_time_slack_ms=ms(p['near_deadline_ns']-t))
        events.append(x)
    common=[r for r in events if r.get('route_on_time') and r.get('near_valid_at_return')]
    joint=s['pairing']
    assert len(common)==joint['joint_computed'] and not joint['joint_usable'] and not joint['joint_confirmed']
    assert sum(bool(r.get('route_on_time')) for r in events)==joint['visual_results']
    timing={k:describe([v['elapsed_ns'][k] for v in trace if k in v['elapsed_ns']]) for k in periods}
    assert all(x['n']==s['timing']['stages'][k]['n'] for k,x in timing.items())
    t0=s['start_ns']
    assert c['start_ns']==t0 and s['limit_ns']==t0+10_000_000_000
    elapsed={k:ms(c[k]-t0) for k in ('opened_ns','stop_request_ns','stop_return_ns','checked_ns')}
    elapsed.update(stop_duration=ms(c['stop_return_ns']-c['stop_request_ns']),
        worker_exit=ms(s['exit_checked_ns']-t0),cli_exit=ms(cli['exit_checked_ns']-t0),
        cli_total=ms(cli['exit_checked_ns']-cli['started_ns']),first_valid=ms(accepted[0]['near_delivered_ns']-t0))
    return dict(session=s['session'],opencv=s['opencv_threads'],submission_keys=audit,returned_keys=receipt_audit,
        group_id_checked=len(replies),received_four=len(pairs),paired=len(accepted),
        accepted_fraction=len(accepted)/len(pairs),rejects=pair_rejects,spans=stretches,near=s['counts'],
        near_frame_age_ms=describe(ages),max_near_processing_ms=ms(s['max_processing_ns']),
        near_during_compute=len(overlaps),near_during_compute_ms=describe([a for z,a in zip(near,ages) if z['seq'] in overlaps]),
        terminal=Counter(x['terminal'] for x in trace),init=Counter(x['init'] for x in trace),
        timing_ms=timing,per_submission=events,route_on_time=len(replies),same_time=len(common),
        same_time_near_status=Counter(x['near_status'] for x in common),joint_usable=0,confirmed=0,
        route_states=Counter(r['status'] for r in replies),stop_and_exit_ms=elapsed,
        joint_compute_complete=s['joint_compute_complete'],diagnostic_complete=s['diagnostic_complete'],
        cli_exitcode=cli['returncode'],restored=final['restored'],synthetic_task_only=True,
        sha256={f.name:sha(f) for f in sorted(D.iterdir()) if f.name[:2] in [f'{i:02d}' for i in range(1,9)]
                or f.name in set(raw['proof'])|{'数值复算.py'}})


if __name__=='__main__':
    check=verify()
    content=(json.dumps(check,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    dest=D/'09_逐笔独立复算.json'
    if dest.exists():
        assert dest.read_bytes()==content
    else:
        with dest.open('xb') as handle:handle.write(content)
    print(json.dumps({k:v for k,v in check.items() if k not in ('per_submission','sha256')},ensure_ascii=False))
    print(sha(dest))

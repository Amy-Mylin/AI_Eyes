"""只读实机静置数值件，重算配对、时效与收尾。只使用标准库。"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import statistics

D=Path(__file__).resolve().parent
PIN='e39dbe4de6d80a921639ba2e65afae99724ea9b580c33b55c82028c3a3baaa1d'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(n):
    p,=D.glob(f'{n:02d}_*.json')
    r=read(p)
    assert r['ssh_exitcode']==0 and not r['stderr']
    return r['output']


def lines(k):
    return list(map(json.loads,(D/k).read_bytes().splitlines()))


def ms(t):
    return round(t/1e6,6)


def describe(values):
    assert values
    return dict(n=len(values),min=ms(min(values)),median=ms(statistics.median(values)),
                p95=ms(sorted(values)[math.ceil(.95*len(values))-1]),max=ms(max(values)))


def check():
    if not __debug__:
        raise ValueError('保留断言')
    identity,pre,pkg,opts,cli,after,docs,final=map(load,range(1,9))
    p=D.parent/'同组修正/native_four.zip'
    assert sha(p)==pkg['zip_sha256']==cli['package_sha256']==docs['package']==PIN
    assert pre['ready'] and opts['ready'] and pkg['static_verified'] and pkg['preflight']['static_ok']
    assert pkg['preflight']['streams_started']==opts['streams_started']==after['streams_started']==0
    assert opts['route_precheck']['step']==-1 and not opts['route_precheck']['active']
    assert opts['route_precheck']['feature_sets']==14 and opts['route_precheck']['synthetic_text_only']
    assert all(opts[k]==v for k,v in after.items()) and pre['references']==final['references']
    assert final['restored'] and all(final['compared'].values()) and final['other_session_processes']==0
    assert cli['returncode']==1 and not cli['outer_kill'] and not cli['timed_out'] and not cli['stderr_bytes']
    assert int(docs['ticket'])==cli['started_ns'] and len(docs['inventory'])==22
    for k,v in docs['proof'].items():
        assert sha(D/k)==v['sha256'] and (D/k).read_bytes()==v['content'].encode()
    s=read(D/'summary.json')
    g=s['cleanup']
    assert cli['records'][-1]==s
    assert s['origin']=='device_rgbd' and s['boot_id']==identity['boot']==final['boot']
    assert g['stopped'] and g['restored'] and g['before']==g['after']==after['settings']
    assert g['stereo']['joined'] and s['exited'] and not s['forced'] and s['exitcode']==0 and not s['errors']
    assert s['rgbd_complete'] and s['source_diagnostic_complete'] and s['task_selected']
    assert not any(s[k] for k in ('output_authorized','live_actionable','movement_permission',
        'joint_compute_complete','joint_usable_verified','diagnostic_complete'))
    group=lines('pairing.jsonl')
    route=lines('route.jsonl')
    changes=lines('changes.jsonl')
    assert [x['seq'] for x in group]==list(range(1,len(group)+1))
    assert len(set(x['group_id'] for x in group))==len(group)
    for x in group+route:
        assert all(x[k]==s['source'][k] for k in ('origin','session','boot_id','profile_sha256','epoch'))
        assert x['calibration_id']==opts['stereo_profile_sha256']
    bindings=('origin','session','boot_id','epoch','profile_sha256','calibration_id')
    for x in group:
        y={k:x[k] for k in ('kind','seq',*bindings,'native','missing','received_four','depth_minus_number',
                             'depth_minus_global_ns','depth_minus_sensor_us')}
        assert hashlib.sha256(json.dumps(y,sort_keys=True,allow_nan=False).encode()).hexdigest()==x['group_id']
        assert x['received_four'] and all(t['present'] for t in x['native'].values())
        assert all(z['domain']=='timestamp_domain.global_time' for z in x['native'].values())
        if x['same_pair_delivered']:
            assert x['four_paired'] and x['near_delivered'] and x['near_delivered_ns']<x['near_deadline_ns']
            assert x['offset']==0 and x['basis']=='same_counter'
            assert x['depth_minus_global_ns'][:2]==x['depth_minus_sensor_us'][:2]==[0,0]
            assert abs(x['depth_minus_global_ns'][2])<=35_000_000
        else:
            assert abs(x['depth_minus_global_ns'][2])>35_000_000 and x['near_reason']=='pair_skew'
    good=[x for x in group if x['same_pair_delivered']]
    counts=Counter(x['near_status'] for x in good)
    assert len(good)==s['counts']['observation']==s['pairing']['paired_observations']
    assert all(s['counts'].get(k,0)==counts[k] for k in ('clear','blocked','unknown'))
    assert sum(x['kind']=='withdraw' for x in changes)==s['counts']['withdraw']
    assert all(x.get('candidate_id') is None for x in changes)
    rejects=Counter(x['reason'] for x in group if not x['four_paired'])
    assert rejects==s['pairing']['reasons']
    assert len(group)==s['pairing']['received_four']
    assert [x['seq'] for x in group if not x['four_paired']]==list(range(1,15))+[110]
    assert group[108]['native']['depth']==group[109]['native']['depth']
    assert group[110]['native']['depth']['number']==96
    runs=[]
    for x in good:
        if not runs or x['seq']!=runs[-1][-1]['seq']+1:runs.append([])
        runs[-1].append(x)
    assert s['pairing']['longest_continuous']==max(map(len,runs))
    spans=[]
    for r in runs:
        times=[row['near_delivered_ns'] for row in r]
        t=[row['native']['depth']['global_ns'] for row in r]
        spans.append(dict(first=r[0]['seq'],last=r[-1]['seq'],length=len(r),
            sensor_hz=round((len(r)-1)*1e9/(t[-1]-t[0]),4),
            near_spacing_ms=describe([b-a for a,b in zip(times,times[1:])])))
    ages={r['seq']:r['near_delivered_ns']-(r['near_deadline_ns']-500_000_000) for r in good}
    assert min(ages.values())>=0 and max(ages.values())==s['max_age_ns']
    assert all(r['status']=='rejected' and r['revoke_previous'] for r in route)
    returned=[r for r in route if r.get('group')]
    assert len(returned)==s['pairing']['same_group_delivered']
    assert all(s['pairing'][k]==0 for k in ('joint_computed','joint_usable','joint_confirmed','visual_results'))
    counters=g['stereo']['counts']
    submitted=[]
    last=None
    for r in group:
        if not r['four_paired']:
            last=None
            continue
        ns=r['native']['left']['global_ns']
        if last is None or ns-last>=500_000_000:
            submitted.append(r['seq'])
            last=ns
    assert len(submitted)==counters['submitted'] and len(good)-len(submitted)==counters['sample_skips']
    assert len(returned)==counters['reject/processing_timeout']
    latency=[]
    overlapping=set()
    for x in returned:
        row=group[x['seq']-1]
        assert x['seq'] in submitted and row['route_bound'] and row['same_pair_delivered']
        assert x['group']['group_id']==row['group_id'] and x['reason']=='processing_timeout'
        assert x['source_capture']==x['session_id']==s['session'] and x['run_id']==s['boot_id']
        assert x['left_sensor_ns']==row['native']['left']['global_ns']
        assert x['right_sensor_ns']==row['native']['right']['global_ns']
        assert x['group']['depth_frame']==row['native']['depth']['number']
        assert x['group']['color_frame']==row['native']['color']['number']
        obs,received,produced,delivered=(x[k] for k in ('observed_ns','received_ns','produced_ns','delivered_ns'))
        due=x['deadline_ns']
        assert obs<=received<due==obs+900_000_000<=produced<=delivered
        assert row['near_deadline_ns']<=produced
        others=[r['seq'] for r in good if received<=r['near_delivered_ns']<produced]
        overlapping.update(others)
        latency.append(dict(seq=x['seq'],input_age_ms=ms(received-obs),received_to_produced_ms=ms(produced-received),
            produced_to_parent_ms=ms(delivered-produced),age_at_parent_ms=ms(delivered-obs),
            expired_before_parent_ms=ms(produced-due),other_near_deliveries=len(others)))
    origin=s['start_ns']
    assert origin==g['start_ns'] and s['limit_ns']==origin+10_000_000_000
    times=dict(opened=ms(g['opened_ns']-origin),first_valid_near=ms(good[0]['near_delivered_ns']-origin),
               last_valid_near=ms(good[-1]['near_delivered_ns']-origin),
               request=ms(g['stop_request_ns']-origin),stop_return=ms(g['stop_return_ns']-origin),
               stop_duration=ms(g['stop_return_ns']-g['stop_request_ns']),
               options_checked=ms(g['checked_ns']-origin),worker_exit_checked=ms(s['exit_checked_ns']-origin),
               cli_exit_checked=ms(cli['exit_checked_ns']-origin),cli_total=ms(cli['exit_checked_ns']-cli['started_ns']))
    return dict(session=s['session'],real_stationary=True,one_shot=True,actual_user_request=False,
        timing_ms=times,groups=len(group),paired=len(good),groups_rejected=rejects,
        fraction=len(good)/len(group),valid_spans=spans,near=counts,near_age_ms=describe(list(ages.values())),
        near_max_processing_ms=ms(s['max_processing_ns']),overlap_count=len(overlapping),
        overlap_near_age_ms=describe([ages[n] for n in overlapping]),submitted_recomputed=submitted,
        pending_dropped=counters['dropped_pending'],untagged_remainder=len(submitted)-len(returned)-counters['dropped_pending'],
        route_timeouts=latency,route_return_age_ms=describe([r['delivered_ns']-r['observed_ns'] for r in returned]),
        summary=s['pairing'],restored=final['restored'],cli_rc=cli['returncode'],
        sha256={f.name:sha(f) for f in sorted(D.iterdir()) if f.name[:2] in [f'{i:02d}' for i in range(1,9)]
                or f.name in set(docs['proof'])|{'数值复算.py'}})


if __name__=='__main__':
    result=check()
    payload=(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    path=D/'09_逐组独立复算.json'
    if path.exists():
        assert path.read_bytes()==payload
    else:
        with path.open('xb') as output:output.write(payload)
    print(json.dumps({k:v for k,v in result.items() if k!='sha256'},ensure_ascii=False,indent=2))
    print(sha(path))

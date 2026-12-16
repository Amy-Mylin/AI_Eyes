"""只用已封存的数值证据，从原时标复算四路共同窗和连续段。"""
from hashlib import sha256
from pathlib import Path
import json

D=Path(__file__).resolve().parent
NS=10**9
NAMES=('gyro','accel','left','right')


def read(n):
    return json.loads((D/n).read_bytes())


def wrapper(n):
    a=read(n)
    assert a['ssh_exitcode']==0 and not a['stderr']
    return a['output']


def bands(seq,limit,number,stamp,host):
    runs=[]
    for v in seq:
        if v[-1]!='Global Time':
            runs.append([])
            continue
        if not runs or not runs[-1]:
            runs.append([v])
        else:
            o=runs[-1][-1]
            if (number(v)==number(o)+1 and 0<stamp(v)-stamp(o)<=limit
                    and 0<host(v)-host(o)<=limit*10**6):
                runs[-1].append(v)
            else:
                runs.append([v])
    return [v for v in runs if v]


def verify():
    assert __debug__
    compiled=wrapper('02_隔离编译及同机核验.json')
    launch=wrapper('05_正式执行回执.json')
    f=wrapper('06_原态与原件.json')
    m=read('metadata.json')
    result=read('protected_result.json')
    assert launch['result']==result and compiled['setup']['usb']==f['after']['usb']
    assert f['independent_camera']['device']['sensors']['Stereo Module']['emitter_enabled']==1
    assert not f['private_processes'] and f['after']['fuser']['free']
    assert f['after']['service']==compiled['setup']['service']
    assert f['after']['acl']==compiled['setup']['acl']
    assert all(x['free'] for x in f['after']['locks'])
    for n,a in f['proof'].items():
        assert sha256((D/n).read_bytes()).hexdigest()==a['sha256']
    assert m['runtime']['api']==25801
    assert read('acl_guard.json')['restored'] and read('acl_guard.json')['emitter_verified']
    assert read('emitter_before.json')['value']==1
    assert m['options_before']==m['options_after'] and m['options_restored']
    four_stage_keys=('motion_stop','video_stop','motion_close','video_close')
    assert all(m.get(k) is True for k in four_stage_keys)
    assert m.get('stop_ok') is None and m.get('close_ok') is None
    assert not result['restored'] and not result['assessment']['candidate_pass']
    assert result['acl_restored'] and result['emitter_verified'] and result['guardian_rc']==0
    assert result['guard']['returncode']==0 and not result['guard']['forced_ns']
    assert not result['guard']['stop_signal_ns'] and not result['errors']
    assert len(m['rows'])==sum(m['counts'])
    for row in m['rows']:
        assert len(row)==5 and type(row[0]) is int and 0<=row[0]<4 and row[1]>=m['start_ns']
    groups=[sorted((v for v in m['rows'] if v[0]==i),key=lambda r:r[1]) for i in range(4)]
    assert [len(x) for x in groups]==m['counts']
    readiness=m.get('common_start_ns')
    hi=readiness+60*NS if readiness else None
    stats={}
    startup_clock_jumps={}
    out=result['assessment']
    for i,g in enumerate(groups):
        longest=max(bands(g,20 if i<2 else 100,lambda r:r[2],lambda r:r[3],lambda r:r[1]),
                    key=lambda b:b[-1][1]-b[0][1],default=[])
        first=g[0] if g else None
        last=g[-1] if g else None
        span=(longest[-1][1]-longest[0][1])/NS if longest else 0
        q=out['streams'][NAMES[i]]
        prefix=[(a,b) for a,b in zip(g,g[1:]) if readiness and b[1]<readiness]
        startup_clock_jumps[NAMES[i]]=[
            dict(frame_before=a[2],frame_after=b[2],source_gap_ms=b[3]-a[3],
                 host_gap_ms=(b[1]-a[1])/1e6,domain_before=a[4],domain_after=b[4],
                 from_start_ms=(b[1]-m['start_ns'])/1e6)
            for a,b in prefix if abs((b[3]-a[3])-(b[1]-a[1])/1e6)>20]
        stats[NAMES[i]]=dict(raw=len(g),first_ms=(first[1]-m['start_ns'])/1e6 if first else None,
            last_ms=(last[1]-m['start_ns'])/1e6 if last else None,all_longest_continuous_s=span,
            common_count=q['common_samples'],common_source_hz=q['common_source_hz'],
            max_host_gap_ms=q['max_host_gap_ms'],max_sensor_gap_ms=q['max_sensor_gap_ms'],
            max_frame_gap=q['frame_gaps'],regressions=q['frame_repeats_or_regressions'],domains=q['domain'],
            verified_60=q['valid'])
        if hi:
            assert q['common_samples']==sum(readiness<=r[1]<hi for r in g)
            if q['valid']:assert span>=60
    left={(v[2],v[3]):v for v in groups[2] if v[-1]=='Global Time'}
    right={(v[2],v[3]):v for v in groups[3] if v[-1]=='Global Time'}
    first=max((groups[1][0][1] if groups[1] else 0),0)
    timing={k:(v-m['start_ns'])/1e6 for k,v in m['events'].items()}
    timing.update(stop_request=(m['stop_request_ns']-m['start_ns'])/1e6,
                  stop_return=(m['stop_return_ns']-m['start_ns'])/1e6,
                  close_return=(m['close_return_ns']-m['start_ns'])/1e6,
                  native_exit=(result['guard']['exit_checked_ns']-m['start_ns'])/1e6,
                  wrapper_exit=(launch['exit_ns']-m['start_ns'])/1e6)
    if first:
        assert {NAMES[i]:sum(first<=r[1]<first+2_200_000_000 for r in groups[i])
                for i in range(4)}==out['first_2p2s']
    if hi:
        common_pairs=sum(readiness<=max(left[k][1],right[k][1])<hi for k in left.keys()&right.keys())
        assert common_pairs==out['ir_pairs_in_common']
    return dict(streams=stats,timing_ms=timing,startup_clock_jumps=startup_clock_jumps,
        ready_ms=(readiness-m['start_ns'])/1e6 if readiness else None,
        original_result=out['candidate_pass'],physical_exit=launch['returncode'],
        raw_restored_flag=result['restored'],independent_restored=True,
        full_common_60=out['full_common_60'] and all(v['verified_60'] for v in stats.values()),
        first_2p2s=out['first_2p2s'],ir_pairs=out['ir_pairs_in_common'],
        first_imu_ms=(out['first_imu']-m['start_ns'])/1e6 if out['first_imu'] else None,
        first_ir_ms=(out['first_ir']-m['start_ns'])/1e6 if out['first_ir'] else None,
        first_pair_ms=(out['first_raw_pair'][0]-m['start_ns'])/1e6 if out['first_raw_pair'] else None,
        reason=out['reason'],metadata=sha256((D/'metadata.json').read_bytes()).hexdigest())


if __name__=='__main__':
    assert __debug__
    result=verify()
    output=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    dest=D/'07_独立复算.json'
    if dest.exists():
        assert dest.read_bytes()==output.encode()
    else:
        with dest.open('xb') as f:f.write(output.encode())
    print(output)

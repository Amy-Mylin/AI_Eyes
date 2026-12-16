"""复算 Orin 已归档软件结果，不连接、加载或启动任何设备。"""
from pathlib import Path
import hashlib
import json

D=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(n):
    file,=D.glob(f'{n:02d}_*.json')
    a=json.loads(file.read_bytes())
    assert not a['ssh_exitcode'] and not a['stderr']
    return a['output']


def verify():
    if not __debug__:raise ValueError('需要断言')
    for name,h in json.loads((D/'00_电脑版封存.json').read_bytes()).items():
        assert sha(D.parent/name)==h
    a,b,c,d,f=map(get,range(1,6))
    assert a['boot']==f['boot'] and all(f['environment_same'].values())
    assert b['hash']==f['package']==d['package']==sha(D.parent/'silent_four.zip')
    assert not b['code'] and b['proof']['gi_available'] and not b['proof']['real_invoked']
    assert not c['rc'] and not d['diagnostics'] and d['returncode']==0 and not d['forced']
    assert d['unchanged'] and f['files_unchanged'] and not f['related_processes']
    assert all(d['stats'][k]==0 for k in ('driver_mapped','device_fds','remaining'))
    e=d['evidence']
    assert not e['driver_imported'] and set(e['version']['available'])=={'staticelements','app','coreelements'}
    tests=e['proof']['synthetic']
    assert len(tests)==5 and len({v['source']['session'] for v in tests})==5
    assert e['proof']['player_instances']==1 and e['proof']['backend']=='gstreamer_fakesink'
    assert all(v['muted'] and v['no_target'] and v['no_external_process'] for v in e['calls'])
    assert sum(v['op']=='__init__' for v in e['calls'])==1
    result=[]
    for case in tests:
        scenario=case['scenario']
        start,end=[v[2] for v in e['cases'] if v[0]==scenario]
        calls=[x for x in e['calls'] if start<=x['at']<=end]
        logs=case['events']
        assert case['source']['origin']=='synthetic_test' and not case['forced'] and case['exited']
        assert not case['output_authorized'] and not case['movement_permission'] and not case['hardware_started']
        assert all(not l['kind'].startswith('completed') for l in logs)
        opens=[x for x in logs if x['kind']=='shadow_open']
        row=dict(scenario=scenario,begin_ns=start,end_ns=end,duration_ms=(end-start)/1e6,
                 reason=case['stop_reason'],segments=[],same_group=case['identity'])
        for o in opens:
            rid='shadow_'+o['candidate_id']
            assert o['clip_bytes']==48480 and case['source']['session'] in rid
            before,=[v for v in calls if v['op']=='clear' and v['phase']=='call' and v['rid']==rid]
            pushes=[v for v in calls if v['op']=='push' and v['phase']=='return' and v['rid']==rid]
            cancel,=[x for x in logs if x['kind']=='cancel' and x['candidate_id']==o['candidate_id']]
            h=[h for h in e['handoffs'] if o['at_ns']<=h[0]<=cancel['at_ns']]
            assert pushes and len(pushes)*1920==before['submitted'] and all(x['at']<=cancel['at_ns'] for x in pushes)
            assert len(h)*1920==before['rendered'] and all(x[1]==1920 and x[2]==40_000_000*i for i,x in enumerate(h))
            assert cancel['queue_cleared'] and cancel['cancel_pending'] and not cancel['completed_before_cancel']
            assert len(pushes)==len(h)+1
            row['segments'].append(dict(open_seq=o['seq'],open_ns=o['at_ns'],cancel_ns=cancel['at_ns'],
                reason=cancel['reason'],submitted=len(pushes),received=len(h),last_handoff_ns=h[-1][0],
                clear_call_ns=before['at'],pending_removed=len(pushes)-len(h)))
        if scenario=='expired':
            t=next(x for x in case['timing'] if x['terminal']=='expired')
            seg=row['segments'][0]
            assert t['compute_begin_ns']<seg['open_ns']<seg['cancel_ns']<t['compute_end_ns']
            row['relative_ms']={n:(v-t['compute_begin_ns'])/1e6 for n,v in
                [('open',seg['open_ns']),('cancel',seg['cancel_ns']),('work_end',t['compute_end_ns'])]}
        result.append(row)
    all_segments=[x for r in result for x in r['segments']]
    assert len(e['handoffs'])==sum(x['received'] for x in all_segments)
    assert all(sum(x['open_ns']<=h[0]<=x['cancel_ns'] for x in all_segments)==1 for h in e['handoffs'])
    assert sum(x['submitted'] for x in all_segments)==sum(v['op']=='push' and v['phase']=='return' for v in e['calls'])
    return dict(bundle=d['package'],version=e['version'],proof=sha(D/'04_真实GI五场景原始数值.json'),
        cases=result,submitted=sum(v['submitted'] for v in all_segments),
        handoff=len(e['handoffs']),handoff_bytes=sum(v[1] for v in e['handoffs']),
        late_handoffs=0,post_cancel_pushes=0,completed=0,elapsed_ms=(d['end_ns']-d['start_ns'])/1e6,
        process_checks=d['stats'],released=f['at'])


if __name__=='__main__':
    v=verify()
    path=D/'06_实际提交和接收复核.json'
    payload=(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    if path.exists():assert path.read_bytes()==payload
    else:
        with path.open('xb') as f:f.write(payload)
    print(v['submitted'],v['handoff'],sha(path))

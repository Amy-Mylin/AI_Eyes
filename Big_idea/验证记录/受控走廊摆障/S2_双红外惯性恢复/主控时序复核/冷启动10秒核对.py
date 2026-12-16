"""只读核对拔插前后的设备身份、单次惯性样本和收尾。运行时不连接设备。"""
from pathlib import Path
import hashlib
import json
from collections import Counter

root = Path(__file__).resolve().parents[1]
p = root / '冷启动纯惯性/实机恢复'
def read(name):
    return json.loads((p / name).read_bytes())

def receipt(prefix):
    q, = p.glob(prefix + '_*.json')
    return read(q.name)['output']

def digest(name):
    return hashlib.sha256((p / name).read_bytes()).hexdigest()

before = read('before.json')
pre, post, aborted, ran, final = [receipt(i) for i in ('08','11','12','13','14')]
assert not pre['result']['applied_acl'] and pre['result']['streams_started'] == 0
assert not aborted['run_files'] and aborted['returncode'] != 0
assert ran['returncode'] == 0 and not ran['timeout']
assert final['hashes']['before.json'] == digest('before.json') == pre['baseline_sha256']
assert final['hashes']['imu_once'] == before['binary_sha256'] == receipt('04')['binary_sha256']
assert final['hashes']['original_sdk'] == receipt('04')['library_sha256']
assert final['hashes']['protected_once.py'] == pre['sha256']
result = read('result.json')
assert ran['result'] == result
new = result['target']
old = before['target']
assert all(old[k] == new[k] for k in ('port','bus','boot'))
assert old['address'] == post['old_address'] != post['new_address'] == new['address']
assert new['node_inode'] != old['node_inode']
assert post['preflight']['ready'] and not post['preflight']['applied_acl']
assert all(final['equal'].values()) and not final['remaining'] and final['after']['fuser']['free']
assert all(k['free'] for k in final['after']['locks'])
assert result['restored'] and result['acl_restored'] and read('acl_guard.json')['restored']
assert not result['errors'] and not result['guard']['forced_ns'] and result['guard']['returncode'] == 0
assert not result['guard']['stop_signal_ns']
for name, meta in final['proof'].items():
    if name != 'protected_result.json':
        assert digest(name) == meta['sha256']
    else:
        assert json.loads(meta['contents']) == result
d = read('metadata.json')
assert not d['anomalies'] and not d['errors'] and d['attribute_failures'] == 0
assert all(d[k] for k in ('close_ok','stop_ok','options_restored','same_device'))
assert d['before'] == d['after'] and all(x['active']==0 for x in d['after'].values())
t0 = d['start_ns']
assert d['reason'] == 'limit' and 10 <= (d['stop_request_ns']-t0)/1e9 < 10.1
assert all(len(l)==5 and l[0] in ('gyro','accel') and t0<=l[1]<t0+10**10 for l in d['rows'])
counts = Counter(l[0] for l in d['rows'])
assert counts == d['classified_entries']
summary = {}
for kind,freq in [('gyro',200),('accel',250)]:
    rows = sorted([v for v in d['rows'] if v[0] == kind],key=lambda v:v[1])
    assert {v[4] for v in rows} == {'Global Time'}
    assert all(y[2]==x[2]+1 for x,y in zip(rows,rows[1:]))
    sg=[b[3]-a[3] for a,b in zip(rows,rows[1:])]
    hg=[(b[1]-a[1])/1e6 for a,b in zip(rows,rows[1:])]
    assert min(sg)>0 and min(hg)>=0 and max(sg)<=20 and max(hg)<=20
    hz=1000*(len(rows)-1)/(rows[-1][3]-rows[0][3])
    assert abs(hz-freq)<=.02*freq
    first=(rows[0][1]-t0)/1e6
    tail=(t0+10**10-rows[-1][1])/1e6
    assert first<500 and 0<tail<=20
    norms=d['norms'][kind]
    assert norms['finite']==len(rows) and not norms['nonfinite']
    assert (norms['max']<.05 if kind=='gyro' else 9.51<=norms['mean']<=10.11)
    summary[kind]=dict(n=len(rows),hz=round(hz,4),first_ms=round(first,4),end_gap_ms=round(tail,4),
           max_sensor_ms=round(max(sg),5),max_host_ms=round(max(hg),5),missed_frame_numbers=0,
           norm_min_mean_max=[round(norms[k],6) for k in ('min','mean','max')])
out=dict(scope='single_static_imu_window_only',metadata_sha256=digest('metadata.json'),
    same_host_boot_and_port=True,enumeration=[old['address'],new['address']],
    operator_communication_utc8={'unplug_confirmed_timer_started':'22:17:37','replug_requested_after':'22:18:22',
    'replug_confirmed_by':'22:19:06','device_power_continuity_measured':False},
    before_launch_error_no_capture=True,application_callback_entries=d['application_entries'],
    in_window_samples=len(d['rows']),streams=summary,run_times_ms={k:round((d[k]-t0)/1e6,3)
    for k in ('start_return_ns','stop_request_ns','stop_return_ns','close_return_ns')},
    global_time=True,original_status_restored=True,with_infrared_tested_in_this_window=False)
print(json.dumps(out,ensure_ascii=False,indent=2))

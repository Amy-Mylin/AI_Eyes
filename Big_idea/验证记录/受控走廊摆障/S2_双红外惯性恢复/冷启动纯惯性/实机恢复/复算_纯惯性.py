"""只用电脑端本轮数值归档，复算纯惯性冷启动测量和恢复。"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def wrapped(name):
    doc = read(name)
    assert doc['ssh_exitcode'] == 0 and not doc['stderr']
    return doc['output']


def run():
    assert __debug__
    base = read('before.json')
    pre = wrapped('11_插回新节点零流核验.json')
    first_command = wrapped('12_唯一正式执行回执.json')
    real_command = wrapped('13_保留登录环境正式执行回执.json')
    final = wrapped('14_独立恢复核对与盒端原件.json')
    raw = read('metadata.json')
    result = read('result.json')
    assert first_command['returncode'] == 2 and not first_command['run_files']
    assert 'connect to bus' in first_command['stderr']
    assert not pre['preflight']['streams_started'] and pre['preflight']['ready']
    assert base['target']['boot'] == pre['state']['boot'] == real_command['boot'] == final['after']['boot']
    assert pre['old_address'] == base['target']['address'] == 2
    assert pre['new_address'] == result['target']['address'] == 3
    assert base['target']['port'] == pre['state']['usb']['port'] == final['after']['usb']['port']
    assert pre['pins'] == final['hashes'] and all(final['equal'].values()) and final['remaining'] == 0
    assert real_command['result'] == result
    for name, entry in final['proof'].items():
        file = HERE / ('result.json' if name == 'protected_result.json' else name)
        contents = file.read_bytes()
        assert len(contents) == entry['bytes']
        assert sha256(contents).hexdigest() == entry['sha256'] and contents == entry['contents'].encode()
    assert result['started'] and result['restored'] and result['acl_restored']
    assert result['guardian_rc'] == result['guard']['returncode'] == real_command['returncode'] == 0
    assert not result['errors'] and not result['guard']['forced_ns'] and not real_command['timeout']
    assert read('acl_guard.json') == dict(applied=True,restored=True,exit_reason='parent_closed_or_done',errors=[])
    assert read('acl_before.json')['target'] == result['target']
    assert read('acl_before.json')['acl'].splitlines() == [*final['after']['acl'], '']
    assert raw['runtime']['api'] == 25801 and raw['before'] == raw['after'] and raw['options_restored']
    assert all(s['active'] == 0 for s in raw['after'].values())
    assert raw['stop_ok'] and raw['close_ok'] and not raw['errors'] and not raw['anomalies']
    assert raw['usb_transport'] is raw['hid_private_status'] is None
    start = raw['start_ns']
    stop = raw['stop_request_ns']
    assert read('start_attempt.json')['ns'] <= start < raw['start_return_ns'] < stop
    assert 10_000_000_000 <= stop-start <= 10_100_000_000
    assert stop < raw['stop_return_ns'] < raw['close_return_ns'] < result['guard']['exit_checked_ns']
    names = sorted(raw['classified_entries'])
    assert names == ['accel','gyro']
    assert Counter(x[0] for x in raw['rows']) == raw['classified_entries']
    metrics = {}
    for name, nominal in [('gyro',200),('accel',250)]:
        rows = sorted([r for r in raw['rows'] if r[0] == name],key=lambda row: row[1])
        assert [v[2] for v in rows] == list(range(1, len(rows)+1))
        assert all(start <= row[1] < start + 10_000_000_000 and row[4]=='Global Time' for row in rows)
        sensor_gap = [b[3]-a[3] for a,b in zip(rows,rows[1:])]
        host_gap = [(b[1]-a[1])/1e6 for a,b in zip(rows,rows[1:])]
        hz = (len(rows)-1)*1000/(rows[-1][3]-rows[0][3])
        tail = (start + 10_000_000_000-rows[-1][1])/1e6
        first = (rows[0][1]-start)/1e6
        assert nominal*.98 <= hz <= nominal*1.02 and 0 < min(sensor_gap) <= max(sensor_gap) <=20
        assert 0 < min(host_gap) <= max(host_gap) <= 20 and tail <= 20 and first < 500
        assert rows[-1][1]-rows[0][1]>=9_000_000_000 and rows[0][1]>=raw['start_return_ns']
        online = result['assessment']['streams'][name]
        assert len(rows) == online['rows'] and hz == online['source_hz']
        assert max(host_gap) == online['max_host_gap_ms'] and max(sensor_gap) == online['max_sensor_gap_ms']
        norm = raw['norms'][name]
        assert norm['finite']==len(rows) and norm['nonfinite']==0
        assert norm['max']<.05 if name=='gyro' else 9.51<=norm['mean']<=10.11
        metrics[name]=dict(samples=len(rows),sensor_hz=hz,max_sensor_gap_ms=max(sensor_gap),
            max_host_gap_ms=max(host_gap),first_delay_ms=first,last_delay_ms=(rows[-1][1]-start)/1e6,
            tail_ms=tail,domain='Global Time',missing_frame_numbers=0,norm=norm)
    overlap_ns=min(x['last_delay_ms'] for x in metrics.values())-max(x['first_delay_ms'] for x in metrics.values())
    assert result['assessment']['cold_diagnostic_pass'] and result['assessment']['full_window']
    return dict(passed=True,streams=metrics,overlap_ms=overlap_ns,raw_callbacks=raw['application_entries'],
        classified=sum(raw['classified_entries'].values()),physical_stop_request_ms=(stop-start)/1e6,
        stop_return_ms=(raw['stop_return_ns']-start)/1e6,close_return_ms=(raw['close_return_ns']-start)/1e6,
        native_exit_ms=(result['guard']['exit_checked_ns']-start)/1e6,
        supervisor_exit_ms=(real_command['exit_ns']-start)/1e6,restored=final['equal'],
        metadata_sha256=final['proof']['metadata.json']['sha256'],result_sha256=final['proof']['protected_result.json']['sha256'])


if __name__=='__main__':
    evidence=run()
    path=HERE/'15_冷启动独立复算.json'
    data=json.dumps(evidence,ensure_ascii=False,indent=2)+'\n'
    if path.exists():
        assert path.read_bytes()==data.encode()
    else:
        with path.open('xb') as f:f.write(data.encode())
    print('PASS',evidence['metadata_sha256'],sha256(data.encode()).hexdigest())

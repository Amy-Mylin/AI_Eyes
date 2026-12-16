"""用封存原帧号和时标核对这三趟。只在本机运行。"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
ROOT=D.parents[4]
CODE=ROOT/'A_Eyes_Online/联网链路测试/受控走廊/S2固定足位/双红外惯性恢复/双红外惯性60秒/汇总修正'
CHANNELS=('gyro','accel','left','right')
NS=1_000_000_000


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def wrapper(name):
    r=read(D/name)
    assert not r['ssh_exitcode'] and not r['stderr']
    return r['output']


def ms(value):
    return round(value/1e6,6)


def verify_round(i,baseline,summarize):
    directory=D/f'第{i}趟'
    proof=read(directory/'数值文件指纹.json')
    assert all(digest(directory/n)==v['sha256'] and (directory/n).stat().st_size==v['size']
               for n,v in proof.items())
    receipt=read(directory/'receipt.json')
    orig=read(directory/'protected_result.json')
    native=read(directory/'metadata.json')
    assert receipt['round']==i and receipt['result']==orig and receipt['exitcode']==0
    assert receipt['recovery'] and not receipt['remaining'] and receipt['pass_round']
    keys=('boot','usb','locks','service','acl','aer','ext4_errors','disk_state')
    assert all(receipt['before'][k]==receipt['after'][k]==baseline['baseline'][k] for k in keys)
    assert receipt['camera_before']==receipt['camera_after']==baseline['camera']
    assert not receipt['timed_out'] and not receipt['stderr']
    assert native['options_before']==native['options_after'] and not native['errors']
    four=summarize(native,orig,read(directory/'acl_guard.json'),read(directory/'emitter_recovery.json'))
    assert four['restored'] and four['assessment']['candidate_pass']
    assert all(json.loads(json.dumps(four[k]))==orig[k] for k in four)
    result=four['assessment']
    begin=result['window_start_ns']
    end=result['window_end_ns']
    t0=native['start_ns']
    assert end-begin==60*NS and t0<begin<end<native['stop_request_ns']
    group=[sorted([r for r in native['rows'] if r[0]==i],key=lambda r:r[1]) for i in range(4)]
    assert [len(g) for g in group]==native['counts']
    streams={}
    clock_discontinuities={}
    for j,seq in enumerate(group):
        t=result['streams'][CHANNELS[j]]
        raw_domain=Counter(v[4] for v in seq)
        assert sum(begin<=x[1]<end for x in seq)==t['common_samples']
        assert t['valid'] and t['domain']==['Global Time']
        prefix_jumps=[]
        for before,after in zip(seq,seq[1:]):
            if after[1]>=begin:break
            ds=after[3]-before[3]
            dh=ms(after[1]-before[1])
            if abs(ds-dh)>20 or after[4]!=before[4]:
                prefix_jumps.append(dict(from_frame=before[2],to_frame=after[2],offset_ms=ms(after[1]-t0),
                    sensor_gap_ms=ds,host_gap_ms=dh,domains=[before[4],after[4]]))
        clock_discontinuities[CHANNELS[j]]=prefix_jumps
        streams[CHANNELS[j]]=dict(raw=len(seq),first_ms=ms(seq[0][1]-t0),last_ms=ms(seq[-1][1]-t0),
            domain_counts=raw_domain,shared=t['common_samples'],frequency=t['common_source_hz'],
            sensor_gap_ms=t['max_sensor_gap_ms'],host_gap_ms=t['max_host_gap_ms'],
            missing=t['frame_gaps'],regressions=t['frame_repeats_or_regressions'],
            boundary_coverage_s=t['established_span_s'])
    da={(v[2],v[3]):v[1] for v in group[2]}
    db={(v[2],v[3]):v[1] for v in group[3]}
    actual_pairs=sorted((max(da[k],db[k]),k[0],k[1]) for k in da.keys()&db.keys())
    assert len(actual_pairs)==result['ir_pairs_all']
    assert sum(begin<=r[0]<end for r in actual_pairs)==result['ir_pairs_in_common']
    assert actual_pairs[0][0]>=result['first_ir']
    timing=native['events']
    return dict(round=i,duration_s=(end-begin)/NS,boot=receipt['before']['boot'],
        node=receipt['before']['usb']['node'],raw_pass=orig['assessment']['candidate_pass'],
        corrected_summary_replayed=True,restored=True,exitcode=receipt['exitcode'],
        before_check_time=receipt['before']['at'],after_check_time=receipt['after']['at'],
        ready_ms=ms(begin-t0),first_pair_ms=ms(actual_pairs[0][0]-t0),streams=streams,
        start_before_first_ir_ms=ms(result['first_ir']-result['first_imu']),
        pair_total=len(actual_pairs),pair_common=result['ir_pairs_in_common'],
        first_accel_2p2_s=result['first_2p2s'],startup_clock_jumps=clock_discontinuities,
        timing_ms=dict(stop_request=ms(native['stop_request_ns']-t0),
            stop_return=ms(native['stop_return_ns']-t0),close_return=ms(native['close_return_ns']-t0),
            emitter_restored=ms(timing['emitter_restore']-t0),
            native_exit=ms(orig['guard']['exit_checked_ns']-t0),supervisor_exit=ms(receipt['exit_ns']-t0)),
        launch_ns=receipt['launched_ns'],exit_ns=receipt['exit_ns'])


def main():
    assert __debug__
    baseline=wrapper('01_隔离部署与零流预检.json')
    three=wrapper('02_三次顺序执行摘要.json')
    final=wrapper('08_最终原态核对.json')
    for name in ('protected_four.py','stream_eval.py','once.py'):
        assert digest(CODE/name)==baseline['pins'][name]
    sys.path.insert(0,str(CODE))
    from protected_four import summarize
    values=[verify_round(x['round'],baseline,summarize) for x in three['rounds'] if x['pass_round']]
    assert all(a['exit_ns']<b['launch_ns'] for a,b in zip(values,values[1:]))
    assert final['restored'] and not final['remaining']
    report=dict(passed=len(values),executed=three['stopped_after'],details=values,
        final_recovery=final['restored'],openvins_run=False)
    file=D/'09_逐趟独立复算.json'
    payload=(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    if file.exists():
        assert file.read_bytes()==payload
    else:
        with file.open('xb') as f:f.write(payload)
    print('PASS',len(values),'independently reviewed rounds',sha256(payload).hexdigest())
    for item in values:
        print(item['round'],item['ready_ms'],item['pair_common'],item['first_accel_2p2_s'],
              item['timing_ms'],item['startup_clock_jumps'])


if __name__=='__main__':
    main()

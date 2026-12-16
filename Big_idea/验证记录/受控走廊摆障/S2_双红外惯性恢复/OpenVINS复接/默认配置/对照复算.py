"""仅用本机已保存的两份 OpenVINS 数值输出做逐帧对照。"""
from collections import Counter
from hashlib import sha256
import json
from itertools import groupby
import math
from pathlib import Path

D=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def quantiles(values):
    sorted_values=sorted(values)
    if not sorted_values:return dict(count=0)
    return dict(count=len(sorted_values),p50=sorted_values[math.ceil(len(sorted_values)*.5)-1],
      p95=sorted_values[math.ceil(len(sorted_values)*.95)-1],maximum=sorted_values[-1])


def summarize(folder):
    report=read(folder/'回放摘要.json')
    path=folder/'逐帧位姿与方向.jsonl'
    rows=list(map(json.loads,path.read_bytes().splitlines()))
    assert len(rows)==report['pose_count']==report['published']==858 and digest(path)==report['output_sha256']
    assert not report['hardware_started'] and report['returncode']==0 and report['derived_removed']
    poses=Counter(r['pose_status'] for r in rows)
    reasons=Counter(r['reason'] for r in rows)
    tracked=[r for r in rows if r['localized']]
    directions=[r for r in rows if r['direction_available']]
    t0=rows[0]['sensor_ns']
    assert poses==report['states'] and len(directions)==report['directional']
    for i,r in enumerate(rows):
        assert r['original_left_frame']==r['original_right_frame']==i
        assert r['output_mode']=='archived_B2_replayed_on_Orin' and r['movement_permission'] is False
        assert r['localized']==(r['pose_status']=='tracked') and r['direction_available']==(r['direction_xy'] is not None)
        if r['replayed_observed_host_ns'] is not None:
            observed=r['replayed_observed_host_ns']
            assert observed+300_000_000==r['validity_deadline_host_ns']
            assert abs((r['output_host_ns']-observed)/1e6-r['latency_ms'])<1e-6
        if r['direction_available']:
            assert r['localized'] and 0<=r['latency_ms']<=300
        if i:
            assert rows[i-1]['sensor_ns']<r['sensor_ns'] and rows[i-1]['output_host_ns']<=r['output_host_ns']
    def ends(items):
        if not items:return None
        return dict(first=items[0]['original_left_frame'],last=items[-1]['original_left_frame'],
                    first_s=(items[0]['sensor_ns']-t0)/1e9,last_s=(items[-1]['sensor_ns']-t0)/1e9)
    def periods(key,wanted):
        blocks=[]
        for k,g in groupby(rows,key=lambda x:x[key]):
            rg=list(g)
            if k==wanted:blocks.append(ends(rg))
        return blocks
    withdraw=[]
    for previous,r in zip(rows,rows[1:]):
        if previous['direction_available'] and not r['direction_available']:
            withdraw.append(dict(seq=r['original_left_frame'],prior_seq=previous['original_left_frame'],
                sensor_ns=r['sensor_ns'],output_host_ns=r['output_host_ns'],epoch=r['epoch'],
                reason=r['reason'],pose_status=r['pose_status']))
    summary=dict(count=len(rows),states=poses,reasons=reasons,native_tracked=len(tracked),
        direction=len(directions),tracked_coverage=len(tracked)/len(rows),direction_coverage=len(directions)/len(rows),
        input_span_s=(rows[-1]['sensor_ns']-t0)/1e9,
        tracks=ends(tracked),direction_span=ends(directions),
        lost_blocks=periods('pose_status','lost'),initializing_blocks=periods('pose_status','initializing'),
        tracked_blocks=periods('localized',True),withdrawals=withdraw,
        withdrawal_reasons=Counter(r['reason'] for r in withdraw),
        replay_age_ms=quantiles([r['latency_ms'] for r in rows if r['latency_ms'] is not None]),
        tracked_age_ms=quantiles([r['latency_ms'] for r in tracked if r['latency_ms'] is not None]),
        direction_age_ms=quantiles([r['latency_ms'] for r in directions if r['latency_ms'] is not None]),
        first=dict(pose_status=rows[0]['pose_status'],reason=rows[0]['reason'],epoch=rows[0]['epoch']),
        last=dict(pose_status=rows[-1]['pose_status'],reason=rows[-1]['reason'],epoch=rows[-1]['epoch'],
                  direction_available=rows[-1]['direction_available'],incomplete=rows[-1]['incomplete'],
                  observed_path_m=rows[-1]['observed_path_m'],straight_m=rows[-1]['straight_from_start_m']),
        output_hash=digest(path),config_hash=report['provenance']['settings_sha256'])
    return report,rows,summary


def compare():
    old=read(D/'00_归档配置封存.json')
    assert all(digest(D.parent/n)==v for n,v in old.items())
    archive,x,a=summarize(D.parent)
    default,y,b=summarize(D)
    assert default['config_mode']=='current_device_config_make_default'
    assert all(default['input'][k]==archive['input'][k] for k in
        ('manifest_hash','channels','calibration_hash','travel_sha','heading_sha'))
    old_modules=archive['input']['executable_binaries']
    new_modules=default['input']['executable_binaries']
    assert set(new_modules)-set(old_modules)=={'device_config.py'}
    assert all(new_modules[k]==v for k,v in old_modules.items())
    assert default['provenance']['estimator_sha256']==archive['provenance']['estimator_sha256']
    assert default['provenance']['travel_code_sha256']==archive['provenance']['travel_code_sha256']
    assert default['provenance']['heading_code_sha256']==archive['provenance']['heading_code_sha256']
    assert default['provenance']['timing_source']==archive['provenance']['timing_source']=='recorded_arrivals'
    assert a['config_hash']!=b['config_hash']
    for l,r in zip(x,y,strict=True):
        assert all(l[k]==r[k] for k in ('sensor_ns','original_left_frame','original_right_frame',
            'original_left_host_ns','original_right_host_ns'))
    return dict(archive_config=a,default_config=b,paired_original_records=len(y),
        shared_input_verified=True,default_generation=default['default_preflight'],
        additional_tracked=b['native_tracked']-a['native_tracked'],
        additional_directions=b['direction']-a['direction'])


if __name__=='__main__':
    assert __debug__
    result=compare()
    output=(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    path=D/'04_双配置逐帧对照.json'
    if path.exists():assert path.read_bytes()==output
    else:
        with path.open('xb')as f:f.write(output)
    print('PASS',sha256(output).hexdigest())
    for key in ('archive_config','default_config'):
        q=result[key]
        print(key,{k:v for k,v in q.items() if k not in ('lost_blocks','initializing_blocks','withdrawals','tracked_blocks')})

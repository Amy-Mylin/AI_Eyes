"""主控只读复核。只使用设备回执和时标，不加载 SDK 或读取图像。"""
from pathlib import Path
import json,hashlib
from collections import Counter
from bisect import bisect_left,bisect_right
base=Path(__file__).resolve().parent.parent
f=base/'双红外惯性60秒'
def js(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def evaluate_samples(d):
    nsec=1_000_000_000
    begin=d.get('common_start_ns')
    assert begin and begin > 0
    end=begin+60*nsec
    rows=[sorted((r for r in d['rows'] if r[0]==ix),key=lambda r:r[1]) for ix in range(4)]
    def stats(series,rate):
        times=[r[1] for r in series]
        selected=[r for r in series if begin<=r[1]<end]
        left=bisect_right(times,begin)-1
        right=bisect_left(times,end)
        if left<0 or right>=len(times):
            return dict(received=len(series),window_samples=len(selected),covered=False)
        q=series[left:right+1]
        ns=[(v[1]-u[1]) for u,v in zip(q,q[1:])]
        sd=[v[3]-u[3] for u,v in zip(q,q[1:])]
        numbers=[v[2]-u[2] for u,v in zip(q,q[1:])]
        hertz=(len(q)-1)*1000/(q[-1][3]-q[0][3]) if q[-1][3]>q[0][3] else 0.
        cap=20 if rate>15 else 100
        gaps=sum(max(0,x-1) for x in numbers)
        skips=sum(x<=0 for x in numbers)
        ok=(not gaps and not skips and min(ns)>=0 and min(sd)>0 and max(ns)/1e6<=cap and max(sd)<=cap
            and abs(hertz-rate)<=rate*.02 and {x[4] for x in q}=={'Global Time'})
        return dict(received=len(series),window_samples=len(selected),interval_s=round((times[right]-times[left])/nsec,6),
            domains=dict(Counter(x[4] for x in q)),missed=gaps,repeated_or_reversed=skips,rate_hz=round(hertz,5),
            host_max_ms=round(max(ns)/1e6,5),sensor_max_ms=round(max(sd),5),late_host=sum(x>cap*1e6 for x in ns),
            late_sensor=sum(x>cap for x in sd),covered=True,valid=ok)
    summary={name:stats(lst,rate) for name,lst,rate in zip(('gyro','accel','left','right'),rows,(200,250,15,15))}
    def indexed(seq):
        match={}
        for ch,host,frame,stamp,domain in seq:
            if domain!='Global Time': continue
            match.setdefault((frame,stamp),[]).append(host)
        return {k:t[0] for k,t in match.items() if len(t)==1}
    l,r=map(indexed,rows[2:])
    pairs=sorted([['ir',max(l[k],r[k]),k[0],k[1],'Global Time'] for k in l if k in r],key=lambda r:r[1])
    tacc=rows[1][0][1]
    early={k:sum(tacc<=r[1]<tacc+2_200_000_000 for r in q) for k,q in zip(summary,rows)}
    return dict(lock_start_ns=begin,lock_end_ns=end,
        startup_ms=round((begin-d['start_ns'])/1e6,3) if 'start_ns' in d else None,
        request_stop_minus_end_ms=round((d['stop_request_ns']-end)/1e6,3),
        first_inertial_before_first_image=min(r[0][1] for r in rows[:2])<min(r[0][1] for r in rows[2:]),
        first_accel_next_2p2s=early,
        samples=summary,pairs=stats(pairs,15))
def source(prefix):
    path,=f.glob(prefix+'_*.json')
    return js(path)['output']
def main():
    build,check,pre,launch,final=map(source,('02','03','04','05','06'))
    for filename,receipt in final['proof'].items():
        assert receipt['sha256']==digest(f/filename),filename
    d=js(f/'metadata.json')
    local=js(f/'protected_result.json')
    earlier=js(base/'冷启动纯惯性/实机恢复/result.json')
    before=js(base/'冷启动纯惯性/实机恢复/metadata.json')
    assert launch['result']==local and d['runtime']==before['runtime']
    assert local['target']==earlier['target'] and local['target']['boot']==check['boot']
    assert pre['ready'] and pre['same_enumeration'] and not pre['streams_started']
    assert build['binary_sha256'] in launch['command']
    assert local['started'] and d['reason']=='limit' and d['attribute_failures']==0 and not d['errors']
    assert d['channels']==['gyro','accel','left','right']
    assert all(len(row)==5 for row in d['rows'])
    for k,n in enumerate(d['counts']):
        stream=sorted([r for r in d['rows'] if r[0]==k],key=lambda a:a[1])
        assert n==len(stream)
        assert all(r[4]=='Global Time' for r in stream)
        assert all(a[2]+1==b[2] and a[3]<b[3] for a,b in zip(stream,stream[1:]))
    left=[tuple(row[2:]) for row in d['rows'] if row[0]==2]
    right=[tuple(row[2:]) for row in d['rows'] if row[0]==3]
    assert sorted(left)==sorted(right) and len(set(left))==len(left)
    stats=evaluate_samples(d)
    assert all(v['valid'] for v in stats['samples'].values()) and stats['pairs']['valid']
    assert stats['first_accel_next_2p2s']['gyro']>=400 and stats['first_accel_next_2p2s']['accel']>=500
    assert stats['first_inertial_before_first_image']
    guard=local['guard']
    assert guard['returncode']==0 and not any(guard[n] for n in ('forced_ns','stop_signal_ns','supervisor_reason'))
    assert not launch['outer_timeout'] and not local['errors']
    assert all(d[k] is True for k in ['video_stop','motion_stop','video_close','motion_close','emitter_restore','options_restored'])
    e=d['events']
    order=[e['emitter_off_confirmed'],d['start_ns'],d['common_start_ns'],stats['lock_end_ns'],
           d['stop_request_ns'],e['video_stop'],e['motion_stop'],e['video_close'],e['motion_close'],e['emitter_restore']]
    assert all(i<=j for i,j in zip(order,order[1:]))
    stop,closed=js(f/'stopped.json'),js(f/'closed.json')
    assert stop['motion_stop'] and stop['video_stop'] and not stop['errors']
    assert closed['motion_close'] and closed['video_close'] and not closed['errors']
    assert d['options_before']==d['options_after'] and all(v['active']==0 for v in d['options_after'].values())
    assert d['options_after']['Stereo Module']['emitter']==1
    assert js(f/'emitter_recovery.json')['emitter_restored'] and local['emitter_verified']
    assert local['acl_restored'] and local['guardian_rc']==0 and js(f/'acl_guard.json')['restored']
    assert local['independent']['same_node'] and local['independent']['free']
    cam=final['independent_camera']['device']
    assert cam['serial']==check['device']['serial'] and cam['sensors']['Stereo Module']['emitter_enabled']==1
    assert not final['private_processes'] and final['after']['fuser']['free'] and all(final['original_equal'].values())
    assert all(k['free'] for k in final['after']['locks'])
    assert final['after']['service']['ActiveState']=='inactive'
    assert local['assessment']['full_common_60']
    assert not local['restored'] and not local['assessment']['candidate_pass']
    assert not ('stop_ok' in d or 'close_ok' in d) and launch['returncode']==1
    print(json.dumps(dict(source_sha256=digest(f/'metadata.json'),same_boot_device_and_sdk=True,
          evidence_files=len(final['proof']),window=stats,raw_software_exit=launch['returncode'],
          raw_software_pass=local['assessment']['candidate_pass'],restoration_verified_independently=True,
          controlled_streams_60s_verified=True,walking_validated=False,six_streams_verified=False),
          indent=2,ensure_ascii=False))
if __name__=='__main__':main()

"""只读分析 09:19 完成时保留的数值文件。"""
from collections import Counter
from pathlib import Path
import json
import platform

SESSION = '8fe81a1577f17cdf72668630'
PATH = Path('/home/mylin/Desktop/Eyes/corridor/wear_observe_20261216') / SESSION
NS = 10**9
CHANNELS = ('left', 'right', 'gyro', 'accel')


def read_lines(name):
    with (PATH / name).open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle]


def counts_of(rows):
    return dict(pose=Counter(r.get('pose_status') for r in rows),
                reason=Counter(r.get('reason') for r in rows),
                epochs=Counter(str(r.get('epoch')) for r in rows))


def max_interval(rows, key):
    if len(rows) < 2:
        return None
    a, b = max(zip(rows, rows[1:]), key=lambda pair: pair[1][key] - pair[0][key])
    return dict(ms=(b[key]-a[key])/1e6, first=a['frame'], second=b['frame'])


def blockages(rows, first, end, direction=False):
    runs=[]
    def add(a,b,r,reason):
        if a>=b:
            return
        if runs and runs[-1]['end_ns']==a:
            runs[-1]['end_ns']=b
            runs[-1]['reason'].add(reason)
        else:
            runs.append(dict(start_ns=a,end_ns=b,first_sensor_ns=r['sensor_ns'],reason={reason}))
    for i,r in enumerate(rows):
        a=max(first,r['output_host_ns'])
        b=min(end,rows[i+1]['output_host_ns'] if i+1<len(rows) else end)
        if a>=b:
            continue
        if direction:
            if r.get('direction_xy') is None:
                add(a,b,r,r.get('reason'))
            else:
                deadline=r.get('validity_deadline_host_ns')
                if type(deadline) is int:
                    add(max(a,deadline),b,r,'published_direction_expired')
                else:
                    add(a,b,r,'no_deadline')
        elif r.get('pose_status')!='tracked':
            add(a,b,r,r.get('pose_status'))
    for r in runs:
        r['sec']=round((r['end_ns']-r['start_ns'])/NS,6)
        r['reason']=sorted(map(str,r['reason']))
    return sorted(runs,key=lambda r:r['sec'],reverse=True)[:4]


def analyze():
    assert platform.node()=='ai-eyes'
    current_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    capture_boot=json.loads((PATH/'acl_before.json').read_bytes())['target']['boot']
    result=json.loads((PATH/'result.json').read_bytes())
    status=json.loads((PATH/'status.json').read_bytes())
    assert result['complete'] and result['restored'] and result['ram_removed'] and status['phase']=='done'
    stamps=read_lines('四路时标.jsonl')
    travel=read_lines('方向发布.jsonl')
    grouped={name:[r for r in stamps if r['stream']==name] for name in CHANNELS}
    assert set(grouped)==set(result['counts'])
    # 录制器首次轮询达到 2/2/6/6 才能就绪。最早满足阈值的到达时刻可由原数据重建。
    earliest=max(grouped[n][idx]['host_ns']for n,idx in zip(CHANNELS,(1,1,5,5)))
    stamp_stats={}
    for n,rows in grouped.items():
        steps=[b['frame']-a['frame']for a,b in zip(rows,rows[1:])]
        hist=Counter(steps)
        early_after=[r for r in rows if r['host_ns']>=earliest+NS//2]
        relevant=max_interval(rows,'sensor_ns')
        stamp_stats[n]=dict(count=len(rows),domain=Counter(r['domain'] for r in rows),
            host_max=max_interval(rows,'host_ns'),sensor_max=relevant,
            stable_sensor_max=max_interval(early_after,'sensor_ns'),
            maximum_source_gap_host_relative_ms=(next(r['host_ns'] for r in rows if r['frame']==relevant['second'])-earliest)/1e6,
            frame_steps={str(k):v for k,v in sorted(hist.items())},
            missing_slots=sum(k-1 for k in steps if k>1),
            reversed_or_repeated=sum(k<=0 for k in steps),
            burst_max_jump=max(steps))
    assert all(a['output_host_ns']<=b['output_host_ns']for a,b in zip(travel,travel[1:]))
    has_direction=lambda r:r.get('direction_xy') is not None
    direction=[r for r in travel if has_direction(r)]
    assert len(direction)==result['valid_direction']
    first,last=travel[0],travel[-1]
    first_direction=direction[0]
    publish=first['output_host_ns']
    at_direction=first_direction['output_host_ns']
    valid_prefix=[r for r in travel if r['output_host_ns']<at_direction]
    first_tracked=next(r for r in travel if r['pose_status']=='tracked')
    steps=[]
    leading_reasons=[]
    for r in valid_prefix:
        key=(r['pose_status'],r['reason'])
        if not leading_reasons or key!=leading_reasons[-1]['key']:
            leading_reasons.append(dict(key=key,from_ms=(r['output_host_ns']-publish)/1e6,count=0))
        leading_reasons[-1]['count']+=1
    end=last['output_host_ns']
    tail=[r for r in travel if end-3*NS<=r['output_host_ns']<=end]
    useful_end=dict(pose_status=last['pose_status'],reason=last['reason'],epoch=last['epoch'],
        last_path=last['observed_path_m'],incomplete=last['incomplete'],direction=has_direction(last),
        last_direction_before_end_ms=(end-direction[-1]['output_host_ns'])/1e6)
    return dict(session=SESSION,current_boot=current_boot,capture_boot=capture_boot,
        completed=True,restored=result['restored'],reported_duration_s=result['duration_s'],
        paired=result['paired'],counts=result['counts'],summary=counts_of(travel),markers=len(status.get('markers',[])),
        samples=stamp_stats,earliest_ready_threshold_ns=earliest,
        first_publish_ns=publish,first_direction_ns=at_direction,
        first_tracked_from_first_publish_s=(first_tracked['output_host_ns']-publish)/NS,
        first_direction_from_first_publish_s=(at_direction-publish)/NS,
        first_direction_from_threshold_s=(at_direction-earliest)/NS,
        ready_to_direction_approximation=dict(nominal_min_s=(at_direction-earliest)/NS-.05,
             nominal_max_s=(at_direction-earliest)/NS,actual_ready_persisted=False),
        pre_first_direction=counts_of(valid_prefix),pre_first_direction_runs=leading_reasons,
        post_first_direction_untracked=blockages(travel,at_direction,end),
        post_first_direction_without_fresh_direction=blockages(travel,at_direction,end,direction=True),
        last_3s=counts_of(tail),last_3s_direction_rows=sum(has_direction(r)for r in tail),
        end=useful_end,first_source_ns=first['sensor_ns'], last_source_ns=last['sensor_ns'],
        last_publish_ns=end,release_guard=json.loads((PATH/'guardian.json').read_bytes()))


if __name__=='__main__':
    print(json.dumps(analyze(),ensure_ascii=False,allow_nan=False))

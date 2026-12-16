"""复核三趟真实测试的同机身份、共同覆盖、帧号连续性和资源释放。只读原有记录。"""
from pathlib import Path
from collections import Counter
import json,hashlib
root=Path(__file__).resolve().parent.parent
folder=root/'连续启停三次'
def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
first=read(root/'双红外惯性60秒/protected_result.json')['target']
batch=read(folder/'02_三次顺序执行摘要.json')['output']
assert batch['all_three'] and len(batch['rounds'])==3
run=[]
last=None
for i in range(1,4):
    place=folder/f'第{i}趟'
    m=read(place/'metadata.json')
    q=read(place/'receipt.json')
    s=read(place/'protected_result.json')
    assert sha(place/'metadata.json')==read(place/'数值文件指纹.json')['metadata.json']['sha256']
    assert s['target']==first and q['exitcode']==0 and q['round']==i
    assert not m['errors'] and m['reason']=='limit' and m['attribute_failures']==0
    assert m['options_before']==m['options_after'] and m['options_restored'] and m['emitter_restore']
    assert all(m[k] for k in ['video_stop','video_close','motion_stop','motion_close'])
    assert m['events']['emitter_off_confirmed']<m['start_ns']<m['stop_request_ns']<m['events']['emitter_restore']
    assert s['acl_restored'] and s['restored'] and s['emitter_verified'] and s['assessment']['candidate_pass']
    assert q['recovery'] and not q['remaining'] and q['after']['fuser']['free']
    assert all(v['free'] for v in q['after']['locks']) and q['before']['service']==q['after']['service']
    assert q['camera_before']==q['camera_after'] and q['before']['acl']==q['after']['acl']
    assert last is None or last<m['start_ns']
    last=s['guard']['exit_checked_ns']
    start=m['common_start_ns']
    end=start+60_000_000_000
    assert m['start_ns']<start<end<=m['stop_request_ns']
    streams={}
    seqs=[]
    for c,name in enumerate(('gyro','accel','left','right')):
        r=sorted((t for t in m['rows'] if t[0]==c),key=lambda v:v[1])
        assert len(r)==m['counts'][c] and all(len(t)==5 and t[4]=='Global Time' for t in r)
        assert r[0][1]<=start and r[-1][1]>=end
        assert all(b[2]==a[2]+1 and b[3]>a[3] for a,b in zip(r,r[1:]))
        seqs.append(r)
        sub=[t for t in r if start<=t[1]<end]
        support=[t for t in r if t[1]<=start][-1:]+[t for t in r if start<t[1]<end]+[t for t in r if t[1]>=end][:1]
        source_gap=max(b[3]-a[3] for a,b in zip(support,support[1:]))
        host_gap=max((b[1]-a[1])/1e6 for a,b in zip(support,support[1:]))
        hz=(len(support)-1)*1000/(support[-1][3]-support[0][3])
        expected=(200,250,15,15)[c]
        assert .98*expected<=hz<=1.02*expected and max(source_gap,host_gap)<=(20 if c<2 else 100)
        streams[name]=dict(count=len(sub),hz=round(hz,4),max_source_ms=round(source_gap,4),max_host_ms=round(host_gap,4))
    left,right=seqs[2:]
    assert [(r[2],r[3]) for r in left]==[(r[2],r[3]) for r in right]
    pair_times=[max(x[1],y[1]) for x,y in zip(left,right)]
    assert pair_times[0]<=start and pair_times[-1]>=end
    assert min(r[0][1] for r in seqs[:2])<min(r[0][1] for r in seqs[2:])
    a0=seqs[1][0][1]
    early=[sum(a0<=x[1]<a0+2_200_000_000 for x in r) for r in seqs]
    assert early[0]>=400 and early[1]>=500
    run.append(dict(number=i,sha256=sha(place/'metadata.json'),streams=streams,
        ir_pairs_in_window=sum(start<=z<end for z in pair_times),ir_pairs_including_boundaries=len(pair_times),
        paired_span_seconds=round((pair_times[-1]-pair_times[0])/1e9,4),startup_ms=round((start-m['start_ns'])/1e6,3),
        first_2p2s=early,missing_frames=0,released=True))
final=read(folder/'08_最终原态核对.json')['output']
assert final['restored'] and not final['remaining']
assert final['camera']['sensors']['Stereo Module']['emitter_enabled']==1
assert all(row['active']==0 for row in final['camera']['sensors'].values())
assert len({t['sha256'] for t in run})==len(run)
print(json.dumps(dict(passed=len(run),same_boot_and_device=True,windows=run,scope='static_stream_continuity_only'),ensure_ascii=False,indent=2))

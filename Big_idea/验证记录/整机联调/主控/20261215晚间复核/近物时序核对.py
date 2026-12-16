"""从工程根目录执行。只读已有开发记录与代码，不连接设备。"""
from pathlib import Path
import json,hashlib,sys
root = Path.cwd()
mc = root / 'A_Eyes_Online/Main_Control'
lab = mc.parent / '联网链路测试'
jr = root / 'Big_idea/验证记录/整机联调'
cross = lab / '短路线导航/跨趟复认'
u,z = mc / 'wearable_session',mc / 'short_route'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

from collections import Counter
import itertools

def lines(p):
    return [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]
near = root/'Big_idea/验证记录/受控走廊摆障/站定近物_B①/终验'
m=read(near/'汇总.json')
c1=jr/'C①/持续风险复核'
arch=read(c1/'逐帧实算.json')['queued']
checked=0
for base, files in ((root,m['inputs']),(near,m['outputs'])):
    for name, sig in files.items():
        assert sha(base/name)==sig, name
        checked+=1
out={}
for label in ('62d5','d00d_叠箱','d00d_变化','d00d_空地','d00d_移箱后'):
    rows=lines(near/(label+'.jsonl'))
    assert len({(r['session'],r['source_epoch'],r['context'],r['profile_sha256']) for r in rows})==1
    assert all(a['seq']+1==b['seq'] and a['original']['depthFrame']+1==b['original']['depthFrame']
               and a['observed_ns']<b['observed_ns'] and a['now_ns']<b['now_ns'] for a,b in zip(rows,rows[1:]))
    for r in rows:
        assert r['movement_permission'] is r['live_actionable'] is False and r['permission'] is False
        assert r['source_deadline_ns']-r['observed_ns']==500_000_000
        if label=='62d5':
            original=arch[str(r['seq'])]
            assert r['depth_sha256']==original['png_sha256'] and r['observed_ns']==original['observedNs']
            assert r['status']==original['status']
            assert r['front_surface']['geometry']==original['geometry']
    # 只算每帧均有新依据且没断档的理论可用时间。是否真的下发和输出另验。
    groups=[]
    for yes,g in itertools.groupby(rows,key=lambda r:r['control_candidate']):
        group=list(g)
        if not yes:
            continue
        first,last=group[0], group[-1]
        assert all(b['now_ns']<a['deadline_ns'] and b['deadline_ns']>a['deadline_ns']
                   for a,b in zip(group,group[1:]))
        t0=first['now_ns']//1_000_000
        idx=rows.index(last)+1
        tt=last['deadline_ns']//1_000_000
        stop=(rows[idx]['now_ns']//1_000_000 if idx<len(rows) else tt)
        groups.append(dict(start=first['seq'],last=last['seq'],count=len(group),
            first_remaining_ms=first['deadline_ns']//1_000_000-t0,
            last_observation_after_ms=last['now_ns']//1_000_000-t0,
            end_reason='withdraw' if stop<tt else 'expiry',
            max_continuous_ms=min(tt,stop)-t0))
    out[label]=dict(frames=len(rows),states=dict(Counter(r['status'] for r in rows)),
        seq_minus_sdk=sorted({r['seq']-r['original']['depthFrame'] for r in rows}),groups=groups)
equiv={}
for branch in ('queued','started','queued_no_refresh','started_no_refresh'):
    rows=lines(near/(branch+'.jsonl'))
    ids={}
    records=[]
    for r in rows:
        control=r.get('control',r)
        if r['seq'] is not None:
            assert not control['tail_only'] and not control['device_started']
        for e in control['outputs']:
            body=e['data']
            eid=body.get('event_id') or body['target_event_id']
            if e['type']=='guidance.event' and not body.get('refresh'):
                assert eid not in ids
                ids[eid]=len(ids)+1
            assert eid in ids
            records.append((r['seq'],ids[eid],e['type'],bool(body.get('refresh')),
                e['timestamp_mono_ms'],body.get('valid_until_mono_ms'),body.get('reason')))
    assert len(ids)==2
    assert [q[0] for q in records if q[2]=='output.cancel']==[3448,None]
    assert [q[0:2] for q in records if q[2]=='guidance.event' and not q[3]]==[(3441,1),(3451,2)]
    equiv[branch]=records
assert equiv['queued']==equiv['started'] and equiv['queued_no_refresh']==equiv['started_no_refresh']
print(json.dumps(dict(files_checked=checked,independent_observations=out,fixture_only=True,
    controls_agree=True,started=equiv['started'],started_no_refresh=equiv['started_no_refresh'],
    actual_audio_proven=False, movement_permission=False),ensure_ascii=False,indent=2))

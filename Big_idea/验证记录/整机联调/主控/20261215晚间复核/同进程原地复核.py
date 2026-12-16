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
import zipfile

# 现场彩深与软件合成帧使用不同的来源、会话和时间轴，分别核验。
p=lab/'整机联调/彩深同进程'
versions={}
for version in ['v6','v7']:
    pkg=p/f'彩深同进程影子候选_{version}.zip'
    with zipfile.ZipFile(pkg) as zf:
        digests={k:hashlib.sha256(zf.read(k)).hexdigest() for k in zf.namelist()}
    assert all(digests[k]==v for k,v in read(p/f'包指纹_{version}.json')['files'].items())
    versions[version]=dict(package=sha(pkg),files=digests)
v6,v7=versions.values()
changes=[k for k in v6['files'] if v6['files'][k]!=v7['files'][k]]
assert set(changes)=={'verify_paced.py','manifest.json'}

real=p/'实机静置_20261215'
s=read(real/'summary.json')
r=read(real/'result.json')
pre=read(real/'precheck_sdk.json')
assert pre==read(real/'postcheck_sdk.json') and pre['streams_started']==0
assert read(real/'b1_preflight.json')['static_ok'] and read(real/'b2_preflight.json')['upstream_locked']
assert r['b1_summary']==s and not s['errors'] and s['diagnostic_complete']
assert r['hardware_started'] and s['exited'] and s['exitcode']==0 and not s['forced']
assert r['player']=='original Player(None, muted=True)'
x=r['shadow']
binding=s['source']
assert x['source_session']==s['session']==binding['session'] and binding['serial']==pre['serial']
assert all(x[k]==binding[k] for k in ('origin','clock_id','boot_id','serial','profile_sha256','domain'))
assert x['origin']=='device_rgbd'
c=s['cleanup']
assert c['restored'] and c['stopped'] and c['before']==pre['settings']==c['after']
assert all(v['active']==0 for v in c['after'].values())
assert all(not y[k] for y in (s,r,x,binding) for k in ('live_actionable','movement_permission','output_authorized'))
lines=x['records']
assert all(t['origin']=='device_rgbd' for t in lines)
assert Counter(t['kind'] for t in lines)==x['counts']
assert not {'shadow_open','shadow_chunk','completed_fakesink'}.intersection(x['counts'])
observed=[t for t in lines if t['kind']=='observation']
assert [t['seq'] for t in observed]==list(range(2,65))
assert all(a['at_ns']<b['at_ns'] for a,b in zip(observed,observed[1:]))
parts=Counter(t['status'] for t in observed)
for k in ('clear','unknown','blocked'): assert parts[k]==s['counts'].get(k,0)
for k in ('reject','withdraw','observation'): assert s['counts'][k]==x['counts'][k]
transitions=[json.loads(b) for b in (real/'changes.jsonl').read_bytes().splitlines()]
observed_by_seq={(t['kind'],t['seq']):t for t in lines if t['kind'] in ('observation','withdraw','reject')}
for t in transitions:
    t2=observed_by_seq[t['kind'],t['seq']]
    if t['kind']=='observation':
        assert t2['status']==t['status'] and t2['at_ns']==t['delivered_ns']
    else:
        assert t2['reason']==t['reason']
recovered=[q['seq'] for q in lines if q['kind']=='background_reconfirmed']
longest=max(len(list(g)) for ready,g in itertools.groupby(observed,key=lambda t:t['background_ready']) if ready)
live=dict(counts=s['counts'],receiver=x['counts'],longest_clear=longest,background_start_seq=recovered,
    max_processing_ms=s['max_processing_ns']/1e6,max_age_ms=s['max_age_ns']/1e6,
    stop_request_ms=(c['stop_request_ns']-s['start_ns'])/1e6,stop_return_ms=(c['stop_return_ns']-s['start_ns'])/1e6,
    settings_restored=True,real_near_event=False,played=False,
    files={q.name:sha(q) for q in sorted(real.glob('*.json*'))})
# 使用盒端 v7 最终合成流的逐块摘要，第二次提醒须因中止而不完整。
e=p/'盒端无设备/synthetic_fakesink_v7_final.json'
z=read(e)
pcm=(root/'A_Eyes_Online/runtime-assets/models/local_voice/guidance_stop.pcm').read_bytes()
assert z['origin']=='synthetic_test' and not z['device_started'] and z['user_heard'] is None
assert z['first_open_seq']==10 and z['revalidated_far_support']==[35,36,37] and z['second_open_seq']==42
starts=[h for h in z['output'] if h['kind']=='shadow_open']
assert len(starts)==2 and starts[0]['candidate_id']!=starts[1]['candidate_id']
cases=[]
for h in starts:
    label=h['candidate_id']
    chunks=[a for a in z['handoffs'] if a['rid']=='shadow_'+label]
    cancelled,=[a for a in z['output'] if a['kind']=='cancel' and a['candidate_id']==label]
    done=[a for a in z['output'] if a['kind']=='completed_fakesink' and a['candidate_id']==label]
    n=0
    for b in chunks:
        assert b['sha256']==hashlib.sha256(pcm[n:n+b['bytes']]).hexdigest()
        assert h['at_ns']<=b['mono_ns']<cancelled['at_ns']
        n+=b['bytes']
    delay=None
    if done:
        ack,=done
        assert ack['sha256']==hashlib.sha256(pcm).hexdigest() and n==ack['rendered_bytes']==len(pcm)
        assert chunks[-1]['mono_ns']<=ack['at_ns']<cancelled['at_ns']
        delay=(ack['at_ns']-h['at_ns'])/1e6
    cases.append(dict(seq=h['seq'],blocks=len(chunks),handed_bytes=n,total_bytes=len(pcm),
        complete=bool(done),elapsed_ms=delay,cancel_reason=cancelled['reason']))
assert cases[0]['complete'] and not cases[1]['complete']
print(json.dumps(dict(live=live,synthetic=dict(frames=z['frames'],sha256=sha(e),cases=cases),changes=changes,
    real_hearing_confirmed=False,movement_permission=False),ensure_ascii=False,indent=2))

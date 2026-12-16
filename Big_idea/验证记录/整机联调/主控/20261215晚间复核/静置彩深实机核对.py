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

# 真实相机只留状态变化与计数。文件中没有未记录帧的逐帧画面或未知原因。
b1=root/'Big_idea/验证记录/受控走廊摆障/原地彩深_B①'
run=b1/'实机静置'
def rec(prefix):
    f,=run.glob(prefix+'_*.json')
    o=read(f)
    assert o['ssh_exitcode']==0
    return o['output']
before,pre,ini,cmd,post,files,after=map(rec,['02','03','04','06','07','08','09'])
s=read(run/'summary.json')
changes=[json.loads(l) for l in (run/'changes.jsonl').read_bytes().splitlines()]
assert before['boot']==after['boot']==s['boot_id']==pre['boot']==cmd['boot']
assert before['ready'] and after['ready'] and pre['static_verified'] and before['nodes_free'] and after['nodes_free']
assert pre['zip_sha256']==cmd['package_sha256']==sha(b1/'stationary_rgbd.zip')
assert all(pre['files'].values()) and len(pre['files'])==6
assert ini==post and all(v['active']==0 for v in post['settings'].values())
assert after['restored'] and before['service']==after['service'] and before['locks']==after['locks']
assert after['other_session_processes']==0 and all(x['free'] for x in after['locks'])
assert not cmd['outer_kill'] and not cmd['timed_out'] and cmd['returncode']==0
assert set(files['proof'])=={'summary.json','changes.jsonl'}
for k,v in files['proof'].items():
    assert sha(run/k)==v['sha256'] and (run/k).read_bytes()==v['content'].encode('utf8')
c=s['cleanup']
assert all(c[k] for k in ('started','stopped','restored')) and c['before']==c['after']==post['settings']
assert not s['errors'] and not s['forced'] and s['exited'] and s['exitcode']==0 and s['diagnostic_complete']
assert not (s['movement_permission'] or s['output_authorized'] or s['live_actionable'])
assert s['origin']=='device_rgbd' and s['limit_ns']-s['start_ns']==5_000_000_000
n=s['counts']
assert sum(n.get(k,0) for k in ('unknown','blocked','clear'))==n['observation']
assert [r['seq'] for r in changes if r['kind']=='reject']==[1] and n['reject']==1
series=[r for r in changes if r['kind']=='observation']
assert [r['seq'] for r in changes if r['kind']=='withdraw']==[7,32,41,56,61]
assert all(a['seq']<b['seq'] and a['delivered_ns']<b['delivered_ns'] for a,b in zip(series,series[1:]))
# 候选没有首发，每个状态变换有一行。以合计帧数和变换序号重建各段计数。
import collections
counts=collections.Counter()
segments=[]
for i,r in enumerate(series):
    assert not r.get('candidate_id') and r['observed_ns']<=r['delivered_ns']<r['deadline_ns']
    assert r['deadline_ns']==r['observed_ns']+500_000_000
    end=series[i+1]['seq']-1 if i+1<len(series) else n['observation']+n['reject']
    segments.append(dict(start=r['seq'],end=end,frames=end+1-r['seq'],status=r['status']))
    counts[r['status']]+=end+1-r['seq']
assert all(counts[k]==n.get(k,0) for k in ('clear','blocked','unknown'))
out=dict(input_sha256={f.name:sha(f) for f in sorted(run.glob('0?_*.json'))},
    contents={k:v['sha256'] for k,v in files['proof'].items()},streams=ini['profile'],
    counts=n,segments=segments,confirmed_background_fraction=round(counts['clear']/n['observation'],4),
    longest_background_frames=max(q['frames'] for q in segments if q['status']=='clear'),
    time_ms=dict(sample_age_max=s['max_age_ns']/1e6,processing_max=s['max_processing_ns']/1e6,
                 requested=(c['stop_request_ns']-s['start_ns'])/1e6,stopped=(c['stop_return_ns']-s['start_ns'])/1e6,
                 exited_by=(s['exit_checked_ns']-s['start_ns'])/1e6),
    locks_released=True,no_streams_after=True,settings_restored=True,
    object_entry_confirmed=False,scope='stationary_window_only',movement_permission=False)
print(json.dumps(out,ensure_ascii=False,indent=2))

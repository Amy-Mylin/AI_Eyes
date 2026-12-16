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
from itertools import groupby
from statistics import median

def inspect(four):
    def receipt(prefix):
        f,=four.glob(prefix+'_*.json')
        d=read(f)
        assert d['ssh_exitcode']==0
        return d['output']
    begin,zipcheck,pre,cmd,post,original,end=map(receipt,('02','03','04','05','06','07','08'))
    def rows(name):
        return [json.loads(line) for line in (four/name).read_bytes().splitlines() if line.strip()]
    groups=rows('pairing.jsonl')
    returned=rows('route.jsonl')
    s=read(four/'summary.json')
    assert pre['boot']==post['boot']==begin['boot']==end['boot']==s['boot_id']
    assert pre['settings']==post['settings'] and all(x['active']==0 for x in post['settings'].values())
    assert begin['references']==end['references'] and begin['locks']==end['locks']
    assert end['restored'] and end['nodes_free'] and not end['other_session_processes']
    assert begin['service']==end['service'] and all(x['free'] for x in end['locks'])
    assert not cmd['actual_user_task'] and cmd['load_only'] and not cmd['timed_out'] and not cmd['outer_kill']
    assert cmd['package_sha256']==zipcheck['zip_sha256'] and zipcheck['static_verified']
    index=read(lab/'短路线导航/逐帧入口/B2_cached.summary.json')['input_sha256']
    for k,fn in [('catalog','route_catalog.json'),('request','query_request_B2.json'),('package','route_package.npz')]:
        assert begin['references'][fn]==index[k]
    for name,xx in original['proof'].items():
        assert sha(four/name)==xx['sha256'] and (four/name).read_bytes()==xx['content'].encode('utf8')
    assert s['source_diagnostic_complete'] and s['exited'] and not s['errors'] and not s['forced']
    assert s['cleanup']['restored'] and s['cleanup']['stopped'] and s['cleanup']['stereo']['joined']
    assert not any(s[k] for k in ('output_authorized','live_actionable','movement_permission'))
    assert all(g['session']==s['session'] and g['boot_id']==s['boot_id'] for g in groups+returned)
    paired=[g for g in groups if g['same_pair_delivered']]
    longest=max(len(list(it)) for k,it in groupby(groups,key=lambda g:g['same_pair_delivered']) if k)
    ages=[(r['near_delivered_ns']-(r['near_deadline_ns']-500_000_000))/1e6 for r in paired]
    assert all(0<=q<500 for q in ages)
    counters=s['pairing']
    assert longest==counters['longest_continuous'] and len(paired)==counters['paired_observations']
    assert len(groups)==counters['groups'] and sum(g['received_four'] for g in groups)==counters['received_four']
    assert sum(g['four_paired'] for g in groups)==counters['matched_four']
    raw={r['seq']:r for r in groups}
    timing=[]
    for r in returned:
        if not r.get('group'):continue
        g=raw[r['seq']]
        assert r['group']['group_id']==g['group_id']
        assert r['observed_ns']<r['received_ns']<=r['produced_ns']<=r['delivered_ns']
        values=[round((r[v]-r['observed_ns'])/1e6,3) for v in ('received_ns','produced_ns','delivered_ns')]
        timing.append(dict(seq=r['seq'],source_age_ms=values[0],produced_age_ms=values[1],
            delivered_age_ms=values[2],late_900ms=values[2]>=900,
            near_valid_when_route_returned=(r['delivered_ns']<g['near_deadline_ns'] if g['near_delivered'] else False),
            state=r['status'],reason=r['reason']))
    assert len([g for g in groups if g['route_bound']])==counters['same_group_delivered']
    c=s['cleanup']['stereo']['counts']
    return dict(package=cmd['package_sha256'],code=cmd['returncode'],group_counts=counters,
        refused_sequences=[g['seq'] for g in groups if not g['four_paired']],stereo=c,
        near_states=Counter(g['near_status'] for g in paired),
        near_age_ms=dict(median=median(ages),maximum=max(ages)),source_restored=True,
        timings=timing,known_returned=len(timing),late_900ms=sum(t['late_900ms'] for t in timing),
        result=s['diagnostic_complete'],movement_permission=False,
        sha256={n:x['sha256'] for n,x in original['proof'].items()})
if __name__=='__main__':
    base=root/'Big_idea/验证记录/受控走廊摆障/同源四图_B①'
    print(json.dumps(inspect(base/(sys.argv[1] if len(sys.argv)>1 else '实机静置')),ensure_ascii=False,indent=2))

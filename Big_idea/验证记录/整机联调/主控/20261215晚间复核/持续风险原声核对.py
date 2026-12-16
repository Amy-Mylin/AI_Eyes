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

# 两个时钟只对齐一次。交给播放器、播放链发回完成、实际听到分别计。
import collections
candidates=lab/'整机联调/短提示静音验证/candidates'
c1=jr/'C①/持续风险复核/B②_同风险事件样例.json'
old=lab/'整机联调/持续风险静音/盒端证据'
new=lab/'整机联调/实景原声静音/盒端证据'
samples=root/'Big_idea/验证记录/受控走廊摆障/站定近物_B①/连续事件'

def check_case(c,evs):
    if not evs and c.get('event_count')==0:
        ok=c['ordinary_receipt']
        assert not c['false_emergency_count'] and c['unknown_not_passage_permission']
        assert c['user_heard'] is None and not c['live_actionable'] and not c['movement_permission']
        assert ok['sink']=='timed_null' and 0<ok['bytes']==ok['rendered_bytes']
        return dict(events=0,observations=c['observation_count'],tasks=[],only_ordinary=True)
    clip=(candidates/(c['name']+'.pcm')).read_bytes()
    assert hashlib.sha256(clip).hexdigest()==c['clip_sha256']
    assert not c['live_actionable'] and not c['movement_permission'] and c['user_heard'] is None
    assert len(c['input'])==len(evs)
    if not evs:
        assert not c['receipts'] and all(h['rid']=='ordinary-fixture' for h in c['handoffs'])
        return dict(events=0,tasks=[],only_ordinary=True)
    delta=c['shifted_first_mono_ms']-evs[0]['event']['timestamp_mono_ms']
    events={}
    delays=[]
    responses=collections.Counter()
    for x,r in zip(c['input'],evs):
        y=r['event']
        assert x['source_seq']==r['seq'] and x['depth_frame']==r['depthFrame']
        assert x['scheduled_mono_ms']==y['timestamp_mono_ms']+delta
        assert x['received_mono_ms']>=x['scheduled_mono_ms']
        delays.append(x['received_mono_ms']-x['scheduled_mono_ms'])
        response=x['result']
        responses[response.get('action') or response['reason']]+=1
        if y['type']=='guidance.event':
            data=y['data']
            ident=data['event_id']
            assert ident==x['event_id']
            deadline=data['valid_until_mono_ms']+delta
            assert deadline==x['original_deadline_mono_ms']==r['observedNs']//1_000_000+500+delta
            if not data.get('refresh'):
                assert response['accepted'] and response['action']=='queued'
                assert ident not in events
                events[ident]=dict(start=x['received_mono_ms'],start_seq=r['seq'],deadline=deadline,updates=0)
            elif response['accepted']:
                t=events[ident]
                assert x['received_mono_ms']<t['deadline']<deadline and 'cancel' not in t
                assert response['action']=='refreshed_no_replay'
                t['deadline']=deadline
                t['updates']+=1
        elif y['type']=='output.cancel':
            ident=y['data']['target_event_id']
            assert x['target_event_id']==ident
            events[ident]['cancel']=x['received_mono_ms']
            events[ident]['cancel_seq']=r['seq']
    assert c['ordinary_not_resurrected'] and c['late_handoffs_after_close']==0
    for h in c['handoffs']:
        if h['rid']=='ordinary-fixture':
            assert h['mono_ms']<=c['input'][0]['received_mono_ms']
        else:
            assert h['rid'].removeprefix('guidance_') in events
    tasks=[]
    for ident,t in events.items():
        offset=0
        cutoff=min(t['deadline'], t['cancel'])
        blocks=[b for b in c['handoffs'] if b['rid']=='guidance_'+ident]
        for h in blocks:
            assert t['start']<=h['mono_ms']<cutoff
            assert hashlib.sha256(clip[offset:offset+h['bytes']]).hexdigest()==h['sha256']
            offset+=h['bytes']
        assert offset<=len(clip)
        receipts=[r for r in c['receipts'] if r['event_id']==ident and r['accepted']]
        assert len(receipts)<=1
        elapsed=None
        if receipts:
            entry=receipts[0]
            ack=entry['receipt']
            assert ack['id']=='guidance_'+ident and ack['sink']=='timed_null'
            assert ack['sha256']==c['clip_sha256'] and ack['rendered_bytes']==offset==len(clip)
            assert blocks[-1]['mono_ms']<=entry['mono_ms']<cutoff
            elapsed=entry['mono_ms']-t['start']
        tasks.append(dict(first_seq=t['start_seq'],updates=t['updates'],cancel_seq=t['cancel_seq'],
                          last_accepted_or_cancel_limit_ms=cutoff-t['start'],handed_bytes=offset,total_bytes=len(clip),
                          ack_elapsed_ms=elapsed,full_ack=elapsed is not None))
    return dict(events=len(evs),max_delay_ms=max(delays),responses=responses,tasks=tasks)

def check_file(path,sample):
    result=read(path)
    assert not result['actual_audio'] and not result['movement_permission'] and not result['live_actionable']
    assert result['sample_sha256']==sha(sample)
    return {c['name']:check_case(c,read(sample)['events']) for c in result['cases']}

def boundary():
    doc=read(old/'boundary_400_v2.json')
    pcm=(candidates/'longan_original.pcm').read_bytes()
    n=0
    for r in doc['handoffs']:
        if r['rid']=='ordinary-fixture': continue
        assert r['mono_ms']<doc['deadline_mono_ms']
        assert hashlib.sha256(pcm[n:n+r['bytes']]).hexdigest()==r['sha256']
        n+=r['bytes']
    assert n==doc['consumed_bytes']<doc['total_bytes'] and not doc['full_poll_receipt']
    return dict(bytes=n,last_handoff_ms=doc['last_stop_mono_ms']-doc['issued_mono_ms'],full_ack=False)
def check():
    early={s:check_file(old/s,c1) for s in ('first.json','repeat_longan_1.json','repeat_longan_2.json','repeat_longan_3.json')}
    results=dict(boundary_400_test_original_only=boundary(),first_offline_c1=early,
                 actual_audio=False,live_source=False,user_heard=None,movement_permission=False)
    actual={}
    for case,source in [('stack','d00d_叠箱'),('change','d00d_变化'),('empty','d00d_空地'),('62d5','62d5')]:
        sd=samples/(source+'.json')
        assert sha(sd)==sha(new.parent/'本机重算'/sd.name)
        index=read(sd)
        original=[json.loads(r) for r in (samples.parent/'终验'/(source+'.jsonl')).read_bytes().splitlines()]
        assert len(index['observations'])==len(original)
        for obs,r in zip(index['observations'],original):
            assert obs['seq']==r['seq'] and obs['depthFrame']==r['original']['depthFrame']
            assert obs['png_sha256']==r['depth_sha256'] and obs['observedNs']==r['observed_ns']
        actual[case]=check_file(new/(case+'_first.json'),sd)
    results['original_voice_b1']=actual
    return results
if __name__=='__main__':
    print(json.dumps(check(),ensure_ascii=False,indent=2))

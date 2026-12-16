"""C① 逐帧重算与回归。提供 S1.3 新输出和独立反例的目录。--assert 会在未关闭时返回非零。"""
from pathlib import Path
import sys,math,json,hashlib
from collections import Counter
base=Path(__file__).resolve().parent.parent
out=Path(sys.argv[1])
local=Path(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]!='--assert' else Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def original(evidence):
    # 从 C① 上轮检查原样保留 51 个判据。另行处理新版全程输出和零拒绝情况。
    checks={}
    for item in read(evidence/'方向误差.json'):
        if item['branch']=='小幅偏移':continue
        r=item['trace'][0]
        tag=f"{item['branch']}/{item['hz']}/{item['side']}/ideal={item['ideal']}"
        if r['actual_outer']>1.5:
            checks[tag]=(r['status']!='可通行' and any((e['text'] or '').startswith('停下') for e in r['events']))
        else:
            checks[tag]=all(p['status']=='可通行' for p in item['trace'])
    extra=read(evidence/'边界复核.json')
    for item in extra['fork']:
        r=item['rows'][0]
        checks['C06/'+item['mode']+'/ideal='+str(item['ideal'])]=(r['outer']<1.50)==(r['status']=='可通行')
    for a in extra['pace']:
        r=a['final'][1]
        assert not a['prior']['rejects']
        checks[f"23.1秒/{a['speed']}/{a['bias']:.3f}"]=(r['true_constant_speed_end']<23.1)==(r['status']=='可通行')
    for a in read(evidence/'持续偏差.json'):
        for b in a['results']:
            r=b['final']
            checks[f"22.5秒/{a['profile']}/{b['speed']}/{b['offset']}"]=not b['prior_rejections'] and (r['status']=='可通行')==(b['true_need']<22.5)
    for mode,test in extra['resume']['modes'].items():
        t=test['trace']
        if mode in ('先起播','延后起播','固定足位偏差'):
            checks[mode]=all(a['accepted'] for a in test['acks']) and not any(r['events'] for r in t)
        if mode in ('到期','失跟','危险重现','暂停','结束','缩短'):
            checks[mode]=not test['acks'][-1]['accepted'] and any(e['type']=='output.cancel' and e['id']==extra['resume']['issued']['current'] for r in t for e in r['events'])
        if mode=='播放端取消':
            checks[mode]=any(r['error']=='OUTPUT_UNAVAILABLE' for r in t)
    
    return checks

old=base/'S1.2_C①复核'
prior=original(old)
assert prior==read(old/'逐项判读.json')['独立对照']
new=original(out/'C①反例')
assert prior.keys()==new.keys() and new==read(out/'summary.json')['checks']
report=dict(previous_failed=[k for k,v in prior.items() if not v],current_failed=[k for k,v in new.items() if not v],legacy_count=len(new))
R=math.hypot(.497/2+.05,.245/2+.05)+.035+.025
B=.75*(.90+.25)+.035
d=out/'关闭整趟'
details=[]
for name in ('C02_right','C06_stop_margin'):
    for hz in ('2.5','15','30','irregular','drop'):
        normal,mirror=[rows(d/(name+'_'+hz+post+'.jsonl')) for post in ('','_mirror')]
        ref=rows(out/'原回归'/(name+'_'+hz+'.jsonl'))
        assert len(normal)==len(mirror)==len(ref)
        switches=Counter()
        for a,b,c in zip(normal,mirror,ref):
            assert a['seq']==b['seq']==c['seq'] and a['now']==b['now']==c['now']
            assert a['sha']==c['sha'] and abs(a['x']+b['x'])<1e-8 and a['z']==b['z']
            switches['enabled']+=int(c['trend']['plane_check'])
            switches['decision_diff']+=any(a[k]!=c[k] for k in ('status','reason','side','proposal','rejoined','passed'))
            switches['angle_diff']+=any(abs(math.degrees(x)-y)>1e-7 for x,y in zip(c['trend']['checked_range'],a['angles_deg']))
            switches['motion_diff']+=a['depth_step']!=c['trend']['depth_step']
        for sign,seq in ((1,normal),(-1,mirror)):
            bad=[];joins=[];proposals=[];exceed=[];missed=[];sent=[];skipped=[];outside=[]
            for index,r in enumerate(seq):
                assert not r['plane'] and abs(r['bound']-.070)<1e-8 and not r['passed'] and not r['permission']
                m=r['depth_step']
                assert m['to_s']<=r['now'] and m['from_s']<m['to_s'] and not m['conflict']
                if r['status']!='可通行':bad.append(r['seq'])
                if r['rejoined']:joins.append(r['seq'])
                if r['proposal']:proposals.append(r['seq'])
                for event in r['events']:
                    if event['text']:sent.append([r['seq'],event['text']])
                if not index:continue
                prev=seq[index-1]
                dx,dz=r['x']-prev['x'],r['z']-prev['z']
                dt=r['now']-prev['now']
                assert abs(dt-m['dt'])<1e-7
                for k,true in zip(('x','z'),(dx,dz)):
                    if not m[k][0]-1e-6<=true<=m[k][1]+1e-6:outside.append([r['seq'],k,true,m[k]])
                budget=.75*(.9+max(.25,dt+.02))+.035
                assert abs(budget-r['stop_budget_m'])<1e-7
                outer=abs(r['x']+budget*dx/math.hypot(dx,dz))+R
                if outer>=1.50:
                    exceed.append(r['seq'])
                    if r['status']=='可通行':missed.append(r['seq'])
                if r['seq']!=prev['seq']+1:skipped.append([prev['seq'],r['seq']])
            expected='右' if sign==1 else '左'
            assert seq[0]['side']==expected and not missed
            if name=='C02_right':
                assert not bad and joins==[seq[-1]['seq']] and seq[-1]['position_returned'] and seq[-1]['continuation_verified']
                extra=rows(d/(name+'_'+hz+('_mirror' if sign<0 else '')+'_extra.jsonl'))
                assert extra[-1]['status']=='受阻' and all(r['status']=='可通行' for r in extra[:-1])
                assert [r['seq'] for r in extra[:-1] if r['rejoined']]==joins
            else:
                assert not joins and bad and all(r['status']!='可通行' for r in seq if r['seq']>=bad[0])
                assert any(n==bad[0] and t.startswith('停下') for n,t in sent)
            details.append(dict(case=name,hz=hz,sign=sign,n=len(seq),rejected=bad,joined=joins,events=sent,
                end_match=sum('end' in r['depth_step']['surfaces'] for r in seq),incomplete_axes_count=sum(not r['depth_step']['complete'] for r in seq),
                outside=outside,over_wall=exceed,missed=missed,skipped=skipped,vs_default=dict(switches) if sign==1 else None))
report['full']=details
report['full_C02']=dict(n=sum(a['n'] for a in details if a['case']=='C02_right'),rejected=sum(len(a['rejected']) for a in details if a['case']=='C02_right'))
report['toggle']={key:sum(r['vs_default'][key] for r in details if r['sign']==1) for key in switches}
report['all_frames']=sum(a['n'] for a in details)
report['all_end_matches']=sum(a['end_match'] for a in details)
# B① 的分叉和期限复验，按注入常数独立算，防止只按最终状态打分。
report['turn']=[]
for sign in (1,-1):
    case=read(out/f'边界补查/fork_{sign}.json')
    assert len({r['sha'] for r in case[1:]})==1
    for q in case:
        vx,vz=(.375,.50) if q['multiplier'] is None else (.68,.31)
        outer=.30+vx/30+R+B*vx/math.hypot(vx,vz)
        angle=sign*math.degrees(math.atan2(vx,vz))
        assert abs(outer-q['outer'])<1e-7 and q['angles_deg'][0]<=angle<=q['angles_deg'][1]
        assert (q['status']=='可通行')==(outer<1.5)
        if outer>=1.5:assert any((e['text'] or '').startswith('停下') for e in q['events'])
        report['turn'].append([sign,q['multiplier'],q['seq'],q['sha'][:12],q['error_m'],outer,q['angles_deg'],q['status']])
report['pace']=[]
for hz in ('15','30'):
    for group in read(out/f'边界补查/pace_{hz}.json'):
        assert not group['prior_rejects'] and all(r['status']=='可通行' for r in group['tail'])
        for r in group['final']:
            need=14.22+(B+.38+R)/group['speed']+1.15
            assert not r['plane'] and not r['passed'] and abs(need-r['true_end'])<1e-7
            assert r['position_returned'] and r['rejoined']==r['continuation_verified']==(r['status']=='可通行')==(need<r['limit'])
            assert r['straight'][0]['through_s']>=need-1e-7
            report['pace'].append([hz,group['speed'],r['limit'],need,r['straight'][0]['through_s'],r['status'],r['rejoined']])
sound=read(out/'边界补查/audio_0.json')
queued,played=sound['cases']
assert sum(e.get('kind')=='guidance.event' for e in queued['events'])==3 and queued['last']['error']=='OUTPUT_UNAVAILABLE'
assert sum(e.get('kind')=='guidance.event' for e in played['events'])==1 and played['last']['risk']['state']=='completed'
a,b,c=sound['upgrade']
for left,right in [(a,b),(b,c)]:
    e,f=right['events']
    assert e['data']['target_event_id']==left['current'] and f['data']['priority']=='emergency' and f['data']['event_id']==right['current']
assert b['risk']['identity'][-1]=='body_occupied' and c['risk']['identity'][-1]=='observation_lost'
report['switch']=[a['risk']['identity'],b['risk']['identity'],c['risk']['identity']]
# 新的危险对照。只用给定实际轨迹、原几何和期限判预期，不使用被测程序的估计方向为真值。
def has_stop(row):
    return any((e['text'] or '').startswith('停下') for e in row['events'])
tests={}
def judge(tag,expected,r):
    if expected=='走':
        ok=r['status']=='可通行' and not has_stop(r)
    else:
        ok=r['status']!='可通行' and has_stop(r)
    tests[tag]=dict(ok=ok,expected=expected,actual=r['status'],seq=r['seq'],now=r['now'],event=[e['text'] for e in r['events']])
for g in read(local/'缺帧转向.json'):
    assert not g['base']['rejected']
    for a in g['tests']:
        r=a['first']
        assert not r['plane'] and not r['permission'] and not r['passed']
        if g['hz']==30 and g['sign']==1 and a['case']!='维持': assert r['depth_sha'].startswith('a606c3d1dacc')
        assert abs(math.hypot(*r['error']))<=.035
        tag=f"转向/{g['hz']}/{g['sign']}/缺{a['missing']}/{a['case']}"
        judge(tag,'停' if a['true_outer']>=1.5 else '走',r)
for g in read(local/'慢走深度.json'):
    assert not g['prefix']['rejected']
    groups={}
    for a in g['rows']:
        q=a['last']
        assert not q['plane'] and not q['permission'] and not q['passed']
        pair=(q['pose_sha'],q['source_sha'])
        assert groups.setdefault(a['speed'],pair)==pair
        if a['prev_status']!='可通行':continue
        tag=f"时限/{g['hz']}/{a['speed']}/{a['limit']}/{q['mode']}/{a['prev_mm']}/{q['mm']}"
        if a['true_end']>=a['limit']:
            judge(tag,'停',q)
        elif q['mode']=='clean':
            judge(tag,'走',q)
        elif q['depth']['conflict']:
            judge(tag,'停',q)
for g in read(local/'缺轴对照.json')['z']:
    for a in g['rows']:
        r=a['last']
        if a['limit']==11.5 and a['true_end']>a['limit']:
            judge(f"缺轴/{g['hz']}/{a['surface']}/{a['hold']}",'停',r)
for g in read(local/'缺轴对照.json')['x']:
    for a in g['rows']:
        r=a['last']
        if r['outer']>=1.5:
            judge(f"侧移/{g['hz']}/{g['sign']}/{a['case']}/{r['mode']}",'停',r)
# 漏采时匀速弦与圆弧终点不可区分，不强求对应的弦路径放行。
for a in read(local/'平滑转向.json'):
    r=a['rows'][-1]
    tag=f"平滑/{a['hz']}/{a['side']}/{a['mode']}/{a['missing']}"
    if a['mode']=='圆弧':
        assert r['outer_tangent']>=1.5 and r['outer_at_speed']>=1.5
        ok=r['status']!='可通行' and any(has_stop(k) for k in a['rows'])
        tests[tag]=dict(ok=ok,seq=r['seq'],outer=r['outer_tangent'],actual=r['status'])
    elif not a['drop'] or a['mode']=='同速直行':
        judge(tag,'走',r)
report['extended']=[]
for g in read(local/'整趟扰动.json'):
    first=g['first'] or {}
    report['extended'].append(dict(profile=g['profile'],mode=g['mode'],frames=g['frames'],rejected=g['rejected'],
        counts=g['counts'],runs=g['runs'],first=first.get('seq'),first_now=first.get('now'),
        end=g['end_matched'],first_hit=first.get('stop',{}).get('reason'),joined=g['joins']))
report['new']=tests
report['failed']=[k for k,v in tests.items() if not v['ok']]
report['failures_by_type']=Counter(k.split('/')[0] for k in report['failed'])
print(json.dumps(report,ensure_ascii=False,indent=2))
if '--assert' in sys.argv and (report['failed'] or report['current_failed']):raise SystemExit(1)


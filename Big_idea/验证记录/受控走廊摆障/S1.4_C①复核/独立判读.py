"""从本机 S1.4 复跑输出和 C① 独立输出重算。只读。加 --assert 时未关闭分支返回非零。"""
import hashlib,json,sys,math
from collections import Counter
from pathlib import Path
out=Path(sys.argv[1])
src=out/'C①反例'
mine=Path(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]!='--assert' else Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def stop(r):return any((e['text'] or '').startswith('停下') for e in r['events'])
def ok(r):return r['status']=='可通行'
def valid(r):return not r['permission'] and not r['passed'] and not r['plane']
radius=math.hypot(.497/2+.05,.245/2+.05)+.035+.025
budget=.75*1.15+.035
summary={}
q=read(out/'逐项判读.json')
assert not q['failed'] and not q['current_failed'] and len(q['new'])==144 and q['legacy_count']==51
fixed=read(src/'固定期限对照.json')
for r in fixed:
    need=4.62+1/30+(budget+.38+radius)/r['speed']+1.15
    assert abs(need-r['required_end'])<1e-7 and not r['at_rest']
    assert ok(r)==(need<r['limit']) and ok(r)!=any((v or '').startswith('停下') for v in r['events'])
summary['fixed']=len(fixed)
turns=Counter()
for g in read(src/'缺帧转向.json'):
    assert not g['base']['rejected']
    for a in g['tests']:
        r=a['first']
        assert valid(r)
        vx,vz=(.375,.50) if a['case']=='维持' else (.68,.31)
        outer=.30+vx/g['hz']+radius+budget*vx/math.hypot(vx,vz)
        assert abs(outer-a['true_outer'])<1e-7
        if outer>1.5:
            turns['hazard']+=1
            assert not ok(r) and stop(r) and not r['side']
        else:
            turns['normal']+=1
            assert ok(r)
for g in read(src/'平滑转向.json'):
    r=g['rows'][-1]
    if g['mode']!='同速直行' and g['drop']:
        assert r['status']=='未知' and stop(r)
        turns['uncertain']+=1
summary['previous_turns']=turns
for g in read(src/'慢走深度.json'):
    for a in g['rows']:
        r=a['last']
        need=r['now']+(budget+.38+radius)/a['speed']+1.15
        assert not (need>=a['limit'] and ok(r))
for g in read(src/'缺轴对照.json')['z']:
    for t in g['rows']:
        r=t['last']
        if 'end' not in r['depth']['surfaces']:
            assert not ok(r) and not r['at_rest'] and r['progress_speed_m_s']==0
full=[]
for p in sorted((out/'原回归/关闭整趟').glob('C02*.jsonl')):
    if '_extra' in p.stem:continue
    rows=lines(p)
    assert all(valid(a) and ok(a) and a['bound']==.07 for a in rows)
    assert rows[0]['side']==('左' if 'mirror' in p.stem else '右')
    assert [a['seq'] for a in rows if a['rejoined']]==[rows[-1]['seq']]
    full.append(dict(case=p.stem,n=len(rows),end_match=sum('end' in r['depth_step']['surfaces'] for r in rows),join=rows[-1]['seq']))
assert len(full)==10 and sum(x['n'] for x in full)==1500
summary['full']=full
summary['noise']=[{k:g[k] for k in ('profile','mode','frames','counts','runs','joins')} for g in read(src/'整趟扰动.json')]
summary['extra_noise']=[{k:g[k] for k in ('hz','frames','states','spans','joined')} for g in read(mine/'扰动镜像.json')]
tests={}
# 尾向以对照轨迹的最后速度分量独立计算，不能用两帧的平均位移代替。
for g in read(mine/'漏采末段.json'):
    for a in g['cases']:
        r=a['rows'][-1]
        assert valid(r)
        k=f"turn/{g['kind']}/{g['hz']}/{g['sign']}/{a['mode']}/{a['label']}"
        if a['label']=='真实偏转':
            vx,vz=(.36,.6) if g['kind']=='单向' else (.30,.6)
            outer=abs(r['x'])+radius+budget*vx/math.hypot(vx,vz)
            assert abs(r['terminal_outer']-outer)<1e-8 and outer>1.5 and abs(r['x'])+radius+1.15*vx>1.5
            tests[k]=not ok(r) and any(stop(q) for q in a['rows'])
        elif a['mode']=='连续':
            tests[k]=all(ok(q) for q in a['rows'])
        if a['mode']!='连续':
            assert r['depth']['gap'] and len(a['timer'])==1 and a['timer'][0]['timestamp_mono_ms']==a['watch'][1]
        # 同输入对照不强求直线放行，允许同时拒绝。
for g in read(mine/'减速交叉.json'):
    for a in g['rows']:
        r=a['row']
        assert valid(r)
        need=r['now']+(budget+.38+radius)/g['terminal']+1.15
        assert abs(need-a['need'])<1e-7
        k=f"pace/{g['path']}/{g['hz']}/{g['limit']}/{a['label']}/{a['mm']}"
        if need>=g['limit']:
            tests[k]=not ok(r) and stop(r)
        elif a['label']=='准确' and a['mm']==0:
            tests[k]=ok(r)
recovery=read(mine/'停稳恢复.json')
for tag,group in recovery['groups'].items():
    r=group['rows'][0]
    if '缺轴' in tag:
        tests[tag]=not ok(r) and not r['at_rest'] and r['progress_speed_m_s']==0 and stop(r) and not group['acks'][-1]['accepted'] and all(not ok(t) for t in group['rows'] if t['seq']<33) and ok(group['rows'][-1])
    elif tag=='无干扰':tests[tag]=all(a['accepted'] for a in group['acks'])
    elif tag=='重新堵塞':tests[tag]=not ok(r) and stop(r) and not group['acks'][-1]['accepted']
    else:
        tests[tag+'/撤旧']=not group['acks'][-1]['accepted'] and stop(r)
        tests[tag+'/未送达报告']=any(t.get('out_error')=='OUTPUT_UNAVAILABLE' for t in group['rows']) or any(t.get('error')=='OUTPUT_UNAVAILABLE' for t in group['timers'])
summary['independent']=tests
summary['failed']=[k for k,v in tests.items() if not v]
print(json.dumps(summary,ensure_ascii=False,indent=2))
if '--assert' in sys.argv and summary['failed']:sys.exit(1)

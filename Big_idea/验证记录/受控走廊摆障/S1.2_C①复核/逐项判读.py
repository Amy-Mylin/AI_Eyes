"""从新输出独立算墙界与通过时间，生成可供回归判失败的明细。--assert 只用于要求所有反例关闭时。"""
import json,sys,math
from pathlib import Path
from collections import Counter
local=Path(__file__).resolve().parent
archives=Path(sys.argv[1])/'专项回归'
evidence=Path(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]!='--assert' else local
def read(path):return json.loads(path.read_bytes())
radius=math.hypot(.497/2+.05,.245/2+.05)+.035+.025
counts=Counter()
checks={}
report={}
for path in sorted(archives.glob('cross_*.json')):
    x={}
    for row in read(path):
        key=(row['sign'],row['ideal'],row['branch'])
        xp,t=x.get(key,(row['sign']*.43,4.6))
        gap=row['t']-t
        vx=row['sign']*.58
        angle=math.atan2(vx,.47)*dict(turn=1,straight=0,gradual=(row['step']+1)/3)[row['branch']]
        xp+=math.hypot(vx,.47)*gap*math.sin(angle)
        x[key]=(xp,row['t'])
        budget=.75*(.9+max(.25,gap+.02))+.035
        outer=abs(xp+budget*math.sin(angle))+radius
        assert abs(outer-row['wall_edge'])<1e-8
        if not row['ideal']:
            assert not row['trend']['plane_check'] and abs(row['trend']['relative_bound_m']-.07)<1e-8
        if row['branch']=='straight':
            counts['同速直行采样']+=1
            counts['同速直行不通']+=int(row['status']!='可通行')
        if outer>=1.5:
            counts['越界采样']+=1
            counts['越界却可通行']+=int(row['status']=='可通行')
            if row['step']==0:
                ev=row['output']['events']
                assert ev[-1]['data']['priority']=='emergency' and not row['side']
                if row['previous_event']:
                    assert ev[0]['data']['target_event_id']==row['previous_event']
for hz in ['15','30']:
    on=read(archives/f'fork_{hz}.json')
    off=read(archives/f'strict_{hz}.json')
    assert len(off)==len(on)
    for a,b in zip(on,off):
        assert all(a[k]==b[k] for k in ('seq','x','z','vx','vz','now'))
        assert b['bound']==.07 and not b['plane']
        outer=b['x']+.8975*b['vx']/math.hypot(b['vx'],b['vz'])+radius
        assert abs(b['outer_budget']-outer)<1e-9
        for mode,r in [('开',a),('关',b)]:
            if outer>=1.5:
                counts[mode+'越界分叉']+=1
                counts[mode+'越界停步事件']+=int(r['status']!='可通行' and any(e.startswith('停下') for e in r['events']))
            if r['vx']==.375:
                counts[mode+'正常分叉']+=1
                counts[mode+'正常可通行']+=int(r['status']=='可通行')
report['交付分叉']=dict(counts)
report['交付接回']=[]
for file in sorted(archives.glob('pace_*.json')):
    a=read(file)
    for speed,b in a['branches'].items():
        r=b['tail'][-1]
        h=1.025 if file.stem=='pace_2.5' else .8975
        prediction=14.22+(h+.38+radius)/r['progress_speed_m_s']+(h-.035)/.75
        assert abs(prediction-r['straight'][0]['through_s'])<1e-7
        assert not any(p['passed'] or p['rejoined'] for p in a['prefix']+b['tail'][:-1])
        assert r['rejoined'] and not r['passed'] and b['limited']['rejoined']==(prediction<22.5)
        report['交付接回'].append([file.stem,speed,r['seq'],r['now'],prediction,b['limited']['status']])
for p in sorted(archives.glob('resume_*.json')):
    q=read(p)
    for mode in ('queued','started'):
        b=q['branches'][mode]
        assert b['after']['output']['current']==q['log'][-1]['output']['current']
        assert b['after']['output']['resume']['until_ms']==q['deadline'] and all(a['accepted'] for a in b['receipts'])
    assert q['branches']['timeout']['timeout']['output']['error']=='OUTPUT_UNAVAILABLE'
report['全程关闭']=[dict(name=r['case'],profile=r['hz'],frames=r['same_input'],reject=r['strict']['rejects'],
    first=r['strict']['first']['seq'],first_s=r['strict']['first']['now'],first_status=r['strict']['first']['status'],
    original_reject=r['ideal_rejections'],joins=r['strict']['joins']) for r in read(evidence/'全程对照.json')]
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
report['独立对照']=checks
report['不符合预期']=[k for k,v in checks.items() if not v]
print(json.dumps(report,ensure_ascii=False,indent=2))
if '--assert' in sys.argv and report['不符合预期']:raise SystemExit(1)

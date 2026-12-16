"""锁定本轮涉及的最小范围。不同交付分别列出来源；不要求其他目录静止。"""
from pathlib import Path
import hashlib,json,subprocess
root=Path.cwd()
a=Path('A_Eyes_Online')
m=a/'Main_Control'
t=a/'联网链路测试'
r=Path('Big_idea/验证记录/整机联调')
c=Path('Scene_Capture/captures/20261109_165408')
nav=Path('Main_Control/route_navigation')
integration=Path('Main_Control/integration')
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
b2=t/'整机联调/本机回放结果.json'
b3=t/'短路线导航/20261215_本机回放_v2.json'
v4=t/'短路线导航/第二轮/验证输出_v4.json'
names={'route':nav/'evidence/development_route.json','capture_manifest':c/'capture.json',
       'navigation_source':nav/'navigation.py','route_task_source':integration/'route_rejoin.py',
       'wrapper_source':m/'short_route/__init__.py','replay_source':m/'short_route/replay.py',
       'verify':t/'短路线导航/第二轮/verify.py','checked':m/'short_route/checked.py','builder':m/'corridor/route_evidence.py'}
names.update(task=names['route_task_source'],navigation=names['navigation_source'])
for i in (69,70,71,72):
    for k in ('rgb','depth'):names[k+'_'+str(i)]=c/k/f'f{i:05d}.png'
paths=[*names.values(),b2,b3,v4,integration/'replay_route_rejoin.py',m/'wearable_session/run.py',m/'wearable_session/joint.py',
       m/'a_eyes_online/intent.py',m/'corridor/space.py',t/'受控走廊/scenes.py',Path('Main_Control/spatial_check/engine.py'),
       Path('Main_Control/spatial_check/results/resume-20261110/round5-final/real_112_audit.json'),
       r/'B②/验证结果.md',r/'B③/验证结果.md',r/'B③/第二轮/验证结果.md',r/'B②/第二轮/验证结果.md',
       *sorted((t/'整机联调/第二轮').glob('联跑*.json')),Path('Big_idea/AI眼镜校园导航、行走引导与避障主方案.md')]
paths.extend(Path(x['archive']) for x in load(b2)['corridor'])
hashes={p.as_posix():sha(p) for p in paths if p.is_file()}
comparison={}
for path in [b3,v4,*sorted((t/'整机联调/第二轮').glob('联跑*.json'))]:
    ref=load(path)['source_sha256']
    matches=[];different={}
    for k,v in ref.items():
        if isinstance(v,dict):p=Path(v['path']);h=v['sha256']
        elif k in names:p=names[k];h=v
        else:continue
        if sha(p)==h:matches.append(k)
        else:different[k]=[h,sha(p)]
    comparison[path.name]=dict(matched=matches,changed=different)
print(json.dumps(dict(head=subprocess.check_output(['git','-C',str(a),'rev-parse','HEAD']).decode().strip(),files=hashes,comparison=comparison),ensure_ascii=False,indent=2))

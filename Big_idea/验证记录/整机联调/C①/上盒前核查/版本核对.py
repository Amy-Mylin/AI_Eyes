"""锁定送审的两组依赖和原反例，不采集工作区无关文件。"""
from pathlib import Path
import hashlib,json,sys,subprocess
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
j=Path('Big_idea/验证记录/整机联调')
d=j/'B②/上盒前核查'
v=j/'B③/上盒前核查'
old=j/'C①/第二轮修正'
a=Path('A_Eyes_Online')
m=a/'Main_Control'
w=m/'wearable_session'
two=a/'联网链路测试/整机联调/上盒前核查'
three=a/'联网链路测试/短路线导航/上盒前核查'
cur=two/'当前检查器短联跑.json'
assert sha(cur).startswith('3483ff24cc3ef0ab')
s=read(cur)['source_sha256']
files={Path(x['path']):x['sha256'] for x in s.values()}
b=read(three/'验证输出.json')['source_sha256']
for k,p in dict(checker=m/'short_route/checked.py',builder=m/'corridor/route_evidence.py',joint=w/'joint.py',
                c1_input=old/'独立对照.py',verify=three/'verify.py',route=Path(s['route_package']['path'])).items():
    assert sha(p)==b[k]
    files[p]=b[k]
for p,h in [(w/'stationary_stop_adapter.py','574502f7bf22'),(w/'box_preflight.py','aa3bd9caa6c1')]:
    assert sha(p).startswith(h)
for row in read(two/'只读候选入口_最终.json')['files'].values():files[Path(row['path'])]=row['sha256']
for p in (w/'run.py',w/'box_preflight.py',w/'verify_stationary_stop.py',w/'verify_second_round_fix.py',
          old/'静音回执.py',d/'验证结果.md',v/'验证结果.md',d/'静音回执最终复跑.json',d/'C①等锁全例最终.json',
          two/'定点边界交付.json',two/'只读候选入口_最终.json',cur,three/'验证输出.json',
          Path('Main_Control/spatial_check/results/resume-20261110/round5-final/real_112_audit.json'),
          Path('Main_Control/spatial_check/engine.py'),m/'corridor/space.py',a/'联网链路测试/受控走廊/scenes.py'):
    files[p]=sha(p)
ref=read(a/'联网链路测试/短路线导航/第二轮/验证输出_v4.json')['source_sha256']
for i in (69,70):
    for k in ('rgb','depth'):
        files[Path(s['capture_manifest']['path']).parent/k/f'f{i:05d}.png']=ref[f'{k}_{i}']
assert all(sha(p)==h for p,h in files.items())
print(json.dumps(dict(head=subprocess.check_output(['git','-C',str(a),'rev-parse','HEAD']).decode().strip(),
    files={p.as_posix():h for p,h in files.items()}),indent=2,ensure_ascii=False))

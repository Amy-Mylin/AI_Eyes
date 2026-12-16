from pathlib import Path
import json,hashlib,sys
base=Path('Big_idea/验证记录/整机联调')
app=Path('A_Eyes_Online')
src=app/'Main_Control'
w=src/'wearable_session'
f=app/'联网链路测试/整机联调/第二轮修正'
c=base/'主控/第二轮'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
ref=f/'当前依赖短联跑.json'
assert sha(ref)=='39ddb73936e89e2f1edb1611851a29d6f9f5dc699d633cf307405d04f2676e41'
sources=read(ref)['source_sha256']
files=[Path(d['path']) for d in sources.values()]
assert all(sha(Path(d['path']))==d['sha256'] for d in sources.values())
assert sha(src/'short_route/checked.py')=='a314aec3a103baa22ef8360e53ca232db163c0c00244716009fa9363ee2e4e24'
assert sha(w/'stationary_stop_adapter.py').startswith('e694ac5dc674')
files.extend([w/name for name in ('run.py','verify_second_round_fix.py','stationary_stop_adapter.py','verify_stationary_stop.py')])
files.extend([c/'主控抽查.py',c/'失证时刻对照.py',c/'复核结论.md',base/'C①/第二轮/联跑反例.py',
    base/'B③/第二轮修正/验证结果.md',base/'B②/第二轮修正/验证结果.md',
    f/'定点反例最终结果.json',ref,app/'联网链路测试/受控走廊/scenes.py',src/'corridor/space.py',Path('Main_Control/spatial_check/engine.py')])
for n in ('主控抽查最终','失证时刻修正后','C①反例修正后'):files.append(base/'B②/第二轮修正'/(n+'.json'))
for k in ('rgb','depth'):
    for i in (69,70):files.append(Path('Scene_Capture/captures/20261109_165408')/k/f'f{i:05d}.png')
print(json.dumps({p.as_posix():sha(p) for p in files},ensure_ascii=False,indent=2))

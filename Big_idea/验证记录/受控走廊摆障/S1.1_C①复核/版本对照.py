"""按已核对的归档载入 S1 内存副本，和 S1.1 比较。仅执行相同的离线合成片段。"""
from 反例 import *
from scenes import FULL
import types

def old(name):
    p=base/'S1.1'/('S1_'+name+'.py.txt')
    manifest=json.loads((base/'S1/summary.json').read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['code']['A_Eyes_Online/Main_Control/corridor/'+name+'.py']
    mod=types.ModuleType('corridor.s1_'+name)
    exec(compile(p.read_bytes(),str(p),'exec'),vars(mod))
    return mod

def make(version,boxes):
    c=Run('ab',boxes)
    if version=='S1':
        c.agent=old('decision').Corridor(L,K,.001)
        class Legacy(old('silent').SilentOutput):
            def step(self,*args,**kwargs):
                return dict(super().step(*args,**kwargs),error=None) # 旧输出无此字段，仅供采集器读取
        c.output=Legacy('ab')
    return c

def edge(version,hz):
    # 同速，固定观测位置和分叉前轨迹。S1 与 S1.1 复用同一批合成深度。
    c=make(version,())
    v=math.hypot(.58,.47)
    for z in np.linspace(-2.2,0.,9):
        c.step(.43,float(z),active=False)
    n=round(.4*hz)
    for i in range(1,n+1):
        last=advance(c,9+i,4.2+i/hz,.43,v*i/hz)
    rows={'before':last}
    for mode,vx,vz in [('straight',0,v),('turn',.58,.47)]:
        branch=deepcopy(c)
        rows[mode]=[]
        for j in range(1,4):
            x,z=.43+vx*j/hz,.4*v+vz*j/hz
            r=advance(branch,9+n+j,4.6+j/hz,x,z)
            r.update(vx=vx,vz=vz,true_deg=math.degrees(math.atan2(vx,vz)),
                outer_budget=x+R+B*vx/v,outer_speed=x+R+vx*1.15)
            rows[mode].append(r)
    return rows

def resume(version):
    c=make(version,(FULL,)).approach()
    c.step()
    c.boxes=()
    out=[]
    for _ in range(3):
        r=c.step(review=True)
        out.append({k:r[k] for k in ('seq','status','proposal','output')})
    return out

if __name__=='__main__':
    print(json.dumps({version:dict(edge={hz:edge(version,hz) for hz in (15,30)},resume=resume(version)) for version in ('S1','S1.1')},ensure_ascii=False,indent=2))



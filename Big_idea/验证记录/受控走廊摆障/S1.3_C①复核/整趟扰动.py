"""沿同一条 C02 完整轨迹，关收紧。依次考察全程独立深度扰动、缓慢侧看与更远的尽头墙。
保持所有人体、时限与相机参数；只改输入。停步后仍给预置轨迹只用于定位故障，不能证明佩戴者走完。
"""
from 复核输入 import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
def longer_hall(x,z):
    # 与原渲染同一针孔相机，把尽头从 6.8 米移至 16.8 米，其他墙、地面、顶面及纸箱位置不变。
    raw,pose=render((BOX,),x,z)
    vectors=RAYS@pose[:3,:3].T
    pos=pose[:3,3]
    with np.errstate(divide='ignore',invalid='ignore'):
        depth=np.maximum(([-1.5,0,-5]-pos)/vectors,([1.5,2.7,16.8]-pos)/vectors).min(axis=-1)
        u=([BOX[0],0,BOX[2]]-pos)/vectors
        v=([BOX[1],BOX[4],BOX[3]]-pos)/vectors
        entry=np.minimum(u,v).max(axis=-1)
        leave=np.maximum(u,v).min(axis=-1)
        depth=np.where((leave>=entry)&(entry>0),np.minimum(depth,entry),depth)
    return np.where((depth>=.30)&(depth<8.),np.rint(depth*1000),0).astype(np.uint16)

def run(arg):
    hz,mode=arg
    p=points('C02_right')
    c=Session()
    rows=[]
    for i,t in schedule(hz,13.2):
        x,z=at(p,t)
        # 两秒钟内从正向看向右侧，再看回前方。支点沿原轨迹，不另加头部平移。
        yaw=30*math.sin(math.pi*(t-8)/2)**2 if mode=='侧看' and 8<t<10 else 0.
        options={}
        if mode=='远端':
            options.update(custom=longer_hall(x,z),mode='long')
        if mode.startswith('独立'):
            options.update(mode='noise',mm=int(mode[-1]),seed=i+130000)
        r=c.step(i,t,x,z,boxes=(BOX,),yaw=yaw,active=t>=4.2,**options)
        if t>=4.2:rows.append(r)
    out=summary(rows)
    intervals=[]
    for a,r in enumerate(rows):
        if r['status']=='可通行':
            if intervals and 'resumed' not in intervals[-1]: intervals[-1].update(resumed=r['seq'],basis=r['reason'])
        else:
            if a==0 or rows[a-1]['status']=='可通行':
                intervals.append(dict(first=r['seq'],why=r['reason']))
            intervals[-1]['last']=r['seq']
    out.update(profile=hz,mode=mode,runs=intervals,counts=Counter(r['status'] for r in rows),
        causes=Counter(r['reason'] for r in rows if r['status']!='可通行'),
        incomplete=sum(not (r['depth'] or {}).get('complete',False) for r in rows),
        conflict=sum((r['depth'] or {}).get('conflict',False) for r in rows),
        end_matched=sum('end' in (r['depth'] or {}).get('surfaces',{}) for r in rows),
        first_motion_problem=next((r for r in rows if not (r['depth'] or {}).get('directions')),None),
        last=rows[-1])
    return out
if __name__=='__main__':
    jobs=[('15','独立3'),('30','独立3'),('15','侧看'),('15','远端'),('15','独立1'),('15','独立6')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        print(json.dumps(list(pool.map(run,jobs)),ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item()))


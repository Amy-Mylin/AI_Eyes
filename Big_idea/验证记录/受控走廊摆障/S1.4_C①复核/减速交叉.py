"""主控固定空廊。最近 0.4 秒允许平缓减速；从首帧保持相同截止。
真实末速 0.2 时，按原模型在 12.9 秒内来不及通过。非零微小位姿更新、准确位姿、重帧和常速作对照。
"""
from pathlib import Path
import sys,math,json
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'S1.3_C①复核'))
from 复核输入 import Session,R,B,np,render

def run(job):
    hz,path,limit=job
    slow=.20
    fast=.35
    terminal=fast if path=='常速' else slow
    first=slow if path=='慢速' else fast
    # 以 4.60 秒、z=0 为分界。分界前后速度连续，最后 0.2 秒从 .35 线性减到 .20。
    def z(u):
        if u<=-.2:return first*(u+.2)-.10*(first+terminal)
        return terminal*u-(first-terminal)*u*u/.40
    s=Session()
    for i,p in enumerate(np.linspace(-2.2,z(-.4),9),1):
        s.step(i,round(1+(i-1)*.4,3),0.,float(p),active=False,until=limit)
    n=round(.4*hz)
    for j in range(1,n+1):
        prev=s.step(9+j,4.2+j/hz,0.,z((j-n)/hz),active=False,until=limit)
    # 用相机矩阵平移之差精确复现旧位姿，避免安装偏移加减导致浮点末位不一致。
    repeat=render((),0.,0.)[1][2,3]-render((),0.,terminal/hz)[1][2,3]
    rows=[]
    # 仅改变末帧。偏差组保持末端墙回波以外所有像素不变。
    for mm in (0,-2,-3,-4):
        for label,e in [('准确',0.),('重复',repeat),('更新0.1毫米',repeat+.0001),('多报2毫米',.002)]:
            q=deepcopy(s).step(10+n,4.6+1/hz,0.,terminal/hz,error=(0.,e),until=limit,
                                mode='end_offset' if mm else 'clean',mm=mm)
            assert abs(q['true_velocity'][1]-terminal)<1e-7
            if label=='重复':assert q['pose_sha']==prev['pose_sha']
            actual=q['now']+(B+.38+R)/terminal+1.15
            rows.append(dict(label=label,mm=mm,need=actual,false_go=q['status']=='可通行' and actual>=limit,row=q))
    return dict(hz=hz,path=path,limit=limit,terminal=terminal,previous=prev,rows=rows)
if __name__=='__main__':
    jobs=[(h,p,12.9) for h in (15,30) for p in ('减速','慢速','常速')]+[(30,'减速',45.)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        print(json.dumps(list(pool.map(run,jobs)),ensure_ascii=False,indent=2,default=lambda x:x.item(),allow_nan=False))


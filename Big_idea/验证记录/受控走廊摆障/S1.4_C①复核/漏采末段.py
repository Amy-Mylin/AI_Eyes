"""关理想优化。连续观测、真实跳号和仅时标缺口共享前缀，使用精确位姿和原始合成深度。
在 0.20 秒内比较同速直行、向内轻微摆动后靠墙，以及单向平滑提速偏转。
预期：若相同端点允许越墙和未越墙两种解释，缺观测时不应确认通行。
"""
from pathlib import Path
import sys,math,json
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'S1.3_C①复核'))
from 复核输入 import Session,R,B,np
T=.2
def run(job):
    hz,sign,kind=job
    # 摆动：x 偏移为 .30*T*(u^3-u^2)，端点相同，最大向内偏移 8.89 毫米。
    # 单向：纵向分量从 .3 线性增至 .6，最后 .06 秒横向分量由 0 线性增至 .36。
    x0,v=(.8,.6) if kind=='摆动' else (.70,.30)
    def path(t):
        u=t/T
        if kind=='摆动':
            return .30*T*(u**3-u**2),v*t,.30*(3*u*u-2*u),v
        late=max(0.,t-.14)
        return 3*late**2,.30*t+.75*t**2,6*late,.30+1.5*t
    a=Session()
    for i,z in enumerate(np.linspace(-2.2,0,9),1):
        a.step(i,round(1+(i-1)*.4,3),sign*x0,float(z),active=False)
    n=round(.4*hz)
    pre=[]
    for j in range(1,n+1):
        pre.append(a.step(9+j,4.2+j/hz,sign*x0,v*j/hz))
    assert all(r['status']=='可通行' for r in pre)
    end=path(T)
    count=round(T*hz)
    cases=[]
    for mode in ('连续','跳号','仅时标'):
        for label in ('真实偏转','同终点直线','维持前进'):
            b=deepcopy(a)
            rows=[]
            timer=[]
            watch=b.output.watch
            if mode!='连续' and watch:
                assert not b.output.expire(watch[1]-1)
                timer=b.output.expire(watch[1])
            for k in (range(1,count+1) if mode=='连续' else [count]):
                t=k/hz
                if label=='真实偏转':
                    dx,dz,vx,vz=path(t)
                elif label=='同终点直线':
                    vx,vz=end[0]/T,end[1]/T
                    dx,dz=(t*vx,t*vz) if k!=count else end[:2]
                else:
                    dx,dz,vx,vz=0.,v*t,0.,v
                assert math.hypot(vx,vz)<=.75+1e-8
                seq=9+n+(1 if mode=='仅时标' else k)
                r=b.step(seq,4.6+t,sign*(x0+dx),.4*v+dz)
                r.update(vx=sign*vx,vz=vz,terminal_deg=sign*math.degrees(math.atan2(vx,vz)),
                    terminal_outer=x0+dx+R+B*vx/math.hypot(vx,vz),speed_outer=x0+dx+R+vx*1.15)
                r['chord_velocity']=r.pop('true_velocity')
                r['chord_deg']=r.pop('heading')
                r['chord_outer']=r.pop('outer')
                rows.append(r)
            q=rows[-1]
            # 再来一帧，继续保持真实末端分量。用于检查撤销时间，不证明用户执行。
            after=b.step(q['seq']+1,4.8+1/hz,q['x']+sign*vx/hz,q['z']+vz/hz)
            cases.append(dict(mode=mode,label=label,watch=watch,timer=timer,rows=rows,after=after))
        if mode!='连续':
            p,q=[case['rows'][-1] for case in cases[-3:-1]]
            assert all(p[k]==q[k] for k in ('t','seq','depth_sha','pose_sha','events','angles_deg','status'))
            assert p['terminal_outer']>=1.5>q['terminal_outer'] and p['speed_outer']>=1.5
    return dict(kind=kind,hz=hz,sign=sign,prior=pre[-1],cases=cases)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[(hz,s,k) for hz in (15,30) for s in (1,-1) for k in ('单向','摆动')]
        print(json.dumps(list(pool.map(run,jobs)),ensure_ascii=False,indent=2,default=lambda x:x.item(),allow_nan=False))

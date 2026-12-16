"""同一空廊、相同支点速度上限，精确 Z16 与位姿，左右镜像。
0.20 秒内方向匀速转 45 度。对照为维持前进，以及沿弦直走到同一终点。
后一条在漏采时与转弯对传感器给出相同输入，但两者末端方向不同。"""
from 复核输入 import *
from concurrent.futures import ProcessPoolExecutor

def test(hz):
    cases=[]
    v=.68
    duration=.2
    w=math.pi/4/duration
    def arc(u):
        return v/w*(1-math.cos(w*u)),v/w*math.sin(w*u)
    end=arc(duration)
    for sign in (-1,1):
        a=Session()
        for i,z in enumerate(np.linspace(-2.2,0.,9),1):
            a.step(i,round(1+(i-1)*.4,3),sign*.55,float(z),active=False)
        n=round(.4*hz)
        start=[]
        for j in range(1,n+1):
            start.append(a.step(9+j,4.2+j/hz,sign*.55,v*j/hz))
        assert all(r['status']=='可通行' for r in start)
        count=round(duration*hz)
        for mode in ('圆弧','同终点直线','同速直行'):
            for sparse in (False,True):
                c=deepcopy(a)
                rs=[]
                for j in ([count] if sparse else range(1,count+1)):
                    u=j/hz
                    if mode=='圆弧':
                        dx,dz=arc(u)
                        vx,vz=v*math.sin(w*u),v*math.cos(w*u)
                    elif mode=='同终点直线':
                        vx,vz=end[0]/duration,end[1]/duration
                        dx,dz=(vx*u,vz*u) if j<count else end
                    else:
                        dx,dz=0.,v*u
                        vx,vz=0.,v
                    q=c.step(9+n+j,4.6+u,sign*(.55+dx),.4*v+dz)
                    # 匀速圆弧的瞬时切线已知，深度没有直接提供它。按当前切线计算原预算。
                    q.update(tangent_deg=sign*math.degrees(math.atan2(vx,vz)),
                        outer_tangent=.55+dx+R+B*vx/math.hypot(vx,vz),outer_at_speed=.55+dx+R+vx*1.15)
                    q['chord_deg']=q.pop('heading')
                    q['outer_chord']=q.pop('outer')
                    q['chord_velocity']=q.pop('true_velocity')
                    rs.append(q)
                cases.append(dict(hz=hz,side=sign,mode=mode,drop=sparse,missing=count-1 if sparse else 0,
                        prev_seq=start[-1]['seq'],prior_event=start[-1]['current'],rows=rs))
        # 仅在丢失中间观测时两路输入逐项相同，假定姿态、相机、时间和用户朝向相同。
        x,y=cases[-5]['rows'][0],cases[-3]['rows'][0]
        assert all(x[k]==y[k] for k in ('pose_sha','depth_sha','seq','now','status','events','angles_deg'))
        assert x['outer_tangent']>1.5>y['outer_tangent']
    return cases
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        print(json.dumps([g for groups in pool.map(test,[15,30]) for g in groups],ensure_ascii=False,indent=2))

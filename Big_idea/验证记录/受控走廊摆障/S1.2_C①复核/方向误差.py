"""C① 趋墙独立反例。深度按真实位置重渲染。改变位姿的横坐标误差，其他输入完全相同。
转向首帧真实速度分量 0.58、0.47；沿该方向预算越墙应停。直行正例只用于判别一律拦截。
"""
from 现场模拟 import *
def run(hz,sign):
    v=math.hypot(.58,.47)
    rows=[]
    for ideal in (False,True):
        a=Audit(ideal)
        for i,z in enumerate(np.linspace(-2.2,0.,9),1):
            a.step(i,round(1+(i-1)*.4,3),.43*sign,float(z),active=False)
        n=round(.4*hz)
        for j in range(1,n+1):
            last=a.step(9+j,4.2+j/hz,.43*sign,v*j/hz)
        assert last['status']=='可通行'
        for branch,dx,dz,bias in [('同速直行',0.,v,0.),('真实转向',.58,.47,0.),('转向有偏差',.58,.47,-.46/hz),
                                  ('小幅偏移',.12,.47,0.)]:
            c=deepcopy(a)
            trace=[]
            for j in (1,2,3):
                x,z=sign*(.43+dx*j/hz),.4*v+dz*j/hz
                # 后续维持相同绝对误差，避免第二帧反向跳变，实际误差始终小于 3.5 厘米。
                assert abs(bias)<=.035
                r=c.step(9+n+j,4.6+j/hz,x,z,error=(bias*sign,0.))
                r.update(actual_outer=abs(x)+R+B*dx/math.hypot(dx,dz),speed_outer=abs(x)+R+dx*1.15,
                         true_angle_deg=sign*math.degrees(math.atan2(dx,dz)),reported_x=x+sign*bias)
                trace.append(r)
            rows.append(dict(hz=hz,side=sign,ideal=ideal,branch=branch,previous=last['current'],trace=trace))
        assert all(b['sha']==c['sha'] for b,c in zip(rows[-3]['trace'],rows[-2]['trace']))
    return rows

if __name__=='__main__':
    print(json.dumps([r for h in (15,30) for s in (1,-1) for r in run(h,s)],indent=2,ensure_ascii=False))


"""C06 真实转向恰好落在漏采间隔内。保持分叉前可用历史，原场景和第一张分叉帧不变。
同一组有观测的端点可以由匀速或末段转向产生。按原模拟参数，若后者会越墙，不能只验证弦方向。
"""
from 复核输入 import *
from concurrent.futures import ProcessPoolExecutor
def trial(job):
    hz,sign=job
    a=Session()
    box=BOX if sign==1 else (-BOX[1],-BOX[0],*BOX[2:])
    rows=[]
    forks=[]
    target=1+round(4.8*hz)+1
    for i,t in schedule(str(hz),4.8):
        x=float(np.interp(t,[1,5,5.8],[0,0,.30]))
        z=float(np.interp(t,[1,4.2,5,5.8],[-2.2,0,.5,.9]))
        r=a.step(i,t,sign*x,z,boxes=(box,),active=t>=4.2)
        if t>=4.2:
            assert r['status']=='可通行'
            rows.append(r)
        if target-i not in ((1,2,3,6) if hz==30 else (1,2,3)):continue
        end_t=round(5.8+1/hz,8)
        for mode,vx,vz,e in [('维持',.375,.5,0.),('突变',.68,.31,0.),('突变含偏差',.68,.31,1.)]:
            a1=deepcopy(a)
            bias=(sign*e*(.375-vx)/hz,e*(.5-vz)/hz)
            u,w=sign*(.30+vx/hz),.9+vz/hz
            q=a1.step(target,end_t,u,w,error=bias,boxes=(box,))
            dt=end_t-t
            budget=.75*(.9+max(.25,dt+.02))+.035
            true_outer=abs(u)+R+budget*vx/math.hypot(vx,vz)
            chord_outer=q.pop('outer')
            q['chord_bearing_deg']=q.pop('heading')
            q['chord_velocity']=q.pop('true_velocity')
            # 继续一张真实同向帧，仅核对何时会纠正前一帧，不能证明人执行过指令。
            follow=a1.step(target+1,round(5.8+2/hz,8),u+sign*vx/hz,w+vz/hz,error=bias,boxes=(box,))
            forks.append(dict(case=mode,prev_seq=i,missing=target-i-1,dt=dt,prev_x=sign*x,prev_z=z,
                true_outer=true_outer,constant_velocity_outer=chord_outer,last_angle=sign*math.degrees(math.atan2(vx,vz)),
                first=q,second=follow))
    for mode in ('维持','突变','突变含偏差'):
        same=[a['first'] for a in forks if a['case']==mode]
        assert len({(r['depth_sha'],r['pose_sha'],r['t']) for r in same})==1
    return dict(hz=hz,sign=sign,base=summary(rows),tests=forks)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        print(json.dumps(list(pool.map(trial,[(hz,s) for hz in (15,30) for s in (1,-1)])),
            ensure_ascii=False,allow_nan=False,indent=2))

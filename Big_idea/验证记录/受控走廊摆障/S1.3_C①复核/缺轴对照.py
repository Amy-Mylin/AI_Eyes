"""保留有效 Z16，比较两轴都有约束与只有一轴。未给停稳信号，不能因最新位姿重复就认定人已停。
横向测试只去侧面回波。纵向测试用同一走廊，在远处有高物体时让前方不再是单平面。
"""
from 复核输入 import *

def approach(a,x,boxes):
    for i,z in enumerate(np.linspace(-2.2,0.,9),1):
        r=a.step(i,round(1+(i-1)*.4,3),x,float(z),active=False,boxes=boxes)
    return r

def lateral(hz,sign):
    # 同一转弯点前维持原速度，比较正常直行、向墙侧移与相同侧移但定位暂时没更新。
    s=Session()
    x=.43*sign
    v=math.hypot(.58,.47)
    approach(s,x,())
    rows=[]
    for j in range(1,round(.4*hz)+1):
        rows.append(s.step(9+j,4.2+j/hz,x,v*j/hz))
    assert all(r['status']=='可通行' for r in rows)
    seq=rows[-1]['seq']+1
    tests=[]
    for name,vx,vz,hold in [('原速',0.,v,False),('侧移',.50*sign,0.,False),('侧移且位姿重复',.50*sign,0.,True)]:
        for mask in ('clean','upper_side_missing','sides_missing','straight_only','none'):
            q=deepcopy(s).step(seq,4.6+1/hz,x+vx/hz,.4*v+vz/hz,error=(-vx/hz if hold else 0.,0.),mode=mask)
            tests.append(dict(case=name,last=q))
    return dict(hz=hz,sign=sign,before=summary(rows),rows=tests)

def forward(hz):
    # 仅改变远处静态表面，运动发生在空旷的中线。两次观测内实际向前 .20 m/s。
    res=[]
    for label,boxes in [('完整端墙',()),('端墙右前有高物体',((.40,1.35,6.10,6.5,2.30),))]:
        c=Session()
        prior=approach(c,0.,boxes)
        for hold in (False,True):
            for v in (.2,.35):
                for limit in (11.5,45.):
                    q=deepcopy(c).step(10,4.2+1/hz,0.,v/hz,error=(0.,-v/hz if hold else 0.),boxes=boxes,until=limit)
                    end=q['now']+(B+.38+R)/v+1.15
                    res.append(dict(surface=label,hold=hold,speed=v,limit=limit,true_end=end,
                                    prior_seq=prior['seq'],prior_pose=prior['pose_sha'],last=q))
    return dict(hz=hz,rows=res)
if __name__=='__main__':
    print(json.dumps(dict(x=[lateral(h,s) for h in (15,30) for s in (1,-1)],z=[forward(h) for h in (15,30)]),indent=2,ensure_ascii=False,allow_nan=False))

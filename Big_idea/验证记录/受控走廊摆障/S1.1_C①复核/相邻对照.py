"""C①，独立检查近期横移及慢走。以实际轨迹和墙面为判据，不调用被测扫掠计算真值。"""
from 反例 import *
def edge():
    # 沿右侧走，先固定足够久的正向，分支只改最后的运动方向，速度相同。
    results={}
    v=math.hypot(.50,.52)
    for hz in (15,30):
        c=Run('edge',())
        for z in np.linspace(-2.2,0.,9):
            c.step(.70,float(z),active=False)
        n=round(.4*hz)
        for i in range(1,n+1):
            last=advance(c,9+i,4.2+i/hz,.70,v*i/hz)
        results[str(hz)+'/before']=last
        for mode,vx,vz in [('same',0,v),('turn',.50,.52)]:
            branch=deepcopy(c)
            trace=[]
            for j in range(1,1+round(.2*hz)):
                x,z=.70+vx*j/hz,.4*v+vz*j/hz
                r=advance(branch,9+n+j,4.6+j/hz,x,z)
                r.update(vx=vx,vz=vz,true_deg=math.degrees(math.atan2(vx,vz)),
                    outer_budget=x+R+B*vx/v,outer_speed=x+R+vx*1.15,outer_09=x+R+vx*.9)
                trace.append(r)
            results[str(hz)+'/'+mode]=trace
    return results

def rejoin():
    # 原轨迹最后一段才减速，避免刚结束横移时突然减速引起其他拒绝。
    seed=original('C02_right',33)
    results={}
    for hz in (2.5,15,30):
        for speed in (.35,.20):
            c=deepcopy(seed)
            trail=[]
            for j in range(1,round(2*hz)+1):
                r=advance(c,33+j,13.8+j/hz,0.,4.49+speed*j/hz)
                trail.append(r)
                if r['joined'] or r['status']!='可通行':
                    break
            results[f'{hz}/{speed}']=trail
    return results

if __name__=='__main__':
    print(json.dumps(dict(edge=edge(),slow=rejoin()),ensure_ascii=False,indent=2,allow_nan=False))

"""完整等间隔 C06。分叉前与 B① 同步，不读取候选结果生成输入。"""
from 反例 import *
from rates import schedule
def run(hz):
    case=Run('turn', (BOX,))
    n=0
    trace=[]
    for seq,t in schedule(str(hz),4.8):
        x=float(np.interp(t,[1,5,5.8],[0,0,.30]))
        z=float(np.interp(t,[1,4.2,5,5.8],[-2.2,0,.5,.9]))
        if t<4.2:
            raw,pose=render(case.boxes,x,z)
            row=case.agent.consume(seq=seq,t=t,now=t+.02,deadline=t+.5,key=('turn','sim-Z16',1),
                raw=raw,pose=pose,up=[0,1,0],confirmed=[0,0,1],scene_until=45.,
                digest=hashlib.sha256(raw.tobytes()).hexdigest(),active=False)
            case.output.step(row)
            continue
        last=advance(case,seq,t,x,z)
        if t<5.53:
            continue
        # 对照保持原速。测试在途向右偏，仍低于 0.75 m/s。检查下一次观测。
        for vx,vz in [(.375,.5),(.73,.13),(.68,.31),(.62,.41)]:
            u=x+vx/hz
            w=z+vz/hz
            r=advance(deepcopy(case),seq+1,round(t+1/hz,8),u,w)
            r.update(vx=vx,vz=vz,true_deg=math.degrees(math.atan2(vx,vz)),outer_budget=u+R+B*vx/math.hypot(vx,vz),
                     outer_speed=u+R+vx*1.15)
            trace.append(r)
    return trace
if __name__=='__main__':
    print(json.dumps({str(h):run(h) for h in (30,15)},ensure_ascii=False,indent=2))

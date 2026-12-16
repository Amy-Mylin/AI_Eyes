"""无实机动作。真实片段用删去和截短输入检查依赖，另外构造已知几何的反例。"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from 诊断 import Capture, HERE, DATA
from 转向候选 import load, motion


def synthetic(name):
    # 初始向 +Z，+X 为右，-Y 向上。模拟 15 Hz，三秒后分步转动。
    t=np.arange(0.,12.,1/15)
    def ramp(a,b):
        return np.clip((t-a)/(b-a),0,1)
    look=90*ramp(3,4)
    body=90*ramp(4,5.2)
    forward=np.clip(t-5.2,0,None)*.4
    p=np.zeros((len(t),3))
    p[:,2]=.4*np.minimum(t,3.)
    seg=np.zeros(len(t))
    if name=='只转头':
        body[:]=0
        p[:,2]=.4*t
    elif name=='头先身后再走':
        p[:,0]=forward
    elif name=='头不转身体转后走':
        look[:]=0
        p[:,0]=forward
    elif name=='原地转身':
        pass
    elif name=='扭身仍沿原方向':
        p[:,2]=.4*t
    elif name=='转身后视觉断档':
        p[:,0]=forward
        seg[t>4.8]=1
    elif name=='身转向右实际向左':
        p[:,0]=-forward
    elif name=='慢转后走':
        body=look=90*ramp(3,9)
        p[:,0]=.4*np.maximum(t-9.,0)
    elif name=='慢转头直行':
        look=90*ramp(3,9)
        body[:]=0.
        p[:,2]=.4*t
    elif name=='摆腰直行':
        body=15*np.sin(t*np.pi*1.2)
        look=10*np.cos(t*np.pi*1.2)
        p[:,2]=.4*t
    elif name=='慢扭腰直行':
        body=look=90*ramp(3,9)
        p[:,2]=.4*t
    else:
        raise ValueError(name)
    rot=Rotation.from_euler('y',look[:,None],degrees=True).as_matrix()
    p+=rot[:,:,2]*.15
    def yaw(x,n):
        return np.r_[np.full(n,np.nan),x[:-n]-x[n:]]
    a=np.c_[np.arange(len(t)),t,seg,np.zeros((len(t),5)),p,rot.reshape(-1,9)]
    accel=np.c_[t,np.tile([0,-9.81,0],(len(t),1))]
    return motion(a,yaw(look,27),yaw(body,27),yaw(look,9),yaw(body,9),accel)[1]


def confirmed(events):
    return [x['确认秒'] for x in events if '确认秒' in x]


def recorded():
    cap=Capture()
    data=load(1,cap)
    cap.tar.close()
    a,h,b,sh,sb,acc,_=data
    def check(inputs):
        return confirmed(motion(*inputs)[1])
    result={}
    result['正常']=check(data[:6])
    assert len(result['正常'])==1
    # 近似侧拍对时的敏感性仅用于解释动作，算法本身不读取这些时段。
    shifts=[]
    for lo in (13,22):
        for offset in (-.20,0.,.20):
            win=[r for r in data[6] if lo+offset<=float(r['side_s'])<lo+3+offset]
            assert len(win)==45
            shifts.append(dict(起始秒=lo+offset,头部度=round(sum(float(x['head_yaw_deg']) for x in win[8::9]),1),
                裤兜设备度=round(sum(float(x['waist_yaw_deg']) for x in win[8::9]),1)))
    result['三秒区间平移复核']=shifts
    stamp=result['正常'][0]
    for end in (21.,26.,27.,stamp+.04,39.,44.):
        keep=a[:,1]<end
        result[str(end)]=check([x[keep] for x in data[:5]]+[acc[acc[:,0]<end]])
        assert result[str(end)]==([stamp] if end>stamp else [])
    gap=a.copy()
    gap[gap[:,1]>26.2,2]+=1
    result['插入视觉断点']=check((gap,h,b,sh,sb,acc))
    result['去掉身体线索']=check((a,h,np.full_like(b,np.nan),sh,np.full_like(sb,np.nan),acc))
    gap_b=b.copy()
    gap_b[(a[:,1]>=25)&(a[:,1]<25.5)]=np.nan
    result['转动中断开身体线索']=check((a,h,gap_b,sh,sb,acc))
    still=a.copy()
    still[:,8:11]=0.
    result['去掉平移']=check((still,h,b,sh,sb,acc))
    for k in ('插入视觉断点','去掉身体线索','去掉平移','转动中断开身体线索'):
        assert not result[k]
    return result


def pelvis_only():
    # 只检查单一腰转门槛的歧义。公开骨架没有脸朝向，不能当作头部惯性输入。
    rows={}
    for f in sorted((DATA/'20261208_BlindWays预检').glob('*.npy')):
        ar=np.load(f)
        hip=ar[:,19,:2]-ar[:,15,:2]
        yaw=np.rad2deg(np.unwrap(np.arctan2(hip[:,1],hip[:,0])))
        delta=abs(yaw[108:]-yaw[:-108])
        rows[f.stem]=dict(一点八秒最大骨盆转角度=round(float(np.max(delta)),1),
            说明=json.loads(f.with_suffix('.json').read_bytes())['highlevel'])
    return rows


if __name__=='__main__':
    report={'真实A删减输入':recorded(),'合成几何':{},'公开骨架仅看骨盆转角':pelvis_only()}
    for name in ('只转头','头先身后再走','头不转身体转后走','原地转身','扭身仍沿原方向',
                 '转身后视觉断档','身转向右实际向左','慢转后走','摆腰直行','慢转头直行','慢扭腰直行'):
        events=synthetic(name)
        report['合成几何'][name]=events
        print(name,len(events),confirmed(events))
        assert len(confirmed(events))==int(name in ('头先身后再走','头不转身体转后走','慢转后走'))
        assert len(events)<=1
        if name in ('只转头','慢转头直行','摆腰直行'):
            assert not events
    assert len(report['合成几何'])==11
    (HERE/'反例结果.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')

"""C① 新增的合成对照。只复用输入渲染器与 S1 的轨迹。候选仅接收本帧和既往观测。"""
import sys,hashlib,math,json
from copy import deepcopy
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path.cwd()/'A_Eyes_Online/联网链路测试/受控走廊'))
import replay
from scenes import K,L,BOX,FULL,render,RAYS
from rates import schedule
from corridor.decision import Corridor
from corridor.silent import SilentOutput
R=math.hypot(.497/2+.05,.245/2+.05)+.035+.025
B=.75*(.9+.25)+.035
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def sha(m):return hashlib.sha256(m.tobytes()).hexdigest()
def points(name):
    mat=np.array([r['source']['pose'] for r in lines(BASE/'S1'/(name+'.jsonl'))])
    return (mat[:,:3,3]-.11*mat[:,:3,2])[:,[0,2]]
def at(track,t):
    k=(t-1)/.4
    i=min(int(k),len(track)-2)
    return tuple(track[i]+(track[i+1]-track[i])*(k-i))

def change(raw,cam,mode,mm=0,seed=0):
    # 仅对传感器输入做测试变体，不以被测程序的表面筛选或通行结果构造判据。
    d=raw.copy()
    if mode=='clean':return d
    if mode=='noise':
        delta=np.random.default_rng(seed).integers(-mm,mm+1,d.shape,dtype=np.int16)
        return np.where(d>0,d.astype(np.int32)+delta,0).astype(np.uint16)
    xyz=(RAYS*d[...,None]*.001)@cam[:3,:3].T+cam[:3,3]
    x,y,z=np.moveaxis(xyz,-1,0)
    side=(np.abs(np.abs(x)-1.50)<.001)&(d!=0)
    end=(np.abs(z-6.80)<.001)&(d!=0)
    if mode=='end_offset':
        d[end]=(d[end].astype(int)+mm).astype(np.uint16)
    elif mode=='end_missing':d[end]=0
    elif mode=='upper_side_missing':d[side&(y>1.19)]=0
    elif mode=='sides_missing':d[side]=0
    elif mode=='straight_only':
        d[:]=0
        d[-60:,240:400]=raw[-60:,240:400]
    elif mode=='side_conflict':
        d[side]=(d[side].astype(int)+mm).astype(np.uint16)
    elif mode=='all_offset':
        d[d!=0]=(d[d!=0].astype(int)+mm).astype(np.uint16)
    elif mode=='none':d[:]=0
    else:raise ValueError(mode)
    return d

class Session:
    def __init__(self,ideal=False):
        self.ideal=ideal
        intr=K.copy()
        if not ideal:intr['source']='C1 synthetic without ideal precision'
        self.c=Corridor(L,intr,.001)
        self.output=SilentOutput('c13')
        self.last=None
    def step(self,i,t,x,z,*,boxes=(),error=(0.,0.),yaw=0.,pitch=14.,until=45.,
             mode='clean',mm=0,seed=0,active=True,review=False,custom=None,missing=False,intent=None):
        raw,cam=render(boxes,x,z,yaw,pitch)
        actual=custom if custom is not None else change(raw,cam,mode,mm,seed)
        pose=cam.copy()
        pose[[0,2],3]+=error
        assert math.hypot(*error)<=.035+1e-9
        digest=sha(actual)
        r=self.c.consume(seq=i,t=t,now=t+.02,deadline=t+.5,key=('c13','sim-Z16',1),raw=actual,
            pose=None if missing else pose,up=[0,1,0],confirmed=[0,0,1],scene_until=until,digest=digest,
            active=active,stationary_review=review,intent=intent)
        out=self.output.step(r)
        assert not r['permission'] and not r['passed']
        m=r.get('trend',{})
        if m and not self.ideal:
            assert not m['plane_check'] and abs(m['relative_bound_m']-.07)<1e-9
        step=m.get('depth_step')
        q={k:r.get(k) for k in ('seq','t','now','status','reason','side','proposal','urgency','risk_id','progress_speed_m_s',
            'speed_basis','stop_budget_m','deadline','position_returned','continuation_verified','rejoined','passed','permission')}
        q.update(x=x,z=z,yaw=yaw,error=error,pose_sha=sha(pose),source_sha=sha(raw),depth_sha=digest,
            mode=mode,mm=mm,changed=int(np.count_nonzero(raw!=actual)),valid=int(np.count_nonzero(actual)),
            max_mm=int(np.abs(actual.astype(int)-raw.astype(int)).max()),plane=m.get('plane_check'),
            bound=m.get('relative_bound_m'),still=m.get('still'),at_rest=m.get('at_rest'),
            angles_deg=np.degrees(m.get('checked_range',[])).tolist(),depth=step,
            stop={k:v for k,v in r.get('stop',{}).items() if k not in ('sources','probes')},
            straight=[{k:v for k,v in s.items() if k!='sources'} for s in r.get('straight',{}).get('segments',[])],
            current=out['current'],out_error=out['error'],events=[dict(type=e['type'],ms=e['timestamp_mono_ms'],
               id=e['data'].get('event_id') or e['data'].get('target_event_id'),text=e['data'].get('text'),
               until=e['data'].get('valid_until_mono_ms')) for e in out['events']])
        if self.last:
            t0,x0,z0=self.last
            dx,dz=x-x0,z-z0
            q.update(truth=[dx,dz],true_velocity=[dx/(t-t0),dz/(t-t0)])
            if step:
                q['inside_interval']=[step[k][0]-1e-6<=v<=step[k][1]+1e-6 for k,v in zip('xz',(dx,dz))]
            if math.hypot(dx,dz)>1e-8:
                budget=.75*(.9+max(.25,t-t0+.02))+.035
                q.update(outer=abs(x+budget*dx/math.hypot(dx,dz))+R,
                         heading=math.degrees(math.atan2(dx,dz)))
        self.last=(t,x,z)
        return q

def summary(rs):
    bad=[r for r in rs if r['status']!='可通行']
    return dict(frames=len(rs),rejected=len(bad),first=bad[0] if bad else None,
        joins=[r['seq'] for r in rs if r['rejoined']],
        previous_sentences=[[r['seq'],m['text']] for r in rs for m in r['events'] if m['text']])


"""C① 本机独立复核。只读 S1 合成路径，候选顺序接收一张 Z16 和一个位姿。"""
import sys,math,json,hashlib
from pathlib import Path
from copy import deepcopy
import numpy as np
sys.path.insert(0,str(Path.cwd()/'A_Eyes_Online/联网链路测试/受控走廊'))
import replay
from scenes import K,L,BOX,FULL,render
from rates import schedule
from corridor.decision import Corridor
from corridor.silent import SilentOutput
BASE=Path(__file__).resolve().parent.parent
R=math.hypot(.497/2+.05,.245/2+.05)+.035+.025
B=.75*(.9+.25)+.035
def load(p):return json.loads(p.read_bytes())
def points(name):
    # S1 原支点。还原镜头安装偏移，绝不读取原判定作为输入。
    m=np.array([json.loads(line)['source']['pose'] for line in (BASE/'S1'/(name+'.jsonl')).read_bytes().splitlines()])
    return (m[:,:3,3]-.11*m[:,:3,2])[:,[0,2]]
def at(p,t):
    k=(t-1)/.4
    j=min(int(k),len(p)-2)
    return tuple(p[j]+(p[j+1]-p[j])*(k-j))
class Audit:
    def __init__(self,ideal=False):
        self.ideal=ideal
        self.c=Corridor(L,dict(K) if ideal else dict(K,source='C1 synthetic without ideal precision'),.001)
        self.s=SilentOutput('review12')
    def step(self,i,t,x,z,*,error=(0.,0.),boxes=(),limit=45.,review=False,yaw=0,active=True,control=None,loss=False):
        depth,cam=render(boxes,x,z,yaw)
        pose=cam.copy()
        pose[[0,2],3]+=error
        digest=hashlib.sha256(depth.tobytes()).hexdigest()
        r=self.c.consume(seq=i,t=t,now=t+.02,deadline=t+.5,key=('review12','sim-Z16',1),
            raw=depth,pose=None if loss else pose,up=[0,1,0],confirmed=[0,0,1],scene_until=limit,
            digest=digest,active=active,stationary_review=review,intent=control)
        assert not r['permission'] and not r['passed']
        m=r.get('trend',{})
        if m and not self.ideal:
            assert not m['plane_check'] and abs(m['relative_bound_m']-.07)<1e-9
        o=self.s.step(r)
        q={k:r.get(k) for k in ('seq','now','status','reason','proposal','side','rejoined','along','risk_id','deadline','progress_speed_m_s','speed_basis','stop_budget_m')}
        q.update(x=x,z=z,pose_error=error,sha=digest,plane=m.get('plane_check'),bound=m.get('relative_bound_m'),
            angles_deg=np.degrees(m.get('checked_range',[])).tolist(),baseline=m.get('heading_baseline_m'),
            stop={k:v for k,v in r.get('stop',{}).items() if k not in ('sources','probes')},
            straight=[{k:v for k,v in p.items() if k!='sources'} for p in r.get('straight',{}).get('segments',[])],
            events=[dict(type=e['type'],ms=e['timestamp_mono_ms'],id=e['data'].get('event_id') or e['data'].get('target_event_id'),text=e['data'].get('text'),until=e['data'].get('valid_until_mono_ms')) for e in o['events']],
            current=o['current'],resume=o.get('resume'),error=o['error'])
        return q
def summary(rows):
    bad=[r for r in rows if r['status']!='可通行']
    runs=[]
    for i,r in enumerate(rows):
        if i==0 or rows[i-1]['status']!=r['status']:
            runs.append([r['seq'],r['status'],r['reason']])
    return dict(n=len(rows),rejects=len(bad),first=bad[0] if bad else None,joins=[r['seq'] for r in rows if r['rejoined']],
        transitions=runs,sent=[(r['seq'],e['text']) for r in rows for e in r['events'] if e['text']],last=rows[-1])


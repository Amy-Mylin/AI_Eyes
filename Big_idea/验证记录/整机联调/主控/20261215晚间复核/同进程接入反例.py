"""从工程根目录执行。只读已有开发记录与代码，不连接设备。"""
from pathlib import Path
import json,hashlib,sys
root = Path.cwd()
mc = root / 'A_Eyes_Online/Main_Control'
lab = mc.parent / '联网链路测试'
jr = root / 'Big_idea/验证记录/整机联调'
cross = lab / '短路线导航/跨趟复认'
u,z = mc / 'wearable_session',mc / 'short_route'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

from zipfile import ZipFile
from tempfile import TemporaryDirectory
from multiprocessing.reduction import ForkingPickler
import runpy
b1=root/'Big_idea/验证记录/受控走廊摆障/原地彩深_B①/stationary_rgbd.zip'
b2=jr/'主控/20261215晚间复核/B②_9c04c392_早版.zip' if len(sys.argv)==1 else Path(sys.argv[1])
# 只复核启动时的函数传递。不会调用相机进程或联网。
with TemporaryDirectory(prefix="stationary-join-") as td:
    t=Path(td)
    for f,k in [(b1,'b1'),(b2,'b2')]:
        with ZipFile(f) as zz:
            for p in zz.namelist():
                (t/k/p).resolve().relative_to(t/k)
            zz.extractall(t/k)
    sys.path.insert(0,str(t/'b2'))
    r=runpy.run_path(str(t/'b2/entry.py'))
    mod=r['module_from'](t/'b1/observe.py','b1_observe')
    o={'camera_started':False,'mock_only':True,'package':sha(b2),'entry':sha(t/'b2/entry.py'),'shadow':sha(t/'b2/shadow.py')}
    try:
        ForkingPickler.dumps(mod.device_worker)
        o['spawn_transport']='serializable'
    except Exception as e:
        o['spawn_transport']=type(e).__name__+' '+str(e).split('>: ')[-1]
    class Fake:
        rid=None
        def __init__(self): self.sent=[]
        def push(self,rid,data):self.sent.append([rid,len(data)]);self.rid=rid
        def finish(self,rid): pass
        def clear(self):self.rid=None
        def poll(self):return None
    k=dict(schema="test-only", origin='recorded_rgbd',session='offline-only',clock_id='offline',
           epoch=1,boot_id=None,serial='test',profile_sha256='0'*64,domain='offline',
           output_authorized=False,movement_permission=False,live_actionable=False)
    sink=Fake()
    lump=bytes(48480)
    sh=r['Shadow'](binding=k,player=sink,stop_pcm=lump,simulated=False)
    def step(n,typ='observation',state='blocked',cid='old',action=None):
        now=n*100_000_000
        sh.receive(dict(**k, seq=n, kind=typ, status=state, candidate_id=cid,
            proposal=action, delivered_ns=now, observed_ns=now-2_000_000,deadline_ns=now+498_000_000,
            background_ready=False))
    step(1,action='open')
    for i in range(2,13): step(i,action='refresh')
    # 仅模拟静音接收器的完成回执。与现场完全隔离，绝不作为实测。
    ack=dict(id=sink.rid,bytes=len(lump),rendered_bytes=len(lump),sha256=hashlib.sha256(lump).hexdigest(),
             sink='timed_null')
    o['fake_completion_accepted']=sh._complete(ack,1_230_000_000,simulated=False)
    step(13,'withdraw','unknown')
    step(14,'observation','unknown',None)
    step(15,cid=None)
    step(16,cid=None)
    step(17,cid='new',action='open')
    o['pushes_before_any_clear_after_complete']=sink.sent
    print(json.dumps(o,ensure_ascii=False,indent=2))

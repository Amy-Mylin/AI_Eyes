"""佩戴页控制端隔离验收，不启网络、采集程序或任何真实设备。"""
from pathlib import Path
import sys,json,time,tempfile,threading,io,hashlib
def guard(event,args):
    if event.startswith('socket.') or event in ('subprocess.Popen','os.system') or (event=='import' and args[0] in ('pyrealsense2','media','sounddevice','pyaudio')):
        raise RuntimeError('禁止访问外部与设备')
sys.addaudithook(guard)
root=Path(__file__).resolve().parents[5]
src=root/'A_Eyes_Online/联网链路测试/整机联调/佩戴现场采集'
sys.path.insert(0,str(src))
import server
from findings import findings
assert Path(server.__file__).parent==src
def sample(condition):
    with tempfile.TemporaryDirectory() as folder:
        gate=threading.Event()
        waiting=threading.Event()
        commands=[]
        def read_box(kind,*args):
            if kind=='preflight':return dict(phase='ready',identity='f'*64)
            assert kind=='status' and args[0]==commands[0][-2]
            return dict(phase='done',result=dict(complete=True,restored=True))
        class NoDevice:
            def __init__(self,argv,**opts):
                commands.append(argv)
                self.stdin=io.StringIO()
                self.stdout=self.records()
                self.code=None
            def records(self):
                yield json.dumps(dict(phase='recording',elapsed_s=0))
                waiting.set()
                assert gate.wait(3)
                if condition!='lost':
                    yield json.dumps(dict(phase='stopping'))
                    yield json.dumps(dict(phase='checking_result'))
                    yield json.dumps(dict(phase='done',elapsed_s=90 if condition=='limit' else 10,
                                          result=dict(complete=True,restored=True)))
                self.code=0
            def wait(self,timeout):return self.code
            def poll(self):return self.code
        s=server.Session(Path(folder),reader=read_box,spawn=NoDevice)
        s.poll_once()
        assert s.snapshot()['ready'] and not commands
        assert s.action('start',{})[0]==200
        assert waiting.wait(3)
        assert s.action('start',{})[0]==409
        assert s.action('mark',{'label':'直走侧看'})[0]==200
        if condition=='early':
            assert s.action('stop',{})[0]==200
            assert s.snapshot()['phase']=='stopping'
        gate.set()
        for _ in range(100):
            if s.snapshot()['phase'] in ('done','checking_result'):break
            time.sleep(.01)
        if condition=='lost':s.poll_once()
        assert s.finished.wait(2) and s.snapshot()['phase']=='done'
        assert s.action('start',{})[0]==409
        resumed=server.Session(Path(folder),reader=read_box,spawn=NoDevice)
        resumed.poll_once()
        assert not resumed.snapshot()['ready'] and resumed.action('start',{})[0]==409
        assert len(commands)==1 and all(t in s.proc.stdin.getvalue() for t in ('mark','直走侧看'))
        return dict(scenario=condition,spawns=len(commands),status=s.snapshot()['phase'],same_ticket_reload=resumed.snapshot()['phase'],extra_start=False)
# 仅向旧读取器喂无意义的字节与合成时标，强制插入一次在扩容后、写完前的读取。
import ast
live=root/'A_Eyes_Online/Main_Control/motion/live.py'
node=next(n for n in ast.parse(live.read_text(encoding='utf8')).body if isinstance(n,ast.ClassDef) and n.name=='Tail')
ns={}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(live),'exec'),ns)
with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'synthetic_index.csv'
    header=b'sensor_ns,host_ns,wall_ns,domain,frame,file\n'
    row=b'100,110,120,Global Time,0,0_0.pgm\n'
    p.write_bytes(header)
    old=ns['Tail'](p)
    try:
        with p.open('r+b',buffering=0) as f:
            f.truncate(len(header)+len(row))
            assert old.read()==[]
            pending=len(old.pending)
            f.seek(len(header))
            f.write(row)
            assert old.read()==[]
            f.write(row.replace(b'0_0',b'1_1'))
            actual=old.read()
            assert len(actual)==1 and not actual[0]['sensor_ns'].isnumeric() and pending==len(row)
    finally: old.close()
out=dict(legacy_reader_simulated_unwritten_bytes=pending,mode='simulated_process_only',hardware=False,network=False,server_sha256=hashlib.sha256((src/'server.py').read_bytes()).hexdigest(),cases=[sample(t) for t in ('limit','early','lost')])
print(json.dumps(out,ensure_ascii=False,indent=2))

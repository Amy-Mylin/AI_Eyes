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

# 耳机进程和时钟只用包内替身。标准输出直接交给状态页解析器，不启动服务器。
import runpy, tempfile, zipfile, time
from types import SimpleNamespace

files=lab/'整机联调/原地实听准备'
page=lab/'整机联调/原地现场显示/server.py'
def guard(event,args):
    if event in ('subprocess.Popen','os.system','socket.bind','socket.connect','socket.getaddrinfo'):
        raise RuntimeError('offline simulation')
    if event=='import' and args[0].split('.')[0] in ('media','pyrealsense2','pyaudio','sounddevice','winsound','gi'):
        raise RuntimeError('no hardware calls')
    if event=='open' and str(args[0]).endswith(('.pcm','.wav')):
        raise RuntimeError('no sound assets')
sys.addaudithook(guard)
Panel=runpy.run_path(str(page))['DisplayState']
version=sys.argv[1] if len(sys.argv)>1 else 'v8'
pack=files/('原地实听候选_'+version+'.zip')
with tempfile.TemporaryDirectory(prefix='ui-wire-') as td:
    p=Path(td)
    with zipfile.ZipFile(pack) as z:
        for k in z.namelist():
            (p/k).resolve().relative_to(p)
        z.extractall(p)
    assert all(sha(p/k)==v for k,v in read(files/('包指纹_'+version+'.json'))['files'].items())
    sys.path.insert(0,str(p))
    import verify_headset_guard as fixtures
    from display import TrialView,StatusDisplay
    panel=Panel(demo=True)
    shown=[]
    def note():
        ui=panel.snapshot()
        assert ui['demo'] and ui['no_action_authority']
        pair=[ui['code'],ui['title']]
        if not shown or shown[-1]!=pair:shown.append(pair)
    def sink(line):
        panel.feed(json.loads(line))
        note()
    note()
    clock,lease,player,shadow=fixtures.trial()
    disp=StatusDisplay(write=sink,clock_ns=lambda:clock[0],interval_s=.06)
    view=TrialView(disp)
    def sync():
        time.sleep(.03)
        assert not disp.failed
    disp.start()
    sync()
    view.session('only-synthetic-session')
    sync()
    log=[]
    events=SimpleNamespace(log=log,active=None,completed_hold=False,primed_until_ns=524_000_000)
    # 按原事件先后重放开始的远景与近物，之后改用真实的内存控制器。
    for e in shadow.log:
        log.append(e)
        view.scan(events,source_seq=e.get('seq'),now_ns=e.get('at_ns',clock[0]))
        sync()
    for seq in range(7,31):
        clock[0]=298_000_000+(seq-6)*50_000_000
        assert lease.update(fixtures.ROUTES,fixtures.graph())
        shadow.receive(fixtures.live_notice(seq,clock[0],proposal='refresh',streak=seq-3))
        shadow.tick(clock[0])
        view.scan(shadow,source_seq=seq,now_ns=clock[0])
    assert shadow.active['finished']
    player.receipt={'id':shadow.active['rid'],'bytes':len(fixtures.PCM),'sink':'box_headset'}
    clock[0]+=10_000_000
    lease.update(fixtures.ROUTES,fixtures.graph())
    shadow.tick(clock[0])
    view.scan(shadow,now_ns=clock[0])
    sync()
    after_completion=panel.snapshot()
    clock[0]+=10_000_000
    shadow.receive(dict(**fixtures.LIVE_BIND,kind='withdraw',reason='lost_evidence',
        seq=31,status='unknown',candidate_id='one',at_ns=clock[0],delivered_ns=clock[0]))
    view.scan(shadow,source_seq=31,now_ns=clock[0])
    sync()
    after_move=panel.snapshot()
    # 完成后重新获得远景时，只结束本次动作，不再次要求放入纸盒。
    clock[0]+=210_000_000
    disp.set('ready','合成动作后再次确认背景',source_seq=35,valid_until_ns=clock[0]+420_000_000)
    sync()
    after_background=panel.snapshot()
    assert '把纸盒移到' not in after_background['title'],after_background
    assert disp.close('ended','仅测试')
    panel.finish()
    note()
    interrupted=Panel(demo=True)
    interrupted.finish()
    assert interrupted.snapshot()['code']=='failed'
    codes=[k for k,v in shown]
    assert all(k in codes for k in ('ready','holding','player_completed','cancelled','ended'))
    assert codes.index('ready')<codes.index('holding')<codes.index('player_completed')
    assert after_completion['title']==after_move['title'] and panel.snapshot()['code']=='ended'
    out=dict(package_sha=sha(pack),ui_sha=sha(page),offline_fixture_only=True,
        states=shown,final_eof=panel.snapshot()['code'],interruption_eof=interrupted.snapshot()['code'],
        completion=after_completion,after_move=after_move,after_background=after_background,actual_device=False,actual_hearing=False)
    print(json.dumps(out,ensure_ascii=False,indent=2))

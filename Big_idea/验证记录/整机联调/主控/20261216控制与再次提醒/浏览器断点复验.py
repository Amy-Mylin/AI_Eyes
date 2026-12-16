"""临时回环验收。只用合成画面和假音频时钟，不连 8796、不启动设备。"""
import argparse
import hashlib
import json
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path.cwd() / 'A_Eyes_Online'
LAB = PROJECT / '联网链路测试/整机联调'
PC = LAB / '原地实听准备/电脑音频实听'
def worker(folder, version, scenario):
    sys.path.insert(0, str(folder))
    import pc_worker as pc
    from once_worker import load_v9, publish, receipt, single_sentence
    control, pending=pc.browser_control(fixture=True)
    entry=load_v9(PC.parent/'解压复验_v9')
    sys.path.append(str(PROJECT/'Main_Control/wearable_session/hearing_trial'))
    from verify_b1_chain import Chain
    chain=Chain()
    chain.display.write=lambda line:print(line, flush=True)
    pcm=(PROJECT/'runtime-assets/models/local_voice/guidance_stop.pcm').read_bytes()
    assert hashlib.sha256(pcm).hexdigest()==entry.STOP_SHA
    base=time.monotonic_ns()
    def emit(packet):
        if type(packet.get('due_ns')) is int:
            packet=dict(packet,due_ns=base+packet['due_ns'])
        publish(packet)
    player=pc.BrowserPlayer(entry.STOP_SHA,emit=emit,clock_ns=lambda:chain.t)
    factory=pc.computer_shadow(entry)
    if version=='v2':
        factory=single_sentence(factory,control.stopped)
    chain.shadow=factory(binding=chain.measure.bind,player=player,pcm=pcm,
                         stopped=control.stopped,clock_ns=lambda:chain.t)
    seq=0
    while not control.stopped():
        target=(seq+1)*65000000+76000000
        now=time.monotonic_ns()-base
        pc.collect_ack(control,pending,player)
        if now>=target:
            seq+=1
            near = 5.5<=target/1e9<7.15 or 7.8<=target/1e9<9.46
            if scenario=='hold':
                near=target>1500000000
            elif scenario in ('midphrase','firstlate'):
                near = 1.22<=target/1e9<5.0 or 6.0<=target/1e9<8.4
            chain.send(seq, 'near' if near else 'far')
        elif now>chain.t:
            chain.t=now
            chain.shadow.tick(now)
            chain.view.scan(chain.shadow, now_ns=now)
            time.sleep(.004)
        else:
            time.sleep(.002)
    chain.shadow.close('test_finished',now_ns=chain.t)
    chain.display.close('ended','本机合成测试')
    result=receipt(dict(shadow_records=chain.shadow.log,status='fixture_ended'),fixture=True)
    if version!='v2':
        result=pc.result_receipt(lambda val:receipt(val,fixture=True),None,chain.shadow.log,False,control.stopped())
    result['opens']=sum(row.get('proposal')=='open' for row in chain.messages)
    result['completed_probe']=sum(r['kind']=='player_reported_completed' for r in chain.shadow.log)
    publish(result)

FAKE=r"""
window.__audit={planned:0,stopped:0,contexts:0};
window.AudioContext=class {
  constructor(){ window.__audit.contexts++;this.destination={};this.state='running'; }
  resume(){return Promise.resolve()}
  close(){this.state='closed';return Promise.resolve()}
  get currentTime(){return performance.now()/1000}
  getOutputTimestamp(){const t=performance.now()-8;return {contextTime:t/1000,performanceTime:t}}
  createBuffer(c,n,hz){const samples=new Float32Array(n);return {duration:n/hz,getChannelData:()=>samples}}
  createBufferSource(){const ctx=this;return {
     connect(){},disconnect(){},
     start(t){window.__audit.planned++;
       this.timer=setTimeout(()=>this.onended?.(),Math.max(0,(t+this.buffer.duration-ctx.currentTime)*1000));},
     stop(){clearTimeout(this.timer); window.__audit.stopped++;}
  }}
};
"""
def main(version,scenario):
    from playwright.sync_api import sync_playwright
    with tempfile.TemporaryDirectory(prefix='eyes-offline-') as tmp:
        pack=PC/('电脑音频实听候选_'+version+'.zip')
        if version=='candidate':
            pack=Path(tmp)/'candidate.zip'
            with zipfile.ZipFile(PC/'电脑音频实听候选_v2.zip') as baseline, zipfile.ZipFile(pack,'w') as out:
                for name in baseline.namelist():
                    out.writestr(name,(LAB/name).read_bytes() if (LAB/name).is_file() else baseline.read(name))
        with zipfile.ZipFile(pack) as z:
            for name in z.namelist():
                (Path(tmp)/name).resolve().relative_to(Path(tmp))
            z.extractall(tmp)
        folder=Path(tmp)/'原地实听准备/电脑音频实听'
        sys.path.insert(0,str(folder))
        import server
        requests=[]
        loss_at=None
        sample=json.loads((HERE.parents[1]/'B①/电脑音频原地实听/12_v2单连接热GET.json').read_text(encoding='utf-8-sig'))
        rtts=[x['t_rtt_ms'] for x in sample['samples']]
        class Probe(server.ComputerTrial):
            def snapshot(self):
                # 仅在这个进程的合成页启用测试按钮。底层始终为 fixture。
                assert self.fixture
                s=super().snapshot()
                s.update(live_verified=True)
                return s
            def request(self,action,data):
                nonlocal loss_at
                rtt=rtts[len(requests)%len(rtts)]/1000 if scenario=='warm' else .060
                if action=='keep':time.sleep(rtt/2-.001)
                status,out=super().request(action,data)
                elapsed=time.monotonic()-self.started if self.phase!='idle' else 0
                requests.append((action,round(elapsed,3),status))
                if action=='keep':
                    threshold=2.25 if scenario=='midphrase' else 3.73
                    if (scenario=='firstlate' and loss_at is None and
                            any(p.get('kind')=='pc_play' and p.get('offset')==0 for p in out.get('audio',[]))):
                        loss_at=round(elapsed,3)
                        # 上行 29 ms，首包额外等待 128 ms，目标落在清音线和请求超时之间。
                        time.sleep(.128)
                    elif elapsed>=threshold and loss_at is None and scenario in ('jitter','midphrase'):
                        loss_at=round(elapsed,3)
                        time.sleep(.27)
                    else:time.sleep(rtt/2+.001)
                return status,out
        view=getattr(server,'ComputerDisplay',server.page.DisplayState)(demo=True)
        trial=Probe([sys.executable,'-I','-B',str(Path(__file__).resolve()),version,scenario,'--fixture-dir',str(folder)],view,fixture=True,records=Path(tmp))
        http=server.make_server(trial,0)
        assert http.server_address[0]=='127.0.0.1' and http.server_port!=8796
        base='http://127.0.0.1:'+str(http.server_port)+'/'
        http.handle_error=lambda *args:None
        terminate=threading.Event()
        def guard():
            while not terminate.wait(.025):trial.tick()
        watch=threading.Thread(target=guard,daemon=True)
        watch.start()
        ui=threading.Thread(target=http.serve_forever,daemon=True)
        ui.start()
        errors=[]
        try:
            with sync_playwright() as pw:
                browser=pw.chromium.launch(headless=True,timeout=8000,executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',
                       args=['--disable-sync','--disable-background-networking','--mute-audio','--disable-audio-output'])
                context=browser.new_context(service_workers='block',permissions=[])
                context.route('**/*',lambda route:route.continue_() if route.request.url.startswith(base) else route.abort())
                context.add_init_script(FAKE)
                page=context.new_page()
                page.on('pageerror',lambda exc:errors.append(str(exc)))
                page.goto(base,timeout=6500)
                page.locator('#start').click(timeout=4500)
                if scenario=='loss':
                    page.wait_for_timeout(1500)
                    page.close()
                elif scenario=='stop':
                    page.wait_for_timeout(1700)
                    page.locator('#stop').click(timeout=2000)
                deadline=time.monotonic()+14
                while trial.phase!='ended' and time.monotonic()<deadline:
                    # 继续处理 Playwright 的本机请求拦截，免得测试工具本身挡住心跳。
                    if page.is_closed():time.sleep(.05)
                    else:page.wait_for_timeout(50)
                details={}
                if not page.is_closed():
                    page.wait_for_timeout(400)
                    details=page.evaluate('window.__audit')
                    details.update(title=page.locator('#title').inner_text(),summary=page.locator('#result').inner_text())
                browser.close()
            valid=[t for a,t,c in requests if a=='keep' and c==200]
            end=trial.snapshot()
            saved={}
            for f in Path(tmp).glob('once-*/*.json'):
                data=json.loads(f.read_bytes())
                if f.stem=='episodes':saved.update({k:data.get(k) for k in ('episode_count','completed_count')})
                if f.stem=='connection':saved.update({k:data.get(k) for k in ('browser_totals','largest_keep_gap_ms')})
            proof=dict(version=version,case=scenario,zip_sha256=hashlib.sha256(pack.read_bytes()).hexdigest(),
                       isolated=True,real_hardware=False,real_audio=False,real_app_js=True,chromium=True,
                       start_requests=sum(a=='start' for a,t,c in requests),keep_count=len(valid),
                       injected_pause_at_s=loss_at,last_keep_s=max(valid,default=0),end=trial.phase,
                       why=trial.reason,exit_code=trial.exit_code,opens=trial.result.get('opens'),
                       completed=trial.result.get('completed_probe'),browser=details,errors=errors,archive=saved)
            print(json.dumps(proof,ensure_ascii=False,indent=2))
            (HERE/f'{version}_{scenario}.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf8')
            assert trial.phase=='ended' and not errors and proof['start_requests']==1
            if scenario=='loss':assert trial.reason=='disconnected' and max(valid)<2.5
            elif scenario=='stop':assert trial.reason=='manual'
            elif version=='v2':assert loss_at and trial.reason=='disconnected'
            elif scenario=='firstlate':
                assert trial.reason=='limit' and max(valid)>9.5 and saved['episode_count']==2
                assert proof['completed']==saved['completed_count']==1 and details['planned']==26
                assert saved['browser_totals']['timeout']==0 and loss_at
            elif scenario=='midphrase':
                assert trial.reason=='limit' and max(valid)>9.5 and proof['completed']==1
                assert saved['episode_count']==2 and saved['completed_count']==1
                assert 26<details['planned']<52 and details['stopped']>0
            else:
                expected=1 if scenario=='hold' else 2
                assert trial.reason=='limit' and max(valid)>9.5 and proof['completed']==expected
                assert saved['episode_count']==saved['completed_count']==expected
                assert details['planned']==26*expected
                assert '确认完成' in details['summary'] and '已接到' not in details['summary']
        finally:
            terminate.set()
            trial.close()
            http.shutdown()
            http.server_close()
            ui.join(2)
            watch.join(2)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('version',choices=['v2','v3','v4','v5','candidate'])
    parser.add_argument('scenario',choices=['jitter','hold','loss','stop','midphrase','firstlate','warm'])
    parser.add_argument('--fixture-dir',type=Path)
    a=parser.parse_args()
    if a.fixture_dir:worker(a.fixture_dir,a.version,a.scenario)
    else:main(a.version,a.scenario)

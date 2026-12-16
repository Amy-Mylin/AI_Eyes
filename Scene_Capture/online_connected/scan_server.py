"""只监听盒端本机，电脑通过SSH转发查看和操作扫描。"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
import re
from pathlib import Path
import subprocess
import signal
import threading
import time
from urllib.parse import unquote, urlsplit
import uuid
from scan_session import HERE, MODULE, run_scan, atomic_json
from notebook_http import dispatch as notebook_request
from route_notebook import saved_route,session_folder
from sync_recordings import sync_latest
from local_observations import assess,list_assets,fragment_path

parser=argparse.ArgumentParser()
parser.add_argument('--port',type=int,default=34742)
parser.add_argument('--capture',type=Path,required=True)
parser.add_argument('--results',type=Path,default=MODULE/'results/online_connected')
parser.add_argument('--restore',type=str)
parser.add_argument('--camera-reserved',action='store_true')
parser.add_argument('--standing-sweep',action='store_true',help='使用独立目录，只做单站水平环扫')
parser.add_argument('--parameters',type=Path)
parser.add_argument('--shared-parameters',type=Path,help='主控已存 JPEG+Z16 录像的兼容定位参数')
parser.add_argument('--archive',type=Path,help='用独立结果目录复查已有录像，只提供文件回放')
options=parser.parse_args()
options.results.mkdir(parents=True,exist_ok=True)
if options.archive:sync_latest(options.archive,options.results)


class ScanControl:
    def __init__(self):
        self.lock=threading.Lock()
        self.worker=None
        self.folder=None
        self.stop=threading.Event()
        self.surface_queue=queue.Queue()
        self.shutdown=threading.Event()
        self.surface_worker=threading.Thread(target=self.surface_loop,daemon=True)
        self.surface_worker.start()

    def start(self,mode,seconds=None,record=None):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError('当前采集尚未结束')
            if mode not in ('live','paced_replay'):
                raise ValueError('未知输入模式')
            if (options.camera_reserved or options.archive) and mode=='live':
                raise ValueError('相机正被另一流程使用，录像仍可回放')
            if options.standing_sweep and seconds is None:seconds=60
            if mode=='live' and seconds is None:seconds=200
            if seconds is not None and (type(seconds) is not int or seconds<=0 or (mode=='live' and not 10<=seconds<=200)):
                raise ValueError('扫描时长无效')
            capture=options.capture
            width=None
            if mode=='paced_replay':
                candidates=([session_folder(options.results,record)/'summary.json'] if record else
                    sorted(options.results.glob('*/summary.json'),key=lambda path:path.stat().st_mtime,reverse=True))
                for path in candidates:
                    saved=json.loads(path.read_text())
                    if saved.get('phase')!='finished' or not saved.get('graph'):continue
                    source=path.parent if (path.parent/'room_rgbd.db3').exists() else Path(saved.get('source_capture') or '')
                    if (source/'room_rgbd.db3').is_file() and (source/'calibration.json').is_file():
                        capture=source;break
                    if saved.get('mode')=='shared_replay' and (source/'events.jsonl').is_file():
                        capture=source;mode='shared_replay';width=480;break
                else:
                    if record:raise ValueError('这条记录对应的原录像不可用')
                    if options.standing_sweep:
                        recordings=sorted(options.capture.glob('*_live_*/room_rgbd.db3'),reverse=True)
                        capture=next((f.parent for f in recordings if (f.parent/'summary.json').is_file()),None)
                        if capture is None:raise ValueError('尚无可用的彩深录像')
            name=time.strftime('%Y%m%d_%H%M%S')+'_'+mode+'_'+uuid.uuid4().hex[:8]
            self.folder=options.results/name
            self.stop=threading.Event()
            self.worker=threading.Thread(target=self.run,args=(mode,self.folder,seconds,capture,width),daemon=True)
            self.worker.start()

    def run(self,mode,folder,seconds,capture,width):
        try:
            if options.standing_sweep:
                from standing_sweep import run_sweep
                run_sweep(mode,folder,capture,seconds,self.stop)
                return
            parameters=options.shared_parameters if mode=='shared_replay' and options.shared_parameters else options.parameters
            result=run_scan(mode,folder,capture,seconds,width,stop=self.stop,parameters=parameters)
            if result.get('phase')=='finished' and result.get('graph'):
                try:
                    saved_route(folder)
                    if (folder/'local-tracking.jsonl').is_file():assess(folder)
                except (ValueError, OSError) as error:
                    atomic_json(folder/'route-review-error.json',dict(message=str(error)))
                atomic_json(folder/'surface-state.json',dict(phase='queued'))
                atomic_json(folder/'postprocess.json',dict(phase='queued'))
                self.surface_queue.put(folder)
        except Exception as error:
            progress=folder/'progress.json'
            saved=json.loads(progress.read_text()) if progress.exists() else dict(folder=folder.name,source_mode=mode)
            saved.update(phase='error',message=str(error))
            folder.mkdir(parents=True,exist_ok=True)
            atomic_json(progress,saved)
            print(str(error),flush=True)

    def background(self,command,log,limit):
        # 采后任务可让出整个进程组，含贴图工具启动的子进程。新一轮扫描优先用盒端算力。
        while self.worker and self.worker.is_alive():
            if self.shutdown.wait(.2):raise RuntimeError('扫描服务结束')
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        remaining=limit;last=time.monotonic();paused=False
        try:
            while process.poll() is None:
                if self.shutdown.wait(.2):raise RuntimeError('扫描服务结束')
                now=time.monotonic()
                if not paused:remaining-=now-last
                last=now
                if remaining<=0:raise TimeoutError('采后处理超时，详见本次日志')
                busy=bool(self.worker and self.worker.is_alive())
                if busy!=paused:
                    try:os.killpg(process.pid,signal.SIGSTOP if busy else signal.SIGCONT)
                    except ProcessLookupError:break
                    paused=busy
            return process.wait()
        finally:
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait()

    def surface_loop(self):
        python=MODULE/'.venv-surface/bin/python'
        while True:
            folder=self.surface_queue.get()
            stage='surface'
            try:
                atomic_json(folder/'postprocess.json',dict(phase='running'))
                if not self.stage_finished(folder,'surface','surface.ply'):
                    with (folder/'surface-process.log').open('wb') as log:
                        command=['nice','-n','19',str(python),'-B',str(HERE/'scan_surface.py'),str(folder)]
                        if self.background(command,log,300):
                            raise RuntimeError('表面生成失败，点云仍可查看，详见 surface-process.log')
                stage='texture'
                if not self.stage_finished(folder,'texture','textured.glb'):
                    atomic_json(folder/'texture-state.json',dict(phase='running'))
                    with (folder/'texture-process.log').open('wb') as log:
                        command=['nice','-n','19',str(python),'-B',str(HERE/'scan_texture.py'),str(folder),'--coverage-views','24']
                        if self.background(command,log,240):raise RuntimeError('贴图生成未完成，已生成的表面仍可查看')
                stage='recovery'
                summary=json.loads((folder/'summary.json').read_text())
                source=folder if (folder/'room_rgbd.db3').is_file() else Path(summary.get('source_capture') or '.')
                if (source/'room_rgbd.db3').is_file() and not self.stage_finished(folder,'recovery','route_review/recovery.json'):
                    rows=[json.loads(line) for line in (folder/'tracking.jsonl').read_text().splitlines()]
                    stamps=[r['source_stamp_s'] for r in rows if r['tracking']]
                    scoped=summary.get('source_bounds') or {}
                    gap=scoped.get('max_gap_including_ends_s',summary.get('archive_audit',{}).get('longest_gap_s',0))
                    if gap>=2 or any(b-a>=2 for a,b in zip(stamps,stamps[1:])):
                        atomic_json(folder/'recovery-state.json',dict(phase='running'))
                        with (folder/'recovery-process.log').open('wb') as log:
                            command=['nice','-n','19',str(python),'-B',str(HERE/'scan_review.py'),'review',str(folder),str(source)]
                            if self.background(command,log,900):raise RuntimeError('采后核验未完成，见 recovery-process.log')
                        route=saved_route(folder)
                        atomic_json(folder/'recovery-state.json',dict(phase='finished',accepted=len(route['reviewed_points'])))
            except Exception as error:
                outcome=dict(phase='queued' if self.shutdown.is_set() else 'error',message=str(error))
                atomic_json(folder/(stage+'-state.json'),outcome)
                atomic_json(folder/'postprocess.json',outcome)
            else:
                atomic_json(folder/'postprocess.json',dict(phase='finished'))
            finally:
                self.surface_queue.task_done()

    @staticmethod
    def stage_finished(folder,stage,asset):
        status=folder/(stage+'-state.json')
        return (folder/asset).is_file() and status.is_file() and json.loads(status.read_text()).get('phase')=='finished'

    def resume_processing(self):
        for manifest in options.results.glob('*/summary.json'):
            folder=manifest.parent;summary=json.loads(manifest.read_text())
            if summary.get('phase')!='finished' or summary.get('review_copy') or summary.get('mode')=='pc_refined':continue
            status_files=[folder/'postprocess.json',*[folder/(s+'-state.json') for s in ('surface','texture','recovery')]]
            if any(f.is_file() and json.loads(f.read_text()).get('phase') in ('queued','running') for f in status_files):
                self.surface_queue.put(folder)

    def state(self):
        if self.folder is None:
            return dict(phase='idle',standing_sweep=options.standing_sweep,message=(
                        '准备就绪' if options.standing_sweep else '已准备，选择相机扫描或原速录像回放'),
                        camera_available=not (options.camera_reserved or options.archive),replay_available=True,offline_preview=bool(options.archive))
        state=dict(phase='starting',message='正在启动',folder=self.folder.name)
        progress=self.folder/'progress.json'
        if progress.exists():
            state.update(json.loads(progress.read_text()))
        state['standing_sweep']=options.standing_sweep
        if options.standing_sweep and state['phase'] in ('starting','running') and self.worker is None:
            state.update(phase='error',message='上次环扫意外中断，可重新开始')
        graph=self.folder/'graph.json'
        if graph.exists():
            state['graph']={key:value for key,value in json.loads(graph.read_text()).items() if key!='poses'}
        state['server_wall_s']=time.time()
        state['offline_preview']=bool(options.archive)
        state['camera_available']=not (options.camera_reserved or options.archive)
        state['replay_available']=True
        state['camera_ready']=(self.folder/'camera.jpg').exists()
        surface=self.folder/'surface-state.json'
        if surface.exists():state['surface_state']=json.loads(surface.read_text())
        texture=self.folder/'texture-state.json'
        if texture.exists():state['texture_state']=json.loads(texture.read_text())
        checked=self.folder/'recovery-state.json'
        if checked.is_file():state['recovery_state']=json.loads(checked.read_text())
        reference=self.folder/'return-state.json'
        if reference.is_file():state['return_view']=json.loads(reference.read_text())
        local=self.folder/'local-current.json'
        retrospective=self.folder/'route_review'/'fragments'/'local-sections.json'
        if local.is_file() or retrospective.is_file():
            state['local_sections']=list_assets(self.folder)
            state['local_first_camera']=(json.loads(local.read_text())['first_camera'] if local.is_file() else
                next((s['first_camera'] for s in json.loads(retrospective.read_text())['sections']),None))
        if state.get('graph') and (self.folder/'textured-coverage.glb').is_file():
            state['graph']['textured']='textured-coverage.glb'
        return state


control=ScanControl()
restore_name=options.restore
if not restore_name:
    saved=list(options.results.glob('*/progress.json'))
    if saved:restore_name=max(saved,key=lambda path:path.stat().st_mtime).parent.name
if restore_name:
    restored=(options.results/restore_name).resolve()
    if not restored.is_relative_to(options.results.resolve()) or not (restored/'progress.json').is_file():
        raise ValueError('待恢复结果不在指定结果目录中')
    control.folder=restored


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        assets=HERE/'web'
        if options.standing_sweep and (HERE/'web-sweep').is_dir():assets=HERE/'web-sweep'
        super().__init__(*args,directory=str(assets),**kwargs)

    def log_message(self,*unused):
        pass

    def json_reply(self,value,status=200):
        data=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if notebook_request(self,options.results):return
        path=unquote(urlsplit(self.path).path)
        if path=='/runtime':
            self.json_reply(dict(pc_library=False,can_edit=True,can_replay=True));return
        if path=='/state':
            self.json_reply(control.state())
            return
        if path.startswith('/runs/'):
            entries=path[len('/runs/'):].split('/')
            if len(entries)!=2 or not re.fullmatch(r'[0-9A-Za-z_-]+',entries[0]):
                self.send_error(404);return
            base=(options.results/entries[0]).resolve()
            requested=(fragment_path(base,entries[1]) or (base/entries[1])).resolve()
            allowed=requested.is_relative_to(options.results.resolve()) and (
                requested.name in ('camera.jpg','final.ply','surface.ply','textured.glb','textured-coverage.glb','graph.json') or
                fragment_path(base,entries[1]) is not None or
                re.fullmatch(r'return-[1-9][0-9]*\.jpg',requested.name) or
                re.fullmatch(r'part-[0-9]+\.ply',requested.name) or
                (requested.name.startswith('cloud-') and requested.suffix=='.ply'))
            if not allowed or not requested.is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Length',str(requested.stat().st_size))
            self.send_header('Content-Type','image/jpeg' if requested.suffix=='.jpg' else 'application/octet-stream')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            try:
                with requested.open('rb') as stream:
                    import shutil
                    shutil.copyfileobj(stream,self.wfile)
            except (BrokenPipeError,ConnectionResetError):
                pass
            return
        super().do_GET()

    def do_POST(self):
        if notebook_request(self,options.results):return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if size>8192:
                raise ValueError('请求过大')
            value=json.loads(self.rfile.read(size) or b'{}')
            if self.path=='/start':
                control.start(value.get('mode'),value.get('seconds'),value.get('record'))
            elif self.path=='/import' and options.archive:
                self.json_reply({'sessions':sync_latest(options.archive,options.results)})
                return
            elif self.path=='/stop':
                control.stop.set()
            elif self.path=='/viewed':
                if control.folder and value.get('folder')==control.folder.name:
                    value['server_received_wall_s']=time.time()
                    with (control.folder/'browser-viewed.jsonl').open('a') as stream:
                        stream.write(json.dumps(value)+'\n')
            else:
                self.send_error(404)
                return
            self.json_reply(control.state())
        except (ValueError,RuntimeError) as error:
            self.json_reply(dict(error=str(error)),409)


print(f'http://127.0.0.1:{options.port}/',flush=True)
def terminate(signum,frame):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM,terminate)
try:
    with ThreadingHTTPServer(('127.0.0.1',options.port),Handler) as http:
        control.resume_processing()
        http.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    control.stop.set()
    control.shutdown.set()
    if control.worker:
        control.worker.join(timeout=45)
    control.surface_worker.join(timeout=1)

"""限时单轮现场测试，仅通过本机 SSH 隧道打开。"""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Lock
import json,sys,subprocess,time,os,uuid
from urllib.parse import parse_qs,urlparse
from html import escape
from box_refinement_api import RefinementAPI
from box_coverage_api import handle_coverage,handle_alignment_upload,coverage_models

run,port,key=sys.argv[1:4]; root=Path.home()/'Desktop/Eyes/classroom_scan'
room=sys.argv[4:]==['room']
gaussian=room or sys.argv[4:]==['gaussian']
duration=180 if room else 60
scanner='box_gaussian_scan.py' if gaussian else 'box_rgbd_scan.py'
view_label='右侧为增量高斯侧移视角' if gaussian else '右侧为局部点云'
out=root/'results'/(run+'_move')
child=None
started=None
capture_source='live'
last_capture=root/'results'/('last_'+key+'.json')
if room and last_capture.exists():
    saved=json.loads(last_capture.read_text())
    candidate=root/'results'/saved['folder']
    if candidate.resolve().parent==(root/'results').resolve() and candidate.is_dir():
        out=candidate
        capture_source=saved.get('source','live')
last_active=time.monotonic()
start_lock=Lock()
refinement=RefinementAPI(root/'results')
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>计算盒移动建图测试</title><style>body{max-width:1120px;margin:4vh auto;background:#162020;color:white;font:18px system-ui}button{padding:12px 24px;font:inherit}img{max-width:100%}</style><h2>计算盒 · 移动点云</h2><p>把椅子和有纹理的背景一起拍进画面。点开始，先停稳，再缓慢横移到侧面，最后回到起点。</p><button id="btn">开始 60 秒移动测试</button><p id="st">等待开始</p><img id="im"><script>
const base=location.pathname.replace(/\\/$/,'');btn.onclick=async()=>{btn.disabled=true;try{const r=await fetch(base+'/start',{method:'POST'});if(!r.ok)st.textContent='未能启动，请查看当前状态'}catch{st.textContent='连接中断'}};
async function tick(){try{const r=await fetch(base+'/state');const s=await r.json();st.textContent=s.label;btn.disabled=s.phase!=='ready';if(s.img&&im.dataset.seq!==String(s.img)){im.dataset.seq=s.img;im.src=base+'/preview?t='+s.img}}catch{st.textContent='连接已结束，最后画面为历史记录';btn.disabled=true}setTimeout(tick,500)}tick();
</script></html>"""
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def send_data(self,mime,data,code=200,encoding=None):
        self.send_response(code);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store')
        if encoding:self.send_header('Content-Encoding',encoding)
        self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        route=urlparse(self.path).path
        if room and handle_coverage(self,route,key,out):return
        if room and refinement.get(self,route,key,out):return
        if route=='/'+key:
            if room:
                self.send_data('text/html; charset=utf-8',(Path(__file__).parent/'assets/room_capture.html').read_bytes());return
            content=page.replace('移动点云','增量高斯').replace('开始 60 秒移动测试','开始 60 秒高斯测试') if gaussian else page
            if room:
                content=content.replace('开始 60 秒高斯测试','开始房间采集').replace('计算盒 · 增量高斯','房间采集 · 盒端高斯预览').replace('把椅子和有纹理的背景一起拍进画面。点开始，先停稳，再缓慢横移到侧面，最后回到起点。','每段最长 3 分钟，同时录制彩色和深度。每次开始均另存一段。').replace('<p id="st">','<button id="end" disabled>结束并保存</button><p id="st">').replace("async function tick()", "document.querySelector('#end').onclick=()=>fetch(base+'/stop',{method:'POST'});async function tick()").replace("btn.disabled=s.phase!=='ready';","btn.disabled=!['ready','done','failed'].includes(s.phase);btn.textContent=['done','failed'].includes(s.phase)?'开始下一段':'开始房间采集';document.querySelector('#end').disabled=s.phase!=='running';")
            if room:
                content=content.replace('<button id="btn">','<label><input type="checkbox" id="detail" checked>近景细节模式</label> <button id="btn">').replace("fetch(base+'/start',","fetch(base+'/start'+(document.querySelector('#detail').checked?'?detail=1':''),").replace("btn.disabled=!['ready','done','failed'].includes(s.phase);","btn.disabled=!['ready','done','failed'].includes(s.phase);document.querySelector('#detail').disabled=btn.disabled;")
                content=content.replace('<button id="btn">','<label><input type="checkbox" id="hd">D435i 高清彩色 1280×720（试验）</label> <button id="btn">')
                content=content.replace("(document.querySelector('#detail').checked?'?detail=1':'')", "('?detail='+Number(detail.checked)+'&hd='+Number(hd.checked))").replace("document.querySelector('#detail').disabled=btn.disabled;","detail.disabled=hd.disabled=btn.disabled;")
                content=content.replace('<img id="im">','<p>左栏为相机实拍，中栏为高斯侧视，右栏为已建区域。失跟时缓慢转回拍过的门框或柜面。</p><img id="im">')
            if room:content=content.replace('<img id="im">','<p><a style="color:#aff0d8" href="'+key+'/viewer" target="_blank">打开可自由旋转的实时三维场景</a></p><img id="im">')
            self.send_data('text/html; charset=utf-8',content.encode());return
        if room and route=='/'+key+'/viewer':
            body='<html lang="zh"><meta charset="utf-8"><title>教室实时三维场景</title><style>body{margin:0;background:#172123;color:#edf2ec;font:16px system-ui}canvas{width:100vw;height:85vh;display:block}header{padding:12px}button{font:inherit;padding:8px}a{color:#aff0d8}</style><header><button id="front">回到拍摄起点</button> 左键旋转，右键平移，滚轮缩放。<p id="status">等待首个模型</p></header><canvas></canvas><script src="'+key+'/viewer.js"></script></html>'
            # 当前viewer为子路径，相对脚本须回到同一个采集入口。
            body=body.replace('src="'+key+'/viewer.js"','src="viewer.js"').replace('<p id="status">','<select id="region" aria-label="查看区域"></select><p id="status">')
            self.send_data('text/html; charset=utf-8',body.encode());return
        if room and route=='/'+key+'/viewer.js':
            self.send_data('text/javascript',(Path(__file__).parent/'assets/room_viewer.bundle.js').read_bytes());return
        if room and route=='/'+key+'/model-state':
            state=out/'live-model.json'
            if state.exists():self.send_data('application/json',state.read_bytes());return
        if room and route=='/'+key+'/model':
            requested=parse_qs(urlparse(self.path).query).get('rev',[''])[0]
            if requested.isdigit():
                compressed=out/f'model-{requested}.splat.gz'
                if compressed.exists():self.send_data('application/octet-stream',compressed.read_bytes(),encoding='gzip');return
                model=out/f'model-{requested}.splat'
                if not model.exists():model=out/f'model-{requested}.ply'
                if model.exists():self.send_data('application/octet-stream',model.read_bytes());return
            self.send_data('text/plain',b'model revision unavailable',409);return
        pic=out/'preview.jpg'
        if room and route=='/'+key+'/results':
            files=[]
            summary=out/'summary.json'
            if summary.exists():
                info=json.loads(summary.read_text())
                local_files=[p.name for p in sorted(out.glob('epoch-*.ply'),key=lambda path:int(path.stem.split('-')[-1]))]
                files=list(dict.fromkeys([*info.get('verified_files',[]),*info.get('joined_files',[]),*local_files]))
                refined=out/'refined-model.json'
                if refined.exists():files=[json.loads(refined.read_text())['file'],*files]
            body='<html lang="zh"><meta charset="utf-8"><title>保存的三维模型</title><body style="font:18px system-ui;padding:30px"><h1>保存的三维模型</h1><p>'+escape(out.name)+'</p>'
            body+=''.join('<p><a download href="saved?file='+escape(name)+'">'+escape(name)+'</a></p>' for name in files)
            for item in coverage_models(out)['items']:
                if item['key'].startswith('group-'):
                    revision=str(Path(item['file']).stat().st_mtime_ns)
                    body+='<p><a download href="coverage-bytes?key='+item['key']+'&amp;rev='+revision+'">'+escape(item['label'])+'</a></p>'
            if not files:body+='<p>这次尚未形成可保存的模型，请先检查采集状态。</p>'
            body+='</body></html>'
            self.send_data('text/html; charset=utf-8',body.encode());return
        if room and route=='/'+key+'/saved':
            name=parse_qs(urlparse(self.path).query).get('file',[''])[0]
            available={p.name for p in out.glob('*.ply')}
            if name in available:self.send_data('application/octet-stream',(out/name).read_bytes());return
            self.send_error(404);return
        if route=='/'+key+'/state':
            if room:refinement.maybe_snapshot(out,key)
            if child is None:
                phase='ready'
                label=('已载入上次录像生成的场景，可选择回放或当前相机。' if capture_source=='recorded' else '已载入上次保存的场景，准备好后可以开始新采集。') if (out/'summary.json').exists() else '相机待机，请准备好后点开始'
            elif child.poll() is None:phase,label='running','采集中 · 剩余约 %d 秒 · 左侧彩色，%s'%(max(0,duration-int(time.monotonic()-started)),view_label)
            elif (out/'summary.json').exists():
                phase='done'
                label='录像回放已结束，下方是回放最后一帧。' if capture_source=='recorded' else '采集已结束，相机已释放。下方是最后一帧。'
            else:
                phase='failed'
                log_path=root/'results'/(out.name+'.log')
                tail=log_path.read_bytes()[-1600:].decode(errors='replace').strip().splitlines() if log_path.exists() else []
                label='采集已停止。'+(tail[-1][:240] if tail else '启动失败，请检查设备连接。')
            if room and phase=='running':
                label='正在回放录像' if capture_source=='recorded' else '正在采集，剩余约 %d 秒'%max(0,duration-int(time.monotonic()-started))
                progress=out/'progress.json'
                if progress.exists():
                    info=json.loads(progress.read_text())
                    label+=f" · 已处理 {info['frames']} 帧 · 第 {info['epoch']} 段 · {info['gaussians']} 个高斯"
                    recovery=info.get('room_link',{})
                    verified=info.get('verified_return',{})
                    if info.get('reason')=='image_too_dark':
                        label+=' · 现场光线过暗，请开灯或让相机转向明亮处'
                    elif info.get('reason')=='camera_time_synchronizing':
                        label+=' · 相机时间同步中，已建场景保留'
                    elif info.get('reason')=='camera_exposure_settling':
                        label+=' · 彩色已连通，等待曝光与深度稳定'
                    elif info.get('reason')=='camera_frame_delayed':
                        label+=' · 图像延迟，正在等待新帧'
                    elif info.get('reason') and not info.get('delayed_display'):
                        label+=' · 等待定位，请缓慢转回拍过的位置'
                    elif verified:
                        label+=f" · 已保存回接房间 {verified['root']} · 已核实 {verified['saved_observations']} 次返回观测"
                        if verified['age_ms']>1800:label+=' · 当前位姿待重新核实'
                    elif recovery.get('status')=='checking':
                        label+=' · 已认出旧视角，正在核对位置'
                    elif recovery.get('status')=='separate':
                        label+=' · 位置尚未对齐，单独保存'
                    if info.get('color_size'):label+=' · 彩色 '+'×'.join(map(str,info['color_size']))
                    if info.get('delayed_display'):label+=' · 中栏为延迟画面'
            if room and child is not None:
                label+=' · 文件夹 '+out.name
            self.send_data('application/json',json.dumps(dict(phase=phase,label=label,room_recovery=room,
                folder=out.name,source=capture_source,refinement=refinement.state(out),refine_worker_available=time.monotonic()-refinement.worker_seen<10,
                has_saved_model=(out/'summary.json').exists() and (out/'detail-frames/frames.jsonl').exists(),
                has_refine_input=(out/'detail-frames/frames.jsonl').exists(),
                has_refined_model=(out/'refined-model.json').exists(),
                img=pic.stat().st_mtime_ns//1000000 if pic.exists() else 0)).encode());return
        if route=='/'+key+'/preview' and pic.exists():self.send_data('image/jpeg',pic.read_bytes());return
        self.send_error(404)
    def do_POST(self):
        global child,started,out,capture_source
        with start_lock:
            if room and handle_alignment_upload(self,urlparse(self.path).path,key,out):return
            if room and refinement.post(self,urlparse(self.path).path,key,out):return
            if room and self.path=='/'+key+'/stop' and child is not None and child.poll() is None and out.is_dir():
                (out/'stop.request').touch();self.send_data('text/plain',b'OK');return
            endpoint=urlparse(self.path)
            if endpoint.path!='/'+key+'/start' or (child is not None and (not room or child.poll() is None)):self.send_error(409);return
            if room:
                out=root/'results'/(run+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
            started=time.monotonic()
            with (root/'results'/(out.name+'.log')).open('wb') as log:
                options=parse_qs(endpoint.query)
                capture_source='recorded' if options.get('source')==['recorded'] else 'live'
                mode='replay' if capture_source=='recorded' else 'live'
                cmd=[sys.executable,'-B',str(Path(__file__).parent/scanner),mode,str(out),'--seconds',str(900 if mode=='replay' else duration)]
                if mode=='replay':cmd.extend(('--capture',str(root/'results/classroom_20261113_1794573302_20261113_205758_ca40cf50'),'--full-capture'))
                if room:cmd.extend(('--room-recovery','--async-tracking','--capture-fps','15'))
                if room and mode=='live':cmd.append('--record-rgbd')
                if room and options.get('detail')==['1']:cmd.append('--persistent-detail')
                if room and options.get('detail')==['1']:cmd.append('--fine-detail')
                if room and options.get('hd')==['1']:cmd.append('--hd-color')
                child=subprocess.Popen(cmd,stdout=log,stderr=log,env=dict(os.environ,
                    OPENBLAS_NUM_THREADS='1',CAPTURE_LAUNCHED_MS=str(time.time()*1000)))
                if room and options.get('parallel')==['1']:
                    (root/'results'/(out.name+'.parallel.json')).write_text(json.dumps(dict(started_ms=time.time()*1000)))
                last_capture.with_suffix('.tmp').write_text(json.dumps(dict(folder=out.name,source=capture_source)))
                os.replace(last_capture.with_suffix('.tmp'),last_capture)
        self.send_data('text/plain',b'OK')
http=ThreadingHTTPServer(('127.0.0.1',int(port)),Handler);http.timeout=1
print('READY',flush=True)
try:
    while room or child is None or time.monotonic()-started<duration+180:
        http.handle_request()
finally:
    if child is not None and child.poll() is None:child.terminate();child.wait(timeout=8)
    http.server_close()


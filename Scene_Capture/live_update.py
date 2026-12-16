"""固定参考三态现场入口：device 显式 --start 才访问相机；replay 只读文件。"""
import argparse
import hashlib
import json
import shutil
import threading
import time
from datetime import datetime
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import cv2
import numpy as np
from live_update_core import FramePacket, SceneCore

BASE = Path(__file__).resolve().parent


class Hub:
    def __init__(self, core=None, ttl_s=.5):
        self.lock = threading.RLock()
        self.core=core
        self.ttl_s=ttl_s
        self.published_mono=None
        self.output = None
        self.controls = []
        self.display = []
        self.expired_rows = []
        self.begin_pending = False

    def publish(self, output):
        with self.lock:
            self.output = output
            self.published_mono=time.monotonic()

    def expire_if_stale(self):
        with self.lock:
            if (self.core is not None and self.output is not None and
                self.output.status['status'] in ('LIVE','PREVIEW') and
                ((self.output.status.get('valid_until_output_epoch_s') is not None and
                  time.time()>self.output.status['valid_until_output_epoch_s']) or
                 (self.output.status.get('valid_until_output_epoch_s') is None and
                  self.published_mono is not None and time.monotonic()-self.published_mono>self.ttl_s))):
                self.output=self.core.expire()
                self.expired_rows.append(self.output.status)
                self.published_mono=time.monotonic()

    def take_controls(self):
        with self.lock:
            controls, self.controls = self.controls, []
        return controls


def make_handler(hub):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(BASE.parent), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path not in ('/status.json','/live.bin','/rgb.jpg'):
                return super().do_GET()
            hub.expire_if_stale()
            with hub.lock:
                packet = hub.output
            if packet is None:
                return self.send_error(503, 'no frame')
            layer = parse_qs(parsed.query).get('layer',['current'])[0]
            if parsed.path == '/status.json':
                data = json.dumps(packet.status, ensure_ascii=False).encode('utf8')
                kind = 'application/json'
            elif parsed.path == '/rgb.jpg':
                data, kind = packet.rgb_jpg, 'image/jpeg'
            else:
                if layer not in packet.blobs:
                    return self.send_error(400, 'unknown layer')
                data, kind = packet.blobs[layer], 'application/octet-stream'
            self.send_response(200)
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Version',str(packet.status['version']))
            self.send_header('X-Epoch',str(packet.status['epoch']))
            self.send_header('X-Source-Frame',str(packet.status.get('frame_id')))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path in ('/begin','/reset'):
                with hub.lock:
                    state = hub.output.status if hub.output else {}
                    event = self.path[1:]
                    allowed = (state.get('status')=='PREVIEW' and not hub.begin_pending and
                               hub.core is not None and hub.core.phase=='PREVIEW' if event == 'begin' else
                               state.get('status') not in (None,'STOPPED'))
                    if allowed:
                        hub.controls.append((event,time.monotonic(),time.time()))
                        if event=='begin':hub.begin_pending=True
                        hub.display.append({'event':'user_started_movement_steps' if event=='begin' else
                                            'user_reset_reference','server_received':time.time()})
                self.send_response(204 if allowed else 409)
                self.end_headers()
                return
            if self.path != '/shown':
                return self.send_error(404)
            try:
                body = json.loads(self.rfile.read(min(4096,int(self.headers.get('Content-Length','0')))))
            except (ValueError,OverflowError):
                return self.send_error(400)
            with hub.lock:
                hub.display.append({**body,'server_received':time.time()})
            self.send_response(204)
            self.end_headers()
    return Handler


def save_visual(out, key, packet, output):
    if packet.rgb_bgr is None:
        return
    cv2.imwrite(str(out / f'{key}_rgb.jpg'), packet.rgb_bgr)
    depth = output.masks['raw_depth_m']
    depth_image = cv2.applyColorMap(np.clip(depth/4*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
    depth_image[depth <= 0] = 0
    cv2.imwrite(str(out / f'{key}_depth.png'),cv2.resize(depth_image,(640,480),interpolation=cv2.INTER_NEAREST))
    bgr = {'current':(70,200,70),'historical_unknown':(50,160,255),'confirmed_interval':(0,0,255)}
    for name,color in bgr.items():
        image = np.zeros((240,320,3),np.uint8)
        image[output.masks[name]] = color
        cv2.imwrite(str(out / f'{key}_{name}.png'),cv2.resize(image,(640,480),interpolation=cv2.INTER_NEAREST))
    np.savez_compressed(out / f'{key}.npz',raw_depth_m=depth,
        filtered_depth_m=output.masks['filtered_depth_m'],
        surface_depth_m=output.masks['surface_depth_m'],
        current=output.masks['current'],historical_unknown=output.masks['historical_unknown'],
        confirmed_interval=output.masks['confirmed_interval'],
        current_clear_start_m=output.masks['current_clear_start_m'],
        current_clear_end_m=output.masks['current_clear_end_m'])


def make_view(out, views):
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>同入口三态回放</title>
<style>body{background:#14202b;color:#e8f1f8;font:16px system-ui;margin:22px;max-width:1260px}select{font:inherit}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{background:#233446;padding:10px}.card img{width:100%}a{color:#9cd7ff}</style>
<h1>live_update.py 同入口真实文件回放</h1><p>绿：当前有效；橙：历史未知；红：本帧有有效远表面支撑的清空区间。历史回放不续期为实时依据。</p><select id="pick"></select><p id="meta"></p><div class="grid"><div class="card">原始彩色帧<img id="rgb"></div><div class="card">原始对齐深度<img id="depth"></div><div class="card">当前有效<img id="current"></div><div class="card">历史未知<img id="historical_unknown"></div><div class="card">确认清空<img id="confirmed_interval"></div></div><p><a href="frames.jsonl">逐帧状态</a> · <a href="run.json">来源与代码版本</a></p>
<script>const v=__VIEWS__,p=document.querySelector('#pick');for(const x of v){let o=document.createElement('option');o.value=x.key;o.textContent=x.key+' · '+x.status+' · epoch '+x.epoch;p.append(o)}function show(){let x=v.find(t=>t.key===p.value);if(!x)return;for(const id of ['rgb','depth','current','historical_unknown','confirmed_interval'])document.getElementById(id).src=x.key+'_'+id+(id==='rgb'?'.jpg':'.png');document.querySelector('#meta').textContent=`源帧 ${x.frame_id}；原始时间 ${x.original_depth_timestamp_ms} ms；版本 ${x.version}；当前 ${x.current_points}；未知 ${x.historical_unknown_points}；清空 ${x.confirmed_interval_points}`;}p.onchange=show;show();</script></html>'''
    (out / '查看结果.html').write_text(html.replace('__VIEWS__',json.dumps(views,ensure_ascii=False)),encoding='utf8')


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


class Recorder:
    def __init__(self, core, out, hub=None):
        self.core,self.out,self.hub=core,out,hub
        out.mkdir(parents=True,exist_ok=True)
        self.rows=[]
        self.views=[]
        self.last_status=None

    def emit(self, packet):
        if self.hub:
            with self.hub.lock:
                output = self.core.process(packet)
                self.hub.output=output
                self.hub.published_mono=time.monotonic()
        else:
            output = self.core.process(packet)
        row = output.status
        self.rows.append(row)
        if len(self.rows)==1 or row['status'] != self.last_status or row['new_clear_events']>0 or len(self.rows)%10==0:
            key=f"v{row['version']:05d}"
            save_visual(self.out,key,packet,output)
            self.views.append({'key':key,**{k:row.get(k) for k in ('version','status','epoch','frame_id',
                'original_depth_timestamp_ms','current_points','historical_unknown_points','confirmed_interval_points')}})
        self.last_status=row['status']
        return output

    def close(self, reason):
        if self.hub:
            with self.hub.lock:
                stopped=self.core.stop(reason)
                self.hub.output=stopped
                self.hub.published_mono=time.monotonic()
        else:
            stopped=self.core.stop(reason)
        if self.hub:
            self.rows.extend(self.hub.expired_rows)
            self.rows.sort(key=lambda row: row['version'])
        self.rows.append(stopped.status)
        with (self.out/'frames.jsonl').open('w',encoding='utf8') as f:
            for r in self.rows:
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
        make_view(self.out,self.views)
        run={'schema':'scene-live-run.v1','schema_version':1,'source_info':self.core.source_info,'color_intrinsics':self.core.intrinsics,
             'depth_scale_m':self.core.depth_scale_m,'frames':len(self.rows),'stop_reason':reason,
             'implementation_sha256':{n:hash_file(BASE/n) for n in ('live_update.py','live_update_core.py','surface_v1.py')},
             'output':'historical_record_not_live'}
        (self.out/'run.json').write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding='utf8')
        return stopped


def replay_source(capture, out, max_samples=None):
    capture=Path(capture).resolve()
    meta=json.loads((capture/'result.json').read_text(encoding='utf8'))
    modern=meta.get('schema')=='scene-live-device.v1'
    k=meta['intrinsics'];scale=meta['depth_scale']
    rows={r['version']:r for r in meta['frames']}
    samples=sorted((capture/'samples').glob('*.npz'))
    if not samples:
        raise FileNotFoundError('真实 samples 为空：'+str(capture))
    if max_samples is not None:
        samples=samples[:max_samples]
    source_meta_path=capture/'source_info.json'
    db3_meta=None
    fixture_manifest_path=capture/'fixture_manifest.json'
    if fixture_manifest_path.is_file():
        fixture=json.loads(fixture_manifest_path.read_text(encoding='utf8'))
        if fixture.get('schema')!='scene-live-fixture.v1':
            raise ValueError('未知夹具版本')
        for item in fixture['files']:
            if hash_file(capture/item['path'])!=item['sha256']:
                raise ValueError('夹具源文件SHA-256不一致：'+item['path'])
    if modern:
        source_info={**meta['source_info'],'capture_id':capture.name,
                     'record_result_sha256':hash_file(capture/'result.json')}
    elif source_meta_path.is_file():
        source_info=json.loads(source_meta_path.read_text(encoding='utf8'))
        if fixture_manifest_path.is_file():
            source_info['fixture_manifest_sha256']=hash_file(fixture_manifest_path)
    elif (capture/'source.db3').is_file():
        from replay_v1 import db3_camera_info, db3_stream_metadata
        db3_meta=db3_stream_metadata(capture/'source.db3')
        source_info={'capture_id':capture.name,'source_result':str(capture/'result.json'),
                     'capture_manifest_sha256':hash_file(capture/'result.json'),
                     'raw_db3_sha256':hash_file(capture/'source.db3'),
                     'raw_camera_info':db3_camera_info(capture/'source.db3'),
                     'tf_ref_0':db3_meta['tf_ref_0'],
                     'tf_direction':'topic ref_0 only; depth-to-color matrix direction not asserted',
                     'color_intrinsics':k,'depth_scale_m':scale,
                     'aligned_to':'color','raw_timestamp_domain':'from DB3 image/metadata per frame'}
    else:
        source_info={'capture_id':capture.name,'source_result':str(capture/'result.json'),
                     'raw_depth_intrinsics':'unknown_in_result_json',
                     'depth_to_color_extrinsics':'unknown_in_result_json',
                     'color_intrinsics':k,'depth_scale_m':scale,
                     'aligned_to':'color','raw_timestamp_domain':'unknown_without_metadata'}
    core=SceneCore(k,scale,source_info)
    recorder=Recorder(core,out)
    display=(sorted(meta.get('controls',[]),key=lambda e:e['applied_before_version']) if modern else
        sorted((e for e in meta.get('display',[]) if e.get('event') in
                ('user_reset_reference','user_started_movement_steps')),key=lambda e:e['server_received']))
    event_idx=0
    frame_meta={}
    frame_meta_path=capture/'frame_metadata.jsonl'
    if frame_meta_path.is_file():
        frame_meta={r['version']:r for r in (json.loads(s) for s in frame_meta_path.read_text(encoding='utf8').splitlines())}
    elif modern:
        frame_meta={version:{'color_frame_id':row.get('color_frame_id'),
                             'depth_domain':row.get('original_timestamp_domain',{}).get('depth','unknown'),
                             'rgb_domain':row.get('original_timestamp_domain',{}).get('rgb','unknown')}
                    for version,row in rows.items()}
    elif db3_meta is not None:
        from replay_v1 import match_timestamp
        for version,row in rows.items():
            depth=match_timestamp(db3_meta['frame_metadata']['depth'],row['depth_timestamp_ms'],row['frame'])
            color=match_timestamp(db3_meta['frame_metadata']['color'],row['rgb_timestamp_ms'])
            if depth is None or color is None:
                continue
            frame_meta[version]={'color_frame_id':color['frame_id'],
                                 'depth_domain':depth['timestamp_domain'],'rgb_domain':color['timestamp_domain']}
    try:
        for sample in samples:
            version=int(sample.stem[1:]);row=rows[version]
            row_clock=(row.get('source_capture_epoch_s') if row.get('source_capture_epoch_s') is not None else
                       row.get('source_monotonic_s',row.get('capture_epoch')))
            while event_idx<len(display) and (display[event_idx]['applied_before_version']<=version if modern else
                                               display[event_idx]['server_received']<=row['capture_epoch']):
                event=display[event_idx]['event']
                core.control('reset' if event in ('reset','user_reset_reference') else 'begin',
                             monotonic_s=row_clock)
                event_idx+=1
            data=np.load(sample)
            rgb=cv2.imread(str(sample.with_suffix('.jpg')))
            if rgb is None:
                raise FileNotFoundError(str(sample.with_suffix('.jpg')))
            md=frame_meta.get(version,{})
            depth_timestamp=row.get('original_depth_timestamp_ms',row.get('depth_timestamp_ms'))
            source_capture_epoch=row.get('source_capture_epoch_s',row.get('capture_epoch'))
            source_monotonic=row.get('source_monotonic_s')
            if source_capture_epoch is None and source_monotonic is None and md.get('depth_domain') in (
                    'System Time','timestamp_domain.system_time') and depth_timestamp is not None:
                source_monotonic=depth_timestamp/1000
            packet=FramePacket(data['depth'],rgb,row.get('frame_id',row.get('frame')),md.get('color_frame_id'),
                depth_timestamp,
                row.get('original_rgb_timestamp_ms',row.get('rgb_timestamp_ms')),
                md.get('depth_domain','unknown'),md.get('rgb_domain','unknown'),
                'replay',source_info.get('capture_id',capture.name),str(sample),
                source_capture_epoch,
                row.get('ingest_epoch_s',time.time()),source_monotonic,
                row['status'],row.get('pose_motion_px',row.get('motion_px')),
                row.get('pose_inliers',row.get('inliers',0)),source_record_version=version,
                source_elapsed_s=row.get('source_elapsed_s',row.get('elapsed_s')),
                phase_elapsed_s=row.get('phase_elapsed_s'))
            recorder.emit(packet)
        recorder.close('replay_end')
    except Exception:
        recorder.close('source_error')
        raise
    print(json.dumps({'capture':capture.name,'frames':len(recorder.rows),'out':str(out),
                      'status':'STOPPED'},ensure_ascii=False))
    return recorder


def device_source(args, out, backend=None, dest_override=None):
    if not args.start:
        print('device 模式须显式 --start；未访问相机')
        return None
    if shutil.disk_usage(BASE).free < 6*1024**3:
        raise RuntimeError('剩余空间不足6GiB，未启动相机')
    if backend is None:
        import pyrealsense2 as rs  # 只在明确 device --start 后加载 SDK。
    else:
        rs=backend  # 仅逻辑测试注入；不可当实机结果。
    pipe=None;server=None;recorder=None;started=False;failure=None;cleanup_errors=[]
    dest=Path(dest_override) if dest_override is not None else BASE/'captures'/datetime.now().strftime('%Y%m%d_%H%M%S_dynamic_v1')
    controls=[];source_info=None;color_k=None;scale=None
    try:
        devices=rs.context().query_devices()
        if len(devices)!=1:
            raise RuntimeError('需且仅连接一台 RealSense，未启动相机')
        dest.mkdir(parents=True,exist_ok=backend is not None)
        (dest/'samples').mkdir(exist_ok=backend is not None)
        if backend is None:
            (BASE/'active_dynamic.json').write_text(json.dumps({'folder':str(dest),
                'entry':'live_update.py --source device --start','status':'initializing'},ensure_ascii=False),encoding='utf8')
        pipe=rs.pipeline();config=rs.config()
        config.enable_stream(rs.stream.color,640,480,rs.format.bgr8,15)
        config.enable_stream(rs.stream.depth,640,480,rs.format.z16,15)
        config.enable_record_to_file(str(dest/'source.db3'))
        profile=pipe.start(config);started=True
        def intr(stream):
            p=profile.get_stream(stream).as_video_stream_profile().get_intrinsics()
            return {'width':p.width,'height':p.height,'fx':p.fx,'fy':p.fy,
                    'ppx':p.ppx,'ppy':p.ppy,'model':str(p.model),'coeffs':list(p.coeffs)}
        color_k=intr(rs.stream.color);depth_k=intr(rs.stream.depth)
        extr=profile.get_stream(rs.stream.depth).as_video_stream_profile().get_extrinsics_to(
            profile.get_stream(rs.stream.color).as_video_stream_profile())
        scale=profile.get_device().first_depth_sensor().get_depth_scale()
        source_info={'source':'device','device_serial':devices[0].get_info(rs.camera_info.serial_number),
            'raw_depth_intrinsics':depth_k,'color_intrinsics':color_k,
            'depth_to_color_extrinsics':{'rotation':list(extr.rotation),'translation':list(extr.translation),
                'sdk_rotation_storage':'flat column-major','sdk_direction':'depth_stream.get_extrinsics_to(color_stream)'},
            'aligned_depth_intrinsics':None,'depth_scale_m':scale,'aligned_to':'color',
            'raw_depth_coordinate_frame':'depth_optical','aligned_depth_coordinate_frame':'color_optical',
            'sample_stride_xy':[2,2],'sample_origin_xy':[0,0]}
        core=SceneCore(color_k,scale,source_info)
        hub=Hub(core);recorder=Recorder(core,out,hub)
        server=ThreadingHTTPServer(('127.0.0.1',8770),make_handler(hub))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        align=rs.align(rs.stream.color)
        start=time.monotonic();wait_start=start;begin_time=None;last_save=-1
        if backend is None:
            (BASE/'active_dynamic.json').write_text(json.dumps({'folder':str(dest),
                'entry':'live_update.py --source device --start','status':'started'},ensure_ascii=False),encoding='utf8')
        print('三态设备页：http://127.0.0.1:8770/Scene_Capture/live_update.html',flush=True)
        while True:
            now=time.monotonic()
            for event,mono,wall in hub.take_controls():
                with hub.lock:
                    core.control(event,mono)
                    if event in ('begin','reset'):
                        hub.begin_pending=False
                controls.append({'event':event,'server_received':wall,'applied_before_version':core.version+1,
                    'epoch_after_control':core.surface.epoch})
                if event=='begin':begin_time=mono
                else:begin_time=None;wait_start=mono
            if begin_time is not None and now-begin_time>=args.seconds:break
            if begin_time is None and now-wait_start>120:break
            if now-start>240:break
            try:
                raw_frames=pipe.wait_for_frames(5000)
                raw_df=raw_frames.get_depth_frame()
                frames=align.process(raw_frames)
                df,cf=frames.get_depth_frame(),frames.get_color_frame()
            except RuntimeError:
                raw_df=df=cf=None
            if not raw_df or not df or not cf:
                packet=FramePacket(None,None,None,None,None,None,'unknown','unknown','device',
                    dest.name,None,None,time.time(),time.monotonic(),
                    source_elapsed_s=now-start,
                    phase_elapsed_s=None if begin_time is None else now-begin_time)
            else:
                if source_info['aligned_depth_intrinsics'] is None:
                    p=df.profile.as_video_stream_profile().get_intrinsics()
                    source_info['aligned_depth_intrinsics']={'width':p.width,'height':p.height,
                        'fx':p.fx,'fy':p.fy,'ppx':p.ppx,'ppy':p.ppy,'model':str(p.model),'coeffs':list(p.coeffs)}
                packet=FramePacket(np.asanyarray(df.get_data()).copy(),np.asanyarray(cf.get_data()).copy(),
                    raw_df.get_frame_number(),cf.get_frame_number(),raw_df.get_timestamp(),cf.get_timestamp(),
                    str(raw_df.get_frame_timestamp_domain()),str(cf.get_frame_timestamp_domain()),'device',
                    dest.name,None,None,time.time(),time.monotonic(),raw_depth_u16=np.asanyarray(raw_df.get_data()).copy(),
                    aligned_depth_frame_id=df.get_frame_number(),source_elapsed_s=now-start,
                    phase_elapsed_s=None if begin_time is None else now-begin_time)
            output=recorder.emit(packet)
            if df and cf and packet.monotonic_s-last_save>.3:
                key=f"f{output.status['version']:05d}"
                cv2.imwrite(str(dest/'samples'/(key+'.jpg')),packet.rgb_bgr)
                np.savez_compressed(dest/'samples'/(key+'.npz'),depth=packet.depth_u16,
                    raw_depth_u16=packet.raw_depth_u16,aligned_depth_u16=packet.depth_u16,
                    surface_depth=core.surface.surface,current=output.masks['current'],
                    historical_unknown=output.masks['historical_unknown'],
                    cleared_interval=output.masks['confirmed_interval'])
                last_save=packet.monotonic_s
    except Exception as exc:
        failure=str(exc)
        raise
    finally:
        if recorder is not None:
            try:recorder.close('source_error' if failure else 'device_stopped')
            except Exception as exc:cleanup_errors.append('recorder_close: '+str(exc))
        if server is not None:
            try:server.shutdown();server.server_close()
            except Exception as exc:cleanup_errors.append('server_shutdown: '+str(exc))
        if started and pipe is not None:
            try:pipe.stop()
            except Exception as exc:cleanup_errors.append('pipe_stop: '+str(exc))
        if dest.exists():
            report={'schema':'scene-live-device.v1','status':'failed' if failure or cleanup_errors else 'completed',
                'error':failure,'cleanup_errors':cleanup_errors,
                'frames':recorder.rows if recorder else [],'controls':controls,
                'display':hub.display if recorder else [],'intrinsics':color_k,'depth_scale':scale,
                'source_info':source_info}
            (dest/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
            if backend is None:
                (BASE/'active_dynamic.json').write_text(json.dumps({'folder':str(dest),
                    'entry':'live_update.py --source device --start','status':report['status']},ensure_ascii=False),encoding='utf8')
    if cleanup_errors:
        raise RuntimeError('设备清理失败：'+'; '.join(cleanup_errors))
    return recorder


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=('device','replay'),default='device')
    p.add_argument('--start',action='store_true',help='仅 device 模式显式启动相机')
    p.add_argument('--capture',type=Path,help='replay 模式的现有真实采集目录')
    p.add_argument('--pose-input',type=Path,help='移动批次的只读上游位姿JSON；仅开发点云配准展示')
    p.add_argument('--producer-bundle',type=Path,help='显式使用已核冻结生产ZIP核旧pose的8项来源hash')
    p.add_argument('--source-capture-origin',type=Path,help='镜像数据的原生产者capture绝对路径，须与pose声明一致')
    p.add_argument('--out',type=Path,help='输出目录；replay 默认为 evidence/live_update_v1/<capture>')
    p.add_argument('--seconds',type=int,default=70)
    p.add_argument('--max-samples',type=int,help='仅文件回放快速检查')
    args=p.parse_args(argv)
    if args.source=='replay':
        if args.start: p.error('replay 不使用 --start')
        if args.capture is None:p.error('replay 必须提供 --capture')
        out=args.out or BASE/'evidence/live_update_v1'/args.capture.name
        if args.pose_input is not None:
            from pose_register_v1 import run_pose_replay
            return run_pose_replay(args.capture,args.pose_input,out,
                producer_bundle=args.producer_bundle,source_capture_origin=args.source_capture_origin)
        if args.producer_bundle is not None or args.source_capture_origin is not None:
            p.error('来源映射参数仅适用于 --pose-input')
        return replay_source(args.capture,out,args.max_samples)
    if args.capture is not None:p.error('device 不接收 --capture')
    if args.pose_input is not None:p.error('device 不接收 --pose-input')
    if args.producer_bundle is not None or args.source_capture_origin is not None:p.error('device 不接收冻结来源映射参数')
    out=args.out or BASE/'evidence/live_update_v1'/datetime.now().strftime('%Y%m%d_%H%M%S_device')
    return device_source(args,out)


if __name__=='__main__':
    main()

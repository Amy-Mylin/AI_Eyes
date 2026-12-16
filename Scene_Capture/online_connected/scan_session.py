"""盒端连续扫描，设备与原速回放共用定位、建图和发布通道。"""
import argparse
import hashlib
import math
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[1]
LEGACY = MODULE / 'app/room_recovery'
sys.path.insert(1, str(LEGACY))
import cv2
import numpy as np
from box_depth_projection import color_depth_map
from box_paced_replay import PacedRecordedFrames
from box_recorded_frames import recorded_frames, recording_index
import box_rgbd_scan
from gyro_prior import GyroRecorder, RecordedGyro, VisualAgreement, rotation_error_deg
from buffered_input import BufferedInput,PreparedFrames,ordered_replay
from return_view import ReturnView


def atomic_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def scaled_intrinsics(original, width):
    ratio = min(1., width / original['width'])
    intrinsics = dict(original, width=round(original['width']*ratio), height=round(original['height']*ratio),
                      fx=original['fx'] * ratio, fy=original['fy'] * ratio,
                      ppx=(original['ppx'] + .5) * ratio - .5,
                      ppy=(original['ppy'] + .5) * ratio - .5)
    return intrinsics


def registered_frame(frame, width, projection=color_depth_map):
    intrinsics = scaled_intrinsics(frame.calibration['color'],width)
    reduced = replace(frame,
        rgb=cv2.resize(frame.rgb, (intrinsics['width'], intrinsics['height']), interpolation=cv2.INTER_AREA),
        calibration=dict(frame.calibration, color=intrinsics))
    depth = projection(reduced)
    depth = np.ascontiguousarray(np.where(np.isfinite(depth) & (depth >= .2) & (depth <= 6), depth, 0), np.float32)
    return reduced.rgb, depth, intrinsics


def write_calibration(path, intrinsics):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    for key in ('width', 'height', 'fx', 'fy'):
        storage.write(key, intrinsics[key])
    storage.write('cx', intrinsics['ppx'])
    storage.write('cy', intrinsics['ppy'])
    storage.release()


def archive_audit(folder, rows):
    rgb,depth=recording_index(folder)
    image_ids={row['frame'] for row in rows}
    mapped={row['frame'] for row in rows if row['tracking']}
    in_record=sorted(mapped & rgb.keys(),key=lambda n:rgb[n][0])
    stamps=[value[0]/1000 for value in rgb.values()]
    if not stamps:return {'state':'no_rgb'}
    valid_times=[rgb[i][0]/1000 for i in in_record]
    bounds=[min(stamps),*valid_times,max(stamps)]
    return {'state':'read_only_archive_checked','stored_rgb':len(rgb),'stored_depth':len(depth),
            'processed_unique':len(image_ids),'tracked_unique_in_record':len(in_record),
            'absent_from_raw':sorted(image_ids-rgb.keys()),'valid_source_fraction':len(in_record)/len(rgb),
            'longest_gap_s':max(b-a for a,b in zip(bounds,bounds[1:])),
            'head_gap_s':bounds[1]-bounds[0],'tail_gap_s':bounds[-1]-bounds[-2],
            'rgb_clock_domains':sorted({x[2] for x in rgb.values()}),'depth_clock_domains':sorted({x[2] for x in depth.values()})}


def run_scan(mode, output, capture, seconds=180, width=None, stop=None, parameters=None,replay_cache=None,binary=None):
    output = Path(output).resolve()
    if capture is not None:capture=Path(capture).resolve()
    output.mkdir(parents=True, exist_ok=False)
    stop = stop or threading.Event()
    if parameters is None:
        config_dir=Path('/home/mylin/Downloads/peizhi/classroom_scan')
        wearable=config_dir/'online-connected-wearable-20261116.txt'
        parameters=wearable if wearable.is_file() else config_dir/'online-connected-candidate-20261115.txt'
    parameters=Path(parameters)
    if not parameters.is_file():raise ValueError('连续扫描参数文件缺失 '+str(parameters))
    cv2.setNumThreads(2)
    started = time.monotonic()
    counts = Counter()
    termination='source_exhausted'
    source = None
    backend = None
    backend_log = None
    first_model = None
    first_input = None
    first_source_stamp = None
    source_clock_offset = None
    last_image = 0.
    rows = []
    gyro=None
    last_good_ms=None
    last_good_stamp=None
    last_good_pose=None
    agreement=VisualAgreement()
    config=parameters.read_text().splitlines()
    binary=Path(binary or HERE/'build/native_connected').resolve()
    settings=dict(line.split('=',1) for line in config if '=' in line and not line.lstrip().startswith('#'))
    if width is None:
        width=int(settings.get('Wear/TrackingWidth',640))
    if not 160<=width<=1280:raise ValueError('定位图像宽度超出支持范围')
    atomic_json(output/'run-provenance.json',{'mode':mode,'origin':str(capture) if capture and mode!='live' else None,
        'parameters':config,'parameters_sha256':hashlib.sha256(parameters.read_bytes()).hexdigest(),
        'backend_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
        'python_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
           [HERE/'scan_session.py',HERE/'buffered_input.py',HERE/'gyro_prior.py',HERE/'return_view.py',Path(box_rgbd_scan.__file__)] if p.is_file()},
        'tracking_width':width,'source_mode':mode,'wearer_motion_ground_truth':None})
    gyro_requested=settings.get('Wear/GyroPrior')=='1'
    buffer_requested=settings.get('Wear/BufferedInput')=='1'
    return_view=ReturnView(output) if settings.get('Wear/ReturnView')=='1' else None
    pipelined=settings.get('Wear/Pipeline')=='1'
    projection=color_depth_map
    if settings.get('Wear/CachedProjection')=='1':
        from cached_projection import project,library
        try:library();projection=project
        except OSError:atomic_json(output/'projection-fallback.json',dict(reason='高速投影内核缺失，使用原始内核'))
    target_hz=float(settings.get('Wear/TargetHz',0))
    if not 0<=target_hz<=60:raise ValueError('定位帧率参数无效')
    capacity=int(settings.get('Wear/QueueFrames',3));max_wait=float(settings.get('Wear/MaxQueueMs',200))/1000.
    if capacity<1 or capacity>30 or not 0<max_wait<=2:raise ValueError('输入缓冲参数无效')
    gyro_protocol=False
    state = dict(phase='running', source_mode=mode, folder=output.name,
                 frames=0, tracked=0, lost=0, message='等待彩色和深度帧')
    atomic_json(output/'progress.json', state)
    def start_backend(intrinsics):
        nonlocal gyro_protocol
        write_calibration(output/'registered-calibration.yaml', intrinsics)
        log=(output/'backend.log').open('wb')
        environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
        process=subprocess.Popen([str(binary),str(output),
            str(output/'registered-calibration.yaml'),str(parameters)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,env=environment)
        while True:
            line=process.stdout.readline()
            if not line:
                log.close()
                process.wait()
                raise RuntimeError('定位器初始化失败，请查看 backend.log')
            try:
                ready=json.loads(line)
                if ready.get('ready'):
                    gyro_protocol=ready.get('gyro_protocol',False)
                    break
            except (json.JSONDecodeError,UnicodeDecodeError):
                log.write(line)
        return process,log
    try:
        if mode!='live':
            path=(Path('/home/mylin/Downloads/peizhi/classroom_scan/sdk-calibration-045322072127-640x480.json')
                  if mode=='shared_replay' else Path(capture)/'calibration.json')
            calibration=json.loads(path.read_text())
            backend,backend_log=start_backend(scaled_intrinsics(calibration['color'],width))
        if mode == 'live':
            video_nodes=list(Path('/dev').glob('video*'))
            busy=subprocess.run(['fuser',*[str(path) for path in video_nodes]],capture_output=True)
            if busy.returncode==0:
                raise RuntimeError('相机正被另一流程使用，请等待其释放后再开始')
            box_rgbd_scan.out = output
            if gyro_requested:gyro=GyroRecorder(output)
            source = box_rgbd_scan.frames_live(output/'room_rgbd.db3', (1280,720), 15,serial='045322072127',motion_tap=gyro)
            if buffer_requested:source=BufferedInput(source,output,False,depth=capacity,max_wait=max_wait,target_hz=target_hz)
        elif mode == 'shared_replay':
            from shared_capture import shared_frames
            feed=shared_frames(capture,Path('/home/mylin/Downloads/peizhi/classroom_scan/sdk-calibration-045322072127-640x480.json'))
            if buffer_requested:source=BufferedInput(feed,output,True,depth=capacity,max_wait=max_wait,target_hz=target_hz)
            else:source=PacedRecordedFrames(capture,output,transport_ms=70.,frame_source=feed)
        elif mode in ('paced_replay','ordered_replay'):
            feed=recorded_frames(capture,full=True,with_clock=True)
            if replay_cache:
                from packed_raw_replay import CachedFrames
                feed=CachedFrames(capture,Path(replay_cache),output,width)
            if gyro_requested and (capture/'gyro.jsonl').is_file():
                try:
                    gyro=RecordedGyro(capture)
                except (ValueError,OSError) as error:
                    atomic_json(output/'gyro-replay-warning.json',{'reason':str(error)})
            if mode=='ordered_replay':source=ordered_replay(feed,output,hz=target_hz or 12.)
            elif buffer_requested:source=BufferedInput(feed,output,True,depth=capacity,max_wait=max_wait,target_hz=target_hz)
            else:source = PacedRecordedFrames(capture, output, transport_ms=70.,frame_source=feed)
        else:
            source = recorded_frames(capture, full=True,with_clock=True)
        if pipelined and isinstance(source,BufferedInput):
            source=PreparedFrames(source,lambda frame,w:registered_frame(frame,w,projection),width)
        last_rgb_id=None;last_time=None
        with (output/'tracking.jsonl').open('w', buffering=1) as log,(output/'received.jsonl').open('w',buffering=1) as provenance:
            for packet in source:
                native,domains=packet[:2]
                elapsed=(time.monotonic()-started if mode=='live' else
                         (native.rgb_timestamp_ms/1000-first_source_stamp if first_source_stamp is not None else 0.))
                if stop.is_set() or (seconds is not None and elapsed>seconds):
                    termination='user_stop' if stop.is_set() else 'duration_limit'
                    break
                received = time.monotonic()
                counts['received'] += 1
                if first_input is None:
                    first_input = received-started
                    first_source_stamp = native.rgb_timestamp_ms/1000
                    source_clock_offset = (time.time()-first_source_stamp if abs(time.time()-first_source_stamp)>3600 else 0.)
                if isinstance(domains,dict):
                    original=domains.get('original_rgb_ms',native.rgb_timestamp_ms)
                    clock=domains.get('gyro_rgb_clock',native.clock)
                    depth_clock=domains.get('depth_clock',native.depth_clock)
                else:
                    original=native.rgb_timestamp_ms
                    clock=domains[0] if domains else native.clock
                    depth_clock=domains[1] if domains else native.depth_clock
                reason=None
                if not all(math.isfinite(s) for s in (original,native.rgb_timestamp_ms,native.depth_timestamp_ms)):reason='nonfinite_timestamp'
                elif clock!=depth_clock or clock.endswith('.unknown'):reason='clock_mismatch'
                elif abs(native.rgb_timestamp_ms-native.depth_timestamp_ms)>40:reason='pair_delta'
                elif last_rgb_id is not None and (int(native.frame_id)<=last_rgb_id or original<=last_time):reason='stale_or_repeated_rgb'
                provenance.write(json.dumps({'frame':int(native.frame_id),'rgb_sdk':native.rgb_frame_id,'depth_sdk':native.depth_frame_id,
                    'original_rgb_ms':original if math.isfinite(original) else None,
                    'depth_delta_ms':native.depth_timestamp_ms-native.rgb_timestamp_ms if math.isfinite(native.depth_timestamp_ms-native.rgb_timestamp_ms) else None,
                    'rgb_clock':clock,'depth_clock':depth_clock,'reject':reason},allow_nan=False,separators=(',',':'))+'\n')
                if reason:
                    counts['invalid_pair'] += 1
                    counts['reject_'+reason]+=1
                    continue
                last_rgb_id=int(native.frame_id);last_time=original
                if int(native.frame_id)==0:
                    counts['initializing']+=1
                    continue
                if len(packet)==3:
                    observation,prep_ms,completed=packet[2]
                    color,depth,intrinsics=observation
                    handoff_ms=(received-completed)*1000
                else:
                    color,depth,intrinsics=registered_frame(native,width,projection)
                    prep_ms=(time.monotonic()-received)*1000
                    handoff_ms=0.
                if 'input_rgb_px' not in state:
                    state.update(input_rgb_px=list(native.rgb.shape[1::-1]),input_depth_px=list(native.depth.shape[1::-1]),
                                 tracking_rgb_px=list(color.shape[1::-1]),target_hz=target_hz or None)
                if backend is None:
                    backend,backend_log=start_backend(intrinsics)
                if not (output/'source-calibration.json').exists():
                    (output/'source-calibration.json').write_text(json.dumps(native.calibration))
                stamp = native.rgb_timestamp_ms/1000
                rotation=None
                sensor_ms=domains.get('original_rgb_ms',native.rgb_timestamp_ms) if isinstance(domains,dict) else native.rgb_timestamp_ms
                reason='未录同步陀螺仪'
                if gyro is not None:
                    if isinstance(gyro,GyroRecorder):gyro.profile['rgb_clock']=clock
                    rotation,reason=gyro.between(last_good_ms,sensor_ms,clock)
                use_gyro=gyro_protocol and agreement.approve(rotation)
                header = struct.pack('<4I3d',0x4759524f if use_gyro else 0x45594553,color.shape[1],color.shape[0],
                                     int(native.frame_id),stamp,stamp+source_clock_offset,received)
                backend.stdin.write(header)
                if use_gyro:
                    backend.stdin.write(struct.pack('<10d',last_good_stamp,*rotation.ravel()))
                backend.stdin.write(color.tobytes())
                backend.stdin.write(depth.tobytes())
                backend.stdin.flush()
                while True:
                    line = backend.stdout.readline()
                    if not line:
                        raise RuntimeError('连续定位进程提前退出，请查看 backend.log')
                    try:
                        result = json.loads(line)
                        if result.get('frame')==int(native.frame_id):
                            break
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        backend_log.write(line)
                result.update(source_stamp_s=stamp, capture_wall_s=stamp+source_clock_offset,
                              ready_age_ms=(result['ready_wall_s']-stamp-source_clock_offset)*1000,
                              preparation_ms=prep_ms,preparation_handoff_wait_ms=handoff_ms,
                              processing_wall_ms=(time.monotonic()-received)*1000)
                if isinstance(domains,dict):
                    result['input_metadata']=domains
                elif domains:
                    result['input_clock_domains']=domains
                if gyro_requested:
                    current=np.asarray(result['pose']).reshape(4,4) if result['tracking'] else None
                    used=bool(result.get('gyro_prior_used',False))
                    error=agreement.observe(rotation,last_good_pose,current,result,used)
                    result['gyro']={'source_ms':sensor_ms,'clock':clock,'interval_begin_ms':last_good_ms,
                                    'status':reason,'angle_deg':rotation_error_deg(rotation) if rotation is not None else None,
                                    'visual_difference_deg':error,'agreement_count':len(agreement.votes),'used':used}
                    if used:counts['gyro_assisted']+=1
                    if result.get('relocalized'):agreement.votes.clear()
                    if current is not None:last_good_ms,last_good_stamp,last_good_pose=sensor_ms,stamp,current
                counts['processed'] += 1
                kind='initializing' if result.get('initializing') else 'tracking' if result['tracking'] else 'lost'
                counts[kind] += 1
                if result.get('relocalized'):
                    counts['relocalized']+=1
                rows.append(result)
                if return_view:
                    try:return_view.observe(result,color,depth)
                    except OSError:
                        counts['return_reference_write_errors']+=1;return_view=None
                log.write(json.dumps(result)+'\n')
                if time.monotonic()-last_image>.2:
                    cv2.imwrite(str(output/'camera.partial.jpg'),color,[cv2.IMWRITE_JPEG_QUALITY,82])
                    (output/'camera.partial.jpg').replace(output/'camera.jpg')
                    last_image=time.monotonic()
                if first_model is None and (output/'graph.json').exists():
                    first_model=time.monotonic()-started
                state.update(frames=counts['processed'], tracked=counts['tracking'],lost=counts['lost'],
                             recoveries=counts['relocalized'],
                             frame=int(native.frame_id), tracking=result['tracking'],
                             ready_age_ms=result['ready_age_ms'], track_ms=result['track_ms'],
                             message='连续定位与建图中' if result['tracking'] else '定位丢失，地图暂停更新，请缓慢转回已扫区域')
                if result.get('initializing'):
                    state['message']='等待初始纹理，请对准门框、桌椅或柜子'
                atomic_json(output/'progress.json',state)
    except Exception as error:
        termination='error'
        state.update(phase='error', message=str(error))
        raise
    finally:
        if return_view:
            try:return_view.close()
            except OSError:counts['return_reference_write_errors']+=1
        if source is not None:
            try:
                source.close()
            except Exception as error:
                state.update(phase='error',message='输入未正常关闭 '+str(error))
        if backend is not None:
            try:
                backend.stdin.close()
            except BrokenPipeError:
                pass
            try:
                backend.wait(timeout=40)
            except subprocess.TimeoutExpired:
                backend.kill()
                backend.wait()
                state.update(phase='error',message='建图进程保存超时')
            if backend.returncode:
                state.update(phase='error',message='建图进程未完整保存，请查看 backend.log')
            backend.stdout.close()
        if backend_log:
            backend_log.close()
        if state['phase']!='error':
            message=('本段已结束并保存，可自由旋转查看' if state.get('tracking') else '本段已保存，末尾仍有未定位画面')
            state.update(phase='finished',message=message)
        atomic_json(output/'progress.json',state)
        def percentiles(key):
            return np.percentile([row[key] for row in rows],[50,95,100]).tolist() if rows else []
        valid = [row['source_stamp_s'] for row in rows if row['tracking']]
        source_bounds = None
        paced_log = output/'paced-input.jsonl'
        scheduled = [json.loads(line) for line in paced_log.read_text().splitlines()] if paced_log.is_file() else []
        if scheduled:
            stamps = {str(row['frame']):row['original_ms']/1000 for row in scheduled}
            valid_original = [stamps[str(row['frame'])] for row in rows if row['tracking']]
            first_stamp, last_stamp = scheduled[0]['original_ms']/1000, scheduled[-1]['original_ms']/1000
            bounds = [first_stamp]+valid_original+[last_stamp]
            source_bounds = dict(source_frames=len(scheduled),
                first_original_ms=first_stamp*1000,last_original_ms=last_stamp*1000,
                valid_source_fraction=len(valid_original)/len(scheduled),
                first_untracked_s=(valid_original[0]-first_stamp) if valid_original else last_stamp-first_stamp,
                last_untracked_s=(last_stamp-valid_original[-1]) if valid_original else last_stamp-first_stamp,
                max_gap_including_ends_s=max(b-a for a,b in zip(bounds,bounds[1:])))
        graph = json.loads((output/'graph.json').read_text()) if (output/'graph.json').exists() else None
        if not graph and state['phase']=='finished':
            if not counts['processed']:state.update(phase='error',message='没有可处理的彩深帧，请查看本次输入记录')
            else:state['message']='本次记录已结束，未建立可核验的三维地图'
            atomic_json(output/'progress.json',state)
        if graph and graph.get('cloud') and (output/graph['cloud']).is_file():
            import shutil
            shutil.copyfile(output/graph['cloud'],output/'final.ply')
        elif graph:
            state.update(phase='error',message='最终点云未完整保存，已保留局部观察与原始录像')
            atomic_json(output/'progress.json',state)
        summary = dict(mode=mode, counts=counts, elapsed_s=time.monotonic()-started,
                       first_input_s=first_input, first_model_s=first_model,
                       tracking_ms_p50_p95_max=percentiles('track_ms'),
                       preparation_ms_p50_p95_max=percentiles('preparation_ms'),
                       ready_age_ms_p50_p95_max=percentiles('ready_age_ms'),
                       max_gap_between_valid_s=max((b-a for a,b in zip(valid,valid[1:])),default=None),
                       graph=graph, source_capture=str(capture) if mode!='live' else None,
                       source_bounds=source_bounds,
                       camera_calls=int(mode=='live'), phase=state['phase'],termination=termination)
        summary['clock_offset_s']=source_clock_offset
        archived=output if mode=='live' else capture
        if archived and (archived/'room_rgbd.db3').is_file():
            try:summary['archive_audit']=archive_audit(archived,rows)
            except Exception as error:summary['archive_audit']={'state':'unverified','reason':str(error)}
        atomic_json(output/'summary.json',summary)
        print(json.dumps({key:value for key,value in summary.items() if key!='graph'},ensure_ascii=False),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['paced_replay','shared_replay','replay','ordered_replay','live'])
    parser.add_argument('output',type=Path)
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--seconds',type=int,default=200)
    parser.add_argument('--width',type=int)
    parser.add_argument('--parameters',type=Path)
    parser.add_argument('--replay-cache',type=Path)
    parser.add_argument('--binary',type=Path)
    options=parser.parse_args()
    run_scan(options.mode,options.output,options.capture,options.seconds,options.width,parameters=options.parameters,replay_cache=options.replay_cache,binary=options.binary)

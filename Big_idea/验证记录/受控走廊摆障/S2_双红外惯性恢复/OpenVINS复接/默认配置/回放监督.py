"""Orin 上对 B2 做一次旧档原到达时序复验。仅持久保存白名单数值。"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

D=Path('/home/mylin/Desktop/Eyes')
PRIVATE=D/'corridor/ir_imu_three_20261215'
RUNTIME=Path('/home/mylin/Desktop/A_Eyes_Online/motion')
HOME=D/'online_realtime/motion_estimation'
RAW=HOME/'field_batches/20261128_111411_029fbccc/B_7be29ec9/raw'
ENGINE=HOME/'vendor/engine'
BINARY=RUNTIME/'vio_replay'
CFG=RAW/'live/config/estimator_config.yaml'
PIN='66fa04f33b1b414f7a236068771ceaaec8de306093b334d8253a16aa95adfb2f'
PINS={'vio_replay':'89b6d85b5d82acbcd9ebaf249dceaf411c82e4c70c86f4b10d8afa4cd3dc1249',
      'replay_arrivals.py':'931b8ca006306150e139b573c9ae852b5645d9aad1be8181a7f049a6431f90fa',
      'prepare.py':'74929da830a0e2fbdbc61ae0a96033c48feeea3a1a7d3f63647178134010df70',
      'live.py':'2a16cade3b6d2ff24723f395b2e2bf290e758c17e0ecb8a4bd760470b827129e',
      'device_config.py':'096c7f7b499c0a2c83cb172e5915e6125e6277366ce7f5bad65e5b366cd02eab'}
CPINS={'estimator_config.yaml':'43acf2f216b270b2d96624df5f59f6f8b573212bbd1fbe10e782e9e95e0a4670',
       'kalibr_imu_chain.yaml':'35e3a3b55985c5ec33642f5d98cb8c62b0f5f54c121c72bc5af6de2301a4bf66',
       'kalibr_imucam_chain.yaml':'cdbb932b3c6e953b05d62293884e59687d6113714573de17de0cba5be92c368c'}
DIRECTIONS=('sensor_ns','segment','reason','origin_ns','gap_count','leading_untracked','direction_xy',
            'azimuth_deg','observed_path_m','straight_from_start_m','straight_source','incomplete',
            'output_host_ns','latency_ms','pose_status','validity_deadline_host_ns')


def require(ok,why):
    if not ok:raise RuntimeError(why)


def digest(path):
    with path.open('rb') as f:
        return __import__('hashlib').file_digest(f,'sha256').hexdigest()


def save(path,obj):
    with path.open('x',encoding='utf8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def load(path):
    return json.loads(path.read_bytes())


def preflight():
    require(os.getuid()==2002 and (Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        =='52bb4736-c530-4dd8-aa7e-7c5b1e2a417b'),'host_or_boot')
    done=load(PRIVATE/'sequence_result.json')
    require(len(done)==3 and all(p['pass_round'] and p['recovery'] for p in done),'physical_rounds_pending')
    require(all(digest(RUNTIME/n)==v for n,v in PINS.items()),'existing_replay_fingerprint')
    require(all(digest(CFG.parent/n)==v for n,v in CPINS.items()),'saved_config_fingerprint')
    mp=RAW.parent/'raw_sha256.json'
    require(digest(mp)==PIN and RAW.resolve()==RAW,'development_manifest')
    manifest=load(mp)
    cap=load(RAW/'capture.json')
    require(cap['completed'] is True,'capture_incomplete')
    calibration=load(RAW/'calibration.json')
    require(calibration['serial']=='045322072127' and calibration['fps']==15
            and calibration['gyro_hz']==200 and calibration['accel_hz']==250,'calibration_identity')
    idx={}
    guards={}
    image_count=0
    earliest=[]
    for key in ('cam0','cam1','gyro','accel'):
        rel=key+'.csv'
        require(digest(RAW/rel)==manifest[rel],'archive_index_hash')
        channel={}
        with (RAW/rel).open() as fh:
            for r in csv.DictReader(fh):
                stamp=int(r['sensor_ns'])
                require(stamp>0 and stamp not in channel and r['domain']=='Global Time','archive_timeline')
                channel[stamp]=(int(r['host_ns']),int(r['wall_ns']),int(r['frame']))
                if key in ('cam0','cam1'):
                    image=RAW/key/r['file']
                    require(image.is_file() and image.parent==RAW/key and image.resolve()==image,'image_path')
                    require(digest(image)==manifest[key+'/'+r['file']],'original_image_mismatch')
                    image_count+=1
        stamps=list(channel)
        require(len(stamps)>1 and all(a<b for a,b in zip(stamps,stamps[1:])),'archive_order')
        guards[key]=dict(count=len(stamps),first_stamp=stamps[0],last_stamp=stamps[-1],
                          index_sha256=manifest[rel])
        if key in ('cam0','cam1'):idx[key]=channel
        earliest.append(min(v[0] for v in channel.values()))
    require(digest(RAW/'calibration.json')==manifest['calibration.json'],'original_calibration')
    require(len(idx['cam0'])==len(idx['cam1'])==858 and idx['cam0'].keys()==idx['cam1'].keys()
            and image_count==1716,'expected_stereo')
    first=min(earliest)
    links=subprocess.check_output(['/usr/bin/ldd',str(BINARY)],text=True,timeout=6)
    require('not found' not in links,'binary_dependencies')
    return idx,dict(channels=guards,manifest_hash=PIN,verified_images=image_count,
                    calibration_hash=manifest['calibration.json'],first_input_host_ns=first,
                    numeric_binary=BIN_ID,config=CPINS,raw=str(RAW),executable_binaries=PINS,
                    travel_sha=digest(RUNTIME/'travel.py'),heading_sha=digest(RUNTIME/'wearer_heading.py'),
                    runtime_links=[line.strip() for line in links.splitlines() if any(k in line for k in
                        ('opencv','ceres','ov_msckf','ov_core','ov_init','not found'))])


def generated(folder):
    source=load(folder/'source.json')
    yes=dict(serial='045322072127',factory_intrinsics_extrinsics=True,time_offset_initial_s=.0075,
             online_time_offset_calibration=False)
    require(all(source[k]==v for k,v in yes.items()),'not_measured_D435i_default')
    lines=(folder/'estimator_config.yaml').read_text().splitlines()
    names=('use_stereo','max_cameras','calib_cam_timeoffset','wearer_metric_bootstrap',
           'wearer_verified_restart','num_opencv_threads')
    settings={name:next(line.split(':',1)[1].strip() for line in lines
                        if line.startswith(name+':')) for name in names}
    require(settings['calib_cam_timeoffset']=='false' and settings['wearer_verified_restart']=='1'
       and settings['use_stereo']=='true' and settings['max_cameras']=='2','unexpected_default_switch')
    cams=(folder/'kalibr_imucam_chain.yaml').read_text().splitlines()
    times=[float(line.split(':',1)[1].strip()) for line in cams if line.strip().startswith('timeshift_cam_imu:')]
    require(times==[.0075,.0075],'unexpected_camera_shift')
    files={n:digest(folder/n) for n in (*CPINS,'source.json')}
    return dict(source=source,settings=settings,clock_offsets_s=times,files=files)

def child(output):
    sys.path.insert(0,str(RUNTIME))
    import replay_arrivals as original
    require(Path(original.__file__).resolve()==RUNTIME/'replay_arrivals.py','original_entry')
    out=original.replay(RAW,output,ENGINE,BINARY)
    print(json.dumps(dict(published=len(out),timing='recorded_arrivals_current_default')))


def nullable_number(v):
    try:f=float(v)
    except (ValueError,TypeError):return None
    return f if math.isfinite(f) else None


def export(stage,target,idx,record):
    live=stage/'live'
    motion={}
    with (live/'poses.csv').open() as f:
        for r in csv.DictReader(f):
            key=int(r['sensor_ns'])
            require(key not in motion and key in idx['cam0'],'pose_original_identity')
            motion[key]=r
    times=Counter()
    count=0
    directions=0
    first_track=last_track=None
    delays=[]
    last_time=-1
    with (target/'逐帧位姿与方向.jsonl').open('x',encoding='utf8') as out:
        for line in (live/'travel.jsonl').open():
            x=json.loads(line)
            ns=x['sensor_ns']
            require(ns>last_time and ns in motion,'publish_original_identity')
            last_time=ns
            row=motion[ns]
            target_row={k:x.get(k) for k in DIRECTIONS}
            require(target_row['pose_status']==row['status'],'pose_publish_status')
            target_row['epoch']=int(row['epoch'])
            target_row['localized']=row['status']=='tracked'
            target_row['direction_available']=x['direction_xy'] is not None
            target_row['original_left_frame']=idx['cam0'][ns][2]
            target_row['original_right_frame']=idx['cam1'][ns][2]
            target_row['original_left_host_ns']=idx['cam0'][ns][0]
            target_row['original_right_host_ns']=idx['cam1'][ns][0]
            target_row['replayed_observed_host_ns']=(x['validity_deadline_host_ns']-300_000_000
                    if x['validity_deadline_host_ns'] is not None else None)
            fields=('px','py','pz','qx','qy','qz','qw')
            target_row['pose']={k:nullable_number(row[k]) for k in fields} if target_row['localized'] else None
            target_row['output_mode']='archived_B2_replayed_on_Orin'
            target_row['movement_permission']=False
            print(json.dumps(target_row,allow_nan=False,ensure_ascii=False,separators=(',',':')),file=out)
            count+=1
            times[row['status']]+=1
            if target_row['direction_available']:directions+=1
            if x['latency_ms'] is not None:delays.append(x['latency_ms'])
            if target_row['localized']:
                first_track=first_track or ns
                last_track=ns
    require(count==len(motion) and count>0,'pose_output_incomplete')
    proof=load(live/'run.json')
    config=generated(live/'config')
    require(config==record['default_preflight'],'runtime_generated_configuration_changed')
    require(proof['settings_sha256']==config['files']['estimator_config.yaml'] and proof['estimator_sha256']==BIN_ID and
            proof['timing_source']=='recorded_arrivals','runtime_provenance')
    delays.sort()
    record.update(reason='published',pose_count=len(motion),published=count,states=times,
        directional=directions,first_tracked_ns=first_track,last_tracked_ns=last_track,
        delay_p95_ms=delays[max(0,math.ceil(len(delays)*.95)-1)] if delays else None,
        fields=DIRECTIONS,provenance=proof,output_sha256=digest(target/'逐帧位姿与方向.jsonl'))
    return record


BIN_ID=PINS['vio_replay']


def run(target):
    require(target.resolve()==target and target.is_relative_to(PRIVATE) and not target.exists(),'private_output')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    target.mkdir(mode=0o700)
    data=dict(scope='archived_B2_Orin_paced_replay',config_mode='current_device_config_make_default',
              hardware_started=False)
    start=time.monotonic_ns()
    code=1
    try:
        idx,proof=preflight()
        data.update(input=proof)
        save(target/'input_proof.json',proof)
        with tempfile.TemporaryDirectory(prefix='ai_eyes_b2_',dir='/dev/shm') as temp:
            stage=Path(temp)/'derived'
            sys.path.insert(0,str(RUNTIME))
            from device_config import make
            template=ENGINE/'config/rs_d455'
            expected={'estimator_config.yaml':'7129287034f1dc4b870c2a76dff885a9ff4eddc08206b7b6be418552f4eaaca2',
                      'kalibr_imu_chain.yaml':'7a854b3d353667d57d3804d1b8915550a75dd8dc22216f608d6f3ce34afc0560'}
            require(all(digest(template/n)==v for n,v in expected.items()),'template_fingerprint')
            make(load(RAW/'calibration.json'),Path(temp)/'preflight_default',ENGINE)
            data['default_preflight']=generated(Path(temp)/'preflight_default')
            data['template_hashes']=expected
            save(target/'默认配置指纹.json',data['default_preflight'])
            p=subprocess.Popen([sys.executable,'-I','-B',str(Path(__file__).resolve()),'--derived',str(stage)],
                cwd=temp,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True,
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
            data['started_ns']=time.monotonic_ns()
            try:
                out,err=p.communicate(timeout=165)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM)
                try:out,err=p.communicate(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    out,err=p.communicate(timeout=4)
                data['timeout']=True
            data.update(child_elapsed_s=(time.monotonic_ns()-data['started_ns'])/1e9,
                returncode=p.returncode,stderr_tail=err[-1800:],runner_stdout=out[-800:])
            if p.returncode==0:
                export(stage,target,idx,data)
                code=0
            else:
                log=stage/'live/estimator.log'
                data['log_diagnostics']=[l.strip()[:200] for l in log.read_text(errors='replace').splitlines()
                    if any(t in l.lower() for t in ('error','failed','cannot','not found'))][-16:] if log.is_file() else []
            data['process_group']=p.pid
        data['derived_removed']=not stage.exists()
    except Exception as exc:
        data['failure']=type(exc).__name__+': '+str(exc)[:450]
    finally:
        data['elapsed_s']=(time.monotonic_ns()-start)/1e9
        save(target/'回放摘要.json',data)
    print(json.dumps({k:v for k,v in data.items() if k not in ('input','fields')},allow_nan=False))
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--output',type=Path)
    g.add_argument('--derived',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.derived:child(a.derived)
    else:sys.exit(run(a.output))

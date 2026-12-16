"""一条命令重建已经保存的RGB-D录像；不启动摄像头。"""
from pathlib import Path
import argparse,subprocess,json,time,sys,re,urllib.request,gzip,hashlib,shutil,os
HERE=Path(__file__).resolve().parent
PYTHON=HERE/'.venv-reconstruction/Scripts/python.exe';BIN=HERE/'vendor/rtabmap/portable/bin';VIEW=HERE/'connected_view'
CURRENT_OUTPUT=None

def run(command,log_path,timeout=1800):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open('wb') as log:
        environment=dict(os.environ)
        if Path(str(command[0])).name.startswith('rtabmap-'):
            environment.update(OPENCV_FOR_THREADS_NUM='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([str(x) for x in command],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout,env=environment,
            **({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))

def latest_capture():
    try:
        with urllib.request.urlopen('http://127.0.0.1:34726/room_1794393062230/state',timeout=5) as response:state=json.load(response)
    except OSError:
        local_records=[p for p in (HERE/'captures').glob('room_*/room_rgbd.db3') if (p.parent/'calibration.json').is_file()]
        if not local_records:raise ValueError('采集服务未启动，电脑也没有完整原录像；请启动原采集页或用--capture指定已下载目录')
        existing=max(local_records,key=lambda p:p.stat().st_mtime).parent
        print('采集服务未启动：使用电脑已有的完整录像 '+existing.name+'；未确认它是盒子最新一轮。',flush=True)
        return existing
    if state['phase']=='running':raise ValueError('请先在采集页结束并保存，本程序只读取已保存录像')
    name=state['folder']
    if not re.fullmatch(r'[A-Za-z0-9_-]+',name):raise ValueError('采集编号无效')
    local=HERE/'captures'/name;local.mkdir(parents=True,exist_ok=True)
    if (local/'room_rgbd.db3').exists() and (local/'calibration.json').exists():return local
    remote='/home/mylin/Desktop/Eyes/classroom_scan/results/'+name
    remote_bytes=int(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=5','ai-eyes','stat -c%s '+remote+'/room_rgbd.db3'],text=True).strip())
    # 压缩副本与解压原片会短暂并存，按压缩无收益的上限留空间。
    if shutil.disk_usage(HERE).free<remote_bytes*2+2*1024**3:
        raise ValueError('复制这段完整录像的磁盘空间不足：需要原片、传输副本和重建空间；原盒端数据保持不动')
    subprocess.run(['scp','-o','BatchMode=yes','ai-eyes:'+remote+'/calibration.json',str(local/'calibration.json')],check=True)
    archive=local/'room_rgbd.db3.gz.partial';print('正在复制完整录像；原始视频体积较大，此项不是只取关键帧。',flush=True)
    with archive.open('wb') as data,(local/'transfer.log').open('wb') as log:
        subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=5','ai-eyes','gzip -1 -c '+remote+'/room_rgbd.db3'],stdout=data,stderr=log,check=True)
    partial=local/'room_rgbd.db3.partial';digest=hashlib.sha256();total=0
    with gzip.open(archive,'rb') as source,partial.open('wb') as target:
        while True:
            block=source.read(8388608)
            if not block:break
            target.write(block);digest.update(block);total+=len(block)
    partial.replace(local/'room_rgbd.db3');archive.replace(local/'room_rgbd.db3.gz')
    (local/'recording-copy.json').write_text(json.dumps(dict(bytes=total,sha256=digest.hexdigest(),source=remote),indent=2))
    return local

def main(args):
    global CURRENT_OUTPUT
    if not PYTHON.exists() or not (BIN/'rtabmap-reprocess.exe').exists():raise ValueError('连续重建环境或RTAB-Map未安装，请先查看连续重建说明')
    if shutil.disk_usage(HERE).free<2*1024**3:raise ValueError('E盘可用空间不足2GiB，请先释放空间；不启动重建，避免数据库写入中断')
    capture=args.capture.resolve() if args.capture else latest_capture();tag=capture.name+'_'+time.strftime('%Y%m%d_%H%M%S');work=args.output or HERE/'connected_results'/tag
    work=work.resolve();work.mkdir(parents=True,exist_ok=False);CURRENT_OUTPUT=work;start=time.monotonic();stages=[]
    def stage(name,command):
        print(name,flush=True);tick=time.monotonic();(work/'status.json').write_text(json.dumps(dict(phase=name,capture=capture.name,started=start),ensure_ascii=False))
        run(command,work/'logs'/(str(len(stages))+'.log'));stages.append(dict(phase=name,seconds=time.monotonic()-tick))
    dataset=args.registered.resolve() if args.registered else work/'dataset'
    if args.registered:
        existing=json.loads((dataset/'metadata.json').read_text())
        if Path(existing['source']).resolve()!=capture:raise ValueError('预注册输入不是这次采集，拒绝混用')
        if not (dataset/'input.db').is_file():raise ValueError('预注册输入缺少已核输入数据库')
        print('复用同一原片的已注册输入；重新运行定位、优化与融合。',flush=True)
    else:stage('1/7 读取完整彩深并注册',[PYTHON,HERE/'export_connected_dataset.py',capture,dataset])
    metadata=json.loads((dataset/'metadata.json').read_text());source_frames=metadata['frames']
    if not args.registered:stage('2/7 建立文件回放输入',[BIN/'rtabmap-dataRecorder.exe','-hide',dataset/'record.ini',dataset/'input.db'])
    mapping=work/'map.db'
    stage('3/7 连续定位、回环与统一建图',[BIN/'rtabmap-reprocess.exe','-odom','-default','--Rtabmap/DetectionRate','3','--Rtabmap/CreateIntermediateNodes','true',
        '--RGBD/LinearUpdate','0','--RGBD/AngularUpdate','0','--Odom/ResetCountdown','0','--Vis/MaxFeatures','2000','--Kp/MaxFeatures','2000',
        '--Vis/CorNNType','3','--Kp/NNStrategy','1','--Kp/Parallelized','false','--OdomF2M/MaxSize','5000',dataset/'input.db',mapping])
    optimized=work/'optimized.db';shutil.copyfile(mapping,optimized)
    stage('4/7 优化多视角位置',[BIN/'rtabmap-globalBundleAdjustment.exe','--Optimizer/Iterations','30','--Optimizer/Robust','true',optimized])
    export=work/'export';export.mkdir()
    stage('5/7 导出同坐标点云与光学机位',[BIN/'rtabmap-export.exe','--cloud','--poses_camera','--poses_format','11','--opt','2','--voxel','.025','--decimation','2','--max_range','6','--output_dir',export,'--output','scene',optimized])
    poses=export/'scene_camera_poses.txt';surface=work/'surface'
    import numpy as np
    pose_rows=np.loadtxt(poses)
    if np.atleast_2d(pose_rows).shape[0]<source_frames*.95:
        raise ValueError('可靠机位覆盖不足95%，保留原片与日志，拒绝发布为完整场景；需检查失跟位置或补扫')
    stage('6/7 融合表面并检查未融合帧',[PYTHON,HERE/'fuse_connected_tsdf.py',capture,dataset,poses,surface])
    validation=json.loads((surface/'validation.json').read_text())
    if validation['vertices']==0 or validation['held_out_frames']<12 or validation['median_held_out_coverage']<.7 or validation['summary']['depth_mae_m']>.5:
        raise ValueError('融合为空或保留帧覆盖不足，结果只保留诊断，不发布')
    destination=VIEW/'data'/tag
    stage('7/7 发布可旋转三维结果',[PYTHON,HERE/'publish_connected.py',surface/'surface-cloud.ply',poses,optimized,destination,
        '--title','连续重建 '+capture.name,'--source-frames',str(source_frames),'--mesh',surface/'surface.ply'])
    (VIEW/'data'/tag).mkdir(parents=True,exist_ok=True)
    gaussian=destination/'gaussian';run([PYTHON,HERE/'make_surface_gaussian.py',surface/'surface-cloud.ply',poses,gaussian],work/'logs/gaussian.log')
    model=json.loads((destination/'model.json').read_text());model['gaussian_link']='gaussian.html?model=data/'+tag+'/gaussian';(destination/'model.json').write_text(json.dumps(model,ensure_ascii=False,indent=2),encoding='utf8')
    entries=json.loads((VIEW/'models.json').read_text(encoding='utf-8-sig')) if (VIEW/'models.json').exists() else []
    entries.insert(0,dict(id='data/'+tag,title='新重建 '+capture.name));temporary=VIEW/'models.json.tmp';temporary.write_text(json.dumps(entries,ensure_ascii=False),encoding='utf8');temporary.replace(VIEW/'models.json')
    result=dict(capture=str(capture),work=str(work),source_frames=source_frames,mapped_frames=len(pose_rows),validation=validation['summary'],seconds=time.monotonic()-start,stages=stages,camera_calls=0,
        viewer='http://127.0.0.1:34740/?model=data/'+tag,scope='真实已存录像离线重建；不是新相机实时验收。连接与几何质量见surface/validation.json')
    (work/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(work/'status.json').write_text(json.dumps(dict(phase='完成',**result),ensure_ascii=False));print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--capture',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--registered',type=Path);args=parser.parse_args()
    try:main(args)
    except Exception as error:
        if CURRENT_OUTPUT:(CURRENT_OUTPUT/'status.json').write_text(json.dumps(dict(phase='失败，未发布完整成品',error=str(error)),ensure_ascii=False),encoding='utf8')
        print('连续重建未完成：'+str(error),file=sys.stderr,flush=True);raise

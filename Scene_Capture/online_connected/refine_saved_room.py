"""电脑精修一次已结束的教室扫描，保留原片校验、每个阶段的耗时和可恢复进度。"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

import cv2
import numpy as np


HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
REMOTE='/home/mylin/Desktop/Eyes/classroom_scan'
TRANSFER=REMOTE+'/app/wearable_routes_preview/pc_archive_exchange.py'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf8'))


def write(path,data):
    tmp=path.with_name('.'+uuid.uuid4().hex+'.partial')
    try:tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)


def remember_local(source,folder):
    index=PROJECT/'captures/refined-index';index.mkdir(parents=True,exist_ok=True)
    info=read(folder/'route_review/gaussian/model.json')
    if info.get('parent_capture')!=source or info['sha256']!=sha(folder/'route_review/gaussian/scene.ply'):
        raise ValueError('电脑成品来源或校验不符')
    write(index/(source+'.json'),dict(original=source,id=folder.name,directory=str(folder.resolve()),gaussian_sha=info['sha256']))


def reuse(saved,args):
    folder=args.output_root.resolve()/saved['id'];entry=PROJECT/'captures/refined-index'/(saved['original']+'.json')
    if entry.is_file():
        cached=read(entry)
        if cached['id']==saved['id'] and Path(cached['directory']).is_dir():folder=Path(cached['directory'])
    if not folder.exists():
        item=remote(['get-result',saved['id']]);folder.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.model-') as tmp:
            stage=Path(tmp);packed=stage/'result.tar'
            subprocess.run(['scp','ai-eyes:'+item['path'],str(packed)],check=True)
            if sha(packed)!=item['sha256']:raise ValueError('已存模型下载校验不符')
            with tarfile.open(packed) as t:
                if any(m.name.split('/')[0]!=saved['id'] or not (m.isfile() or m.isdir()) for m in t):raise ValueError('模型包包含异常路径')
                t.extractall(stage,filter='data')
            (stage/saved['id']).rename(folder)
    info=read(folder/'route_review/gaussian/model.json')
    if info['sha256']!=saved['gaussian_sha']:raise ValueError('电脑同名模型与盒端版本不一致，请查看已有结果目录')
    snapshot=folder/'route_review/annotations.json'
    old=read(snapshot) if snapshot.is_file() else {}
    if old.get('revision',0)<saved.get('notes_revision',0):
        current=remote(['notes',saved['id']])
        if current['map_version']!=saved['map_version']:raise ValueError('盒端标注的地图版本发生变化')
        write(snapshot,current)
    remember_local(saved['original'],folder);print(json.dumps({'reused':True,'directory':str(folder),**saved},ensure_ascii=False),flush=True)
    return dict(current='完成',reused=True,links=saved,local=str(folder))


def remote(args):
    command=shlex.join(['python3','-B',TRANSFER,*args])
    output=subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','ai-eyes',command],encoding='utf8')
    return json.loads(output.strip().splitlines()[-1])


@contextmanager
def local_lock(path):
    import msvcrt
    with path.open('a+b') as lock:
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:raise RuntimeError('电脑正处理同一份原片，请查看这次处理的进度') from e
        try:yield
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def check_metric_components(job,meta,path):
    model=read(job/'depth-graph/metric-poses.json')
    edges=[json.loads(s) for s in (job/'depth-graph/metric-edges.jsonl').read_text().splitlines()]
    counts={}
    for r in edges:
        for n in (r['a'],r['b']):counts[n]=max(counts.get(n,0),r['inliers'])
    permitted=set()
    for group in model['components']:
        alignment=group.get('alignment')
        if not alignment:continue
        checks=alignment['holdout_map_agreement'];ds=[v['position_m'] for v in checks];angles=[v['angle_deg'] for v in checks]
        if len(checks)>=2 and np.median(ds)<=.10 and np.percentile(ds,90)<=.20 and np.median(angles)<=5:
            permitted.update(group['frames'])
    verified={n:{'depth_supported':counts[int(n)]} for n,r in model['support'].items() if int(n) in permitted and r['cycle_edges']>=2}
    write(path,dict(map_version=meta['map_version'],geometry_verified=verified,
          method='同一片段至少两条经过闭环复核的双向实拍RGBD边；局部坐标与留出的原机位另行比对'))


def display_views(data,model,checks):
    meta=read(data/'views.json');m=read(model);eligible=set(map(int,read(checks)['geometry_verified']))
    rows=[r for r in meta['rows'] if r['frame'] in eligible];candidates=[]
    for row in rows[::max(1,len(rows)//140)]:
        g=cv2.imread(str(data/'images'/row['image']),cv2.IMREAD_GRAYSCALE);g=cv2.resize(g,(320,180))
        score=float(np.log1p(cv2.Laplacian(g,cv2.CV_32F).var())*np.mean((g>12)&(g<247)))
        T=np.asarray(m['poses'][str(row['frame'])]).reshape(4,4)
        candidates.append((row['frame'],score,T))
    if not candidates:raise ValueError('缺少可复查的实拍机位')
    selected=[max(candidates,key=lambda item:item[1])]
    while len(selected)<min(4,len(candidates)):
        def merit(c):
            diversity=min(np.linalg.norm(c[2][:3,3]-v[2][:3,3])+1.1*(1-np.dot(c[2][:3,2],v[2][:3,2])) for v in selected)
            return diversity*max(.01,c[1])
        candidate=max([c for c in candidates if c[0] not in {v[0] for v in selected}],key=merit)
        selected.append(candidate)
    return [item[0] for item in selected]


def build(args):
    print('读取盒端已结束的扫描和原片校验信息…',flush=True)
    if not args.compare and not args.force:
        saved=remote(['find']+(['--session',args.session] if args.session else []))
        if saved.get('found'):return reuse(saved,args)
    meta=remote(['export']+(['--session',args.session] if args.session else []))
    name=meta['source']
    if not re.fullmatch(r'\d{8}_\d{6}_live_[0-9a-f]{8}',name) or not re.fullmatch('[0-9a-f]{16}',meta['key']):
        raise ValueError('盒端原片编号无效')
    tag=f"-{args.steps}"+('-ab' if args.compare else '')
    job=args.work_root.resolve()/(meta['key'][:12]+tag);job.mkdir(parents=True,exist_ok=True)
    with local_lock(job/'job.lock'):
        return execute(args,meta,job)


def execute(args,origin,job):
    data=job/'data';progress=job/'progress.json'
    stages=read(progress) if progress.is_file() else {'source':origin['source'],'map_version':origin['map_version'],'completed':{}}
    name=origin['source']
    def stage(label,callback,ready):
        if label in stages['completed'] and ready():return
        print(label,flush=True);begin=time.monotonic();stages.update(current=label,error=None);write(progress,stages)
        try:
            callback()
            if not ready():raise RuntimeError(label+' 没有产生完整产物')
        except Exception as e:
            stages['error']=str(e);write(progress,stages);raise
        stages['completed'][label]=round(time.monotonic()-begin,2);write(progress,stages)
    def run(tag,*command):
        with (job/(tag+'.log')).open('wb') as log:
            completed=subprocess.run([str(c) for c in command],cwd=PROJECT.parent,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf-8'))
        if completed.returncode:raise RuntimeError(f'{tag} 失败，详见 {job/(tag+".log")}')
    def new_folder(dest,marker,callback):
        if (dest/marker).is_file():return
        if dest.resolve().parent!=job.resolve():raise ValueError('工作目录超出本次精修')
        if dest.exists():
            archived=job/(dest.name+'.incomplete-'+uuid.uuid4().hex[:8])
            if archived.resolve().parent!=job.resolve():raise ValueError('旧中间产物路径无效')
            dest.rename(archived)
        with tempfile.TemporaryDirectory(dir=job) as tmp:
            staged=Path(tmp)/dest.name;callback(staged)
            if not (staged/marker).is_file():raise RuntimeError('中间产物没有完整保存')
            staged.rename(dest)
    python=sys.executable
    def receive():
        package=job/'views.tar'
        if not package.is_file() or sha(package)!=origin['sha256']:
            tmp=job/'views.partial.tar';run('receive','scp','ai-eyes:'+origin['remote_archive'],tmp)
            if sha(tmp)!=origin['sha256']:raise ValueError('电脑收到的彩深原片校验不符')
            os.replace(tmp,package)
        if not data.is_dir():
            with tempfile.TemporaryDirectory(dir=job) as temp:
                with tarfile.open(package) as t:
                    if any(v.name.split('/')[0]!='data' or not (v.isfile() or v.isdir()) for v in t):raise ValueError('原片包结构无效')
                    t.extractall(temp,filter='data')
                (Path(temp)/'data').rename(data)
        if read(data/'views.json')['map_version']!=origin['map_version']:raise ValueError('原片版本校验失败')
    stage('读取并核验盒端原片',receive,lambda:(data/'views.json').is_file())
    sfm=job/'sfm';pc=HERE/'pc_global_reconstruction.py'
    stage('计算原生照片特征',lambda:run('features',python,'-B',pc,'features',data,sfm),lambda:(sfm/'pairs.txt').is_file())
    stage('匹配相邻和回看的视角',lambda:run('match',python,'-B',pc,'match',data,sfm),lambda:(sfm/'features.db').is_file())
    metric=sfm/'metric-extended/metric-poses.json';checks=job/'depth-check.json'
    try:
        stage('校正已有机位',lambda:run('seed',python,'-B',pc,'seed',data,sfm),lambda:(sfm/'metric-seed/metric-poses.json').is_file())
        stage('补建有重叠的真实画面',lambda:run('extend',python,'-B',pc,'extend',data,sfm),metric.is_file)
        stage('核验原始深度',lambda:run('depth-check',python,'-B',HERE/'check_sfm_depth.py',data,metric.parent,checks),checks.is_file)
        if len(read(checks)['geometry_verified'])<3:raise ValueError('原深度核验机位过少')
        stages['geometry']='视觉束调整与独立深度核验'
    except (RuntimeError,ValueError) as failure:
        stages['visual_model_issue']=str(failure);metric=job/'depth-graph/metric-poses.json';checks=job/'metric-edge-check.json'
        stage('双向彩深建图',lambda:run('depth-graph',python,'-B',HERE/'metric_pose_graph.py',data,sfm/'features.db',metric.parent),metric.is_file)
        stage('核验双向彩深机位',lambda:check_metric_components(job,origin,checks),checks.is_file)
        stages['geometry']='双向彩深闭环图'
    ready=job/'review-records'
    def completed_record():return sorted(ready.glob('*_pc_refined_*/summary.json')) if ready.is_dir() else []
    stage('生成独立网格和可标注原图',lambda:run('mesh',python,'-B',HERE/'make_refined_record.py',data,metric,checks,ready,
          '--box-source',origin['original_directory']),lambda:len(completed_record())==1)
    record=completed_record()[0].parent
    baseline=job/'baseline'
    if args.compare:
        baseinput=job/'original-input'
        stage('准备原机位外观对照',lambda:new_folder(baseinput,'origin.json',lambda target:run('baseline-input',python,'-B',HERE/'prepare_gaussian_views.py',data,target)),
              lambda:(baseinput/'origin.json').is_file())
        stage('训练原机位对照',lambda:new_folder(baseline,'result.json',lambda target:run('baseline-gs',python,'-B',PROJECT/'train_connected_gaussian.py',
             baseinput/'native',baseinput/'registered',baseinput/'poses.txt',data/'seed.ply',target,'--steps',str(args.steps))),lambda:(baseline/'result.json').is_file())
    gsinput=job/'gaussian-input';training=job/'gaussian'
    stage('选择精修实拍照片',lambda:new_folder(gsinput,'origin.json',lambda target:run('gs-input',python,'-B',HERE/'prepare_refined_views.py',data,metric,
          baseline/'fit'/('eval_'+str(args.steps)),target,'--limit','450')),lambda:(gsinput/'origin.json').is_file())
    stage('训练可自由观看的高斯',lambda:new_folder(training,'result.json',lambda target:run('gaussian',python,'-B',PROJECT/'train_connected_gaussian.py',
          gsinput/'native',gsinput/'registered',gsinput/'poses.txt',gsinput/'seed.ply',target,'--steps',str(args.steps))),
          lambda:(training/'result.json').is_file())
    gc=record/'route_review/gaussian'
    def pack_visual():
        views=display_views(data,metric,checks)
        flags=[token for i,n in enumerate(views) for token in ('--view',str(n),f'视角{i+1}')]
        run('package-gs',python,'-B',HERE/'package_gaussian_review.py',data,metric,training,gsinput/'seed.ply',record,
            '--origin',name,*flags)
    stage('绑定自由视角和实拍照片',pack_visual,lambda:(gc/'model.json').is_file())
    proposed=record/'route_review/object-candidates.json'
    detector=PROJECT.parent/'Moxing/perception_lab/.venv/Scripts/python.exe'
    if detector.is_file():
        try:stage('提出待人工复核的物品标签',lambda:run('object-suggestions',detector,'-X','utf8','-B',HERE/'propose_objects.py',record),proposed.is_file)
        except (RuntimeError,OSError) as e:stages['object_suggestion_issue']=str(e)
    audit=read(checks)
    if 'accepted' in audit:
        source_views=read(data/'views.json');first=source_views['first_original_s']
        targets=[r['frame'] for r in source_views['rows'] if r['pose'] is None and
                 any(a<=r['stamp_s']-first<=b for a,b in source_views['gaps'])]
        write(record/'route_review/anchors-in-parent.json',dict(session=name,map_version=origin['map_version'],
              target_ids=targets,accepted=audit['accepted']))
    output=args.output_root.resolve()/record.name
    def save():
        output.parent.mkdir(parents=True,exist_ok=True)
        if not output.is_dir():
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                staged=Path(tmp)/record.name;shutil.copytree(record,staged);staged.rename(output)
        if read(output/'route_review/gaussian/model.json')['sha256']!=sha(output/'route_review/gaussian/scene.ply'):
            raise ValueError('模型留存校验失败')
        witness=record/'route_review/anchors-in-parent.json'
        if witness.is_file():write(output/'route_review/anchors-in-parent.json',read(witness))
        if proposed.is_file():write(output/'route_review/object-candidates.json',read(proposed))
    stage('保存电脑成品',save,lambda:(output/'route_review/gaussian/model.json').is_file() and
          ('accepted' not in audit or (output/'route_review/anchors-in-parent.json').is_file()) and
          (not proposed.is_file() or (output/'route_review/object-candidates.json').is_file()))
    receipt=job/'published.json'
    def send():
        package=job/'result.tar'
        with tarfile.open(package,'w') as tar:tar.add(record,arcname=record.name)
        checksum=sha(package)
        run('upload','scp',package,'ai-eyes:'+REMOTE+'/results/pc_review_inputs/'+checksum+'.tar')
        write(receipt,remote(['publish',record.name,checksum]))
    stage('发布到独立复查页',send,lambda:receipt.is_file() and ('accepted' not in audit or 'original_review' in read(receipt))
          and (not proposed.is_file() or 'object_candidates' in read(receipt)))
    stages.update(current='完成',error=None,local=str(output),links=read(receipt));write(progress,stages)
    remember_local(name,output)
    print(json.dumps({'directory':str(output),'timings':stages['completed'],**stages['links']},ensure_ascii=False),flush=True)
    return stages


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--session');cli.add_argument('--compare',action='store_true')
    cli.add_argument('--steps',type=int,default=8000)
    cli.add_argument('--open-result',action='store_true')
    cli.add_argument('--force',action='store_true',help='即使盒端有已存结果，也进入当前电脑的精修作业')
    cli.add_argument('--work-root',type=Path,default=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'AI_Eyes/room_refinement')
    cli.add_argument('--output-root',type=Path,default=PROJECT/'captures')
    options=cli.parse_args()
    if options.session and not re.fullmatch(r'\d{8}_\d{6}_live_[0-9a-f]{8}',options.session):cli.error('采集编号无效')
    if options.steps<1:cli.error('训练步数需要是正整数')
    final=build(options)
    if options.open_result:
        subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(PROJECT/'open_wearable_review.ps1'),'-NoBrowser'],check=True)
        os.startfile(final['links']['gaussian'])

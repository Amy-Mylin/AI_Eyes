"""使用保存的原录像正、反各算一次。补出的路径单独留证，缺乏双向约束的帧保持未知。"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scan_session import HERE, atomic_json, registered_frame, write_calibration
from box_recorded_frames import recorded_frames


@dataclass
class Observation:
    number:int
    stamp:float
    rgb:np.ndarray
    depth:np.ndarray


def json_lines(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def inverse(pose):
    matrix=np.eye(4)
    matrix[:3,:3]=pose[:3,:3].T
    matrix[:3,3]=-matrix[:3,:3]@pose[:3,3]
    return matrix


def disagreement(a,b):
    return (float(np.linalg.norm(a[:3,3]-b[:3,3])),
            float(np.degrees(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude())))


def estimate_order(samples,directory,settings,binary,reverse):
    seq=list(reversed(samples)) if reverse else samples
    path=directory/('reverse' if reverse else 'forward');path.mkdir()
    estimates={}
    with (path/'backend.log').open('wb') as log,(path/'poses.jsonl').open('w') as trace:
        process=subprocess.Popen([str(binary),str(path),str(directory/'calibration.yaml'),str(settings)],
                                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                                 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2'))
        try:
            while True:
                line=process.stdout.readline()
                if not line:raise RuntimeError('离线局部定位器初始化失败')
                if line.startswith(b'{') and json.loads(line).get('ready'):break
            for i,sample in enumerate(seq,1):
                stamp=10000.+abs(sample.stamp-seq[0].stamp)
                height,width=sample.depth.shape
                process.stdin.write(struct.pack('<4I3d',0x45594553,width,height,i,stamp,time.time(),time.monotonic()))
                process.stdin.write(memoryview(sample.rgb).cast('B'));process.stdin.write(memoryview(sample.depth).cast('B'))
                process.stdin.flush()
                while True:
                    line=process.stdout.readline()
                    if not line:raise RuntimeError('离线局部定位器意外退出')
                    if line.startswith(b'{'):
                        row=json.loads(line)
                        if row.get('frame')==i:break
                evidence=dict(frame=sample.number,original_stamp_s=sample.stamp,pose=row['pose'],inliers=row['inliers'])
                trace.write(json.dumps(evidence,separators=(',',':'))+'\n')
                if row['tracking'] and row['inliers']>=30:
                    estimates[sample.number]=np.asarray(row['pose']).reshape(4,4)
        finally:
            try:process.stdin.close()
            except BrokenPipeError:pass
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            process.stdout.close()
        if process.returncode:raise RuntimeError('离线局部定位器保存失败')
    return estimates


def align_side(local,global_poses,anchors):
    ids=[i for i in anchors if i in local]
    if len(ids)<3:return None,{'reason':'共同锚点不足','common':len(ids)}
    alignments=[global_poses[i]@inverse(local[i]) for i in ids]
    def votes(matrix):
        return [j for j,i in enumerate(ids) if (lambda v:v[0]<=.13 and v[1]<=6.)(disagreement(matrix@local[i],global_poses[i]))]
    groups=[votes(matrix) for matrix in alignments]
    selected=max(groups,key=len)
    if len(selected)<3 or len(selected)<.7*len(ids):
        return None,{'reason':'同侧已知机位和局部轨迹不一致','common':len(ids),'votes':len(selected)}
    rot=Rotation.from_matrix([alignments[i][:3,:3] for i in selected]).mean().as_matrix()
    translation=np.median([global_poses[ids[i]][:3,3]-rot@local[ids[i]][:3,3] for i in selected],axis=0)
    matrix=np.eye(4);matrix[:3,:3]=rot;matrix[:3,3]=translation
    final=votes(matrix)
    if len(final)<3 or len(final)<.7*len(ids):return None,{'reason':'锚点融合后不一致','common':len(ids),'votes':len(final)}
    return matrix,{'common':len(ids),'used':[ids[j] for j in final],'transform':matrix.tolist()}


def depth_check(source,target,pose,target_pose,k):
    depth=source.depth[::6,::6];y,x=np.nonzero(depth>.25)
    z=depth[y,x];x*=6;y*=6
    if len(z)<100:return False
    xyz=np.column_stack(((x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z))
    transform=inverse(target_pose)@pose
    camera=xyz@transform[:3,:3].T+transform[:3,3];z=camera[:,2]
    u=np.rint(camera[:,0]*k['fx']/np.maximum(z,.01)+k['ppx']).astype(int)
    v=np.rint(camera[:,1]*k['fy']/np.maximum(z,.01)+k['ppy']).astype(int)
    inside=(z>.25)&(u>=0)&(v>=0)&(u<k['width'])&(v<k['height'])
    measured=target.depth[v[inside],u[inside]];valid=measured>.25
    common=int(valid.sum())
    if common<max(100,len(x)*.28):return False
    return bool(np.mean(np.abs(measured[valid]-z[inside][valid])<.045+.025*measured[valid])>=.7)


def repair(observations,graph,interval,output,settings,binary,width):
    left,right=interval;start=time.monotonic()
    directory=output/f'{left}-{right}';directory.mkdir()
    usable=[];k=None
    for frame,_ in recorded_frames(observations,full=True,frame_ids=set(range(max(0,left-120),right+121))):
        if abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms)>40:continue
        color,depth,k=registered_frame(frame,width)
        usable.append(Observation(int(frame.frame_id),frame.rgb_timestamp_ms/1000,color,depth))
    if not usable:return {'range':interval,'reason':'无原始彩深'}
    write_calibration(directory/'calibration.yaml',k)
    f=estimate_order(usable,directory,settings,binary,False)
    b=estimate_order(usable,directory,settings,binary,True)
    by_id={s.number:s for s in usable};ordered=sorted(by_id)
    left_anchor=[i for i in ordered if i<=left and i in graph];right_anchor=[i for i in ordered if i>=right and i in graph]
    A,fa=align_side(f,graph,left_anchor);B,ba=align_side(b,graph,right_anchor)
    targets=[i for i in ordered if left<i<right]
    result={'range':interval,'input':len(usable),'unknown_source_frames':len(targets),'forward_valid':len(f),
            'reverse_valid':len(b),'left_alignment':fa,'right_alignment':ba,'accepted':[],'rejections':{}}
    rejected=Counter()
    if A is not None and B is not None:
        for number in targets:
            if number not in f or number not in b:rejected['缺少一侧可靠解']+=1;continue
            p=A@f[number];q=B@b[number];metres,degrees=disagreement(p,q)
            if metres>.12 or degrees>6.:rejected['正反求解分歧']+=1;continue
            offset=ordered.index(number)
            # 用相隔数帧而非同一帧的深度，分别从正、反方向检验。
            previous=next((n for n in reversed(ordered[max(0,offset-12):max(0,offset-3)]) if n in f),None)
            following=next((n for n in ordered[offset+4:offset+13] if n in b),None)
            if previous is None or following is None or not depth_check(by_id[number],by_id[previous],p,A@f[previous],k) or not depth_check(by_id[number],by_id[following],q,B@b[following],k):
                rejected['缺少双侧原始深度支持']+=1;continue
            result['accepted'].append({'frame':number,'stamp_s':by_id[number].stamp,'pose':p.ravel().tolist(),
                'direction_difference_m':metres,'direction_difference_deg':degrees,'depth_refs':[previous,following]})
    result['seconds']=time.monotonic()-start;result['rejections']=dict(rejected)
    atomic_json(directory/'decision.json',result)
    print(interval,'input',len(targets),'accepted',len(result['accepted']),'seconds',round(result['seconds'],1),flush=True)
    return result


def main(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    run=args.run.resolve();source=args.source.resolve()
    params=output/'local-settings.txt'
    params.write_text('Wear/LocalPass=1\nRecovery/Enabled=0\nVis/FeatureType=8\nVis/MaxFeatures=1600\nVis/CorNNType=3\nOdomF2M/MaxSize=3500\nOdom/ResetCountdown=0\nKp/Parallelized=false\n')
    summary=json.loads((run/'summary.json').read_text())
    if run!=source and Path(summary.get('source_capture') or '_').name!=source.name:raise ValueError('原录像与定位结果不符')
    if summary['phase']!='finished':raise ValueError('请使用已保存的定位结果')
    graph={n:np.array(m).reshape(4,4) for n,m in json.loads((run/'graph.json').read_text())['poses']}
    rows=json_lines(run/'tracking.jsonl');good=[r for r in rows if r['tracking']]
    gaps=[(a['frame'],b['frame']) for a,b in zip(good,good[1:]) if b['source_stamp_s']-a['source_stamp_s']>=args.minimum_gap]
    results=[repair(source,graph,g,output,params,args.binary.resolve(),args.width) for g in gaps]
    report=dict(source=str(source),run=str(run),policy='independent forward and reverse RGB-D with left and right anchors; original observations and timeline retained',
                graph_sha256=hashlib.sha256((run/'graph.json').read_bytes()).hexdigest(),
                accepted=sum(len(r['accepted']) for r in results),intervals=len(results),
                ranges=[{'frames':r['range'],'available':r['unknown_source_frames'],'accepted':len(r['accepted'])} for r in results])
    atomic_json(output/'repair.json',report);print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--binary',type=Path,default=HERE/'build/native_connected');p.add_argument('--width',type=int,default=640);p.add_argument('--minimum-gap',type=float,default=2.)
    main(p.parse_args())

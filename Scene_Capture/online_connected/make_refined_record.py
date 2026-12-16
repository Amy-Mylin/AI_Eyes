"""把通过原始深度核验的电脑精修机位组成独立、可重新标注的教室记录。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tempfile
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
from scan_surface import volume,integrate
from coverage_photos import sample_surface,supported_faces,select_views


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf8')


def make(data,model_path,check_path,root,run_raw,retain_frames=()):
    start=time.monotonic();cv2.setNumThreads(2)
    meta=json.loads((data/'views.json').read_text(encoding='utf8'))
    model=json.loads(model_path.read_text(encoding='utf8'));check=json.loads(check_path.read_text(encoding='utf8'))
    if check['map_version']!=meta['map_version'] or model['original_map_version']!=meta['map_version']:raise ValueError('来源不符')
    evidence={int(n):r for n,r in check['geometry_verified'].items()}
    ids=sorted(evidence);poses={n:np.asarray(model['poses'][str(n)]).reshape(4,4) for n in ids}
    digest=hashlib.sha256(json.dumps([[n,model['poses'][str(n)]] for n in ids],separators=(',',':')).encode()).hexdigest()[:8]
    name=meta['capture'].split('_live_')[0]+'_pc_refined_'+digest
    root.mkdir(parents=True,exist_ok=True);final=root/name
    if final.exists():raise FileExistsError(final)
    folder=Path(tempfile.mkdtemp(prefix='.r-',dir=root))
    rgb={r['frame']:r for r in meta['rows']};k=meta['registered'];native=meta['native']
    def frame(n):
        row=rgb[n];im=cv2.imread(str(data/'images'/row['image']))
        raw=cv2.imread(str(data/'depth'/row['depth']),cv2.IMREAD_UNCHANGED)
        if im is None or raw is None or raw.dtype!=np.uint16:raise ValueError('实拍照片或对应深度缺失')
        color=cv2.resize(im,(k['width'],k['height']),interpolation=cv2.INTER_AREA)
        return im,color,raw,raw.astype(np.float32)/1000.
    grid=volume(.024)
    for n in ids:
        _,color,_,z=frame(n);integrate(grid,color,z,k,poses[n])
    mesh=grid.extract_triangle_mesh(weight_threshold=2.).to_legacy()
    mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles()
    original_triangles=len(mesh.triangles)
    if original_triangles>180000:mesh=mesh.simplify_quadric_decimation(180000)
    mesh.compute_vertex_normals()
    if len(mesh.triangles)<700 or not o3d.io.write_triangle_mesh(str(folder/'surface.ply'),mesh):raise ValueError('融合表面不足')
    cloud=o3d.geometry.PointCloud();cloud.points=mesh.vertices;cloud.colors=mesh.vertex_colors
    cloud=cloud.voxel_down_sample(.018)
    if not o3d.io.write_point_cloud(str(folder/'final.ply'),cloud):raise IOError('点云未写入')
    mesh_seconds=time.monotonic()-start
    save(folder/'surface-state.json',dict(phase='finished',frames=len(ids),voxel_m=.024,triangles=len(mesh.triangles),
        original_triangles=original_triangles,seconds=mesh_seconds,source=meta['capture']))
    features=sample_surface(mesh);scores={}
    candidates={ids[i] for i in np.linspace(0,len(ids)-1,min(120,len(ids)),dtype=int)}
    for n in candidates:
        _,color,_,depth=frame(n);scores[n]=supported_faces(color,depth,k,poses[n],features)
    selected,gains=select_views(scores,features[2],32)
    # 已有人复核过的可见标记若在此版本也有机位，保留原图可供重新量距。
    selected=sorted(set(selected)|(set(retain_frames)&set(ids)))
    work=folder/'texture-input';native_dir=work/'native';detail=native_dir/'detail-frames';detail.mkdir(parents=True)
    registered=work/'registered';(registered/'depth').mkdir(parents=True);frames=[];records=[];photo_poses=[]
    for n in selected:
        im,_,raw,_=frame(n);stamp=rgb[n]['stamp_s']
        cv2.imwrite(str(detail/f'{n}-rgb.png'),im,[cv2.IMWRITE_PNG_COMPRESSION,1])
        cv2.imwrite(str(registered/'depth'/f'{n}.png'),raw)
        records.append(dict(frame=str(n),stamp_s=stamp,depth=f'depth/{n}.png'));frames.append(dict(stem=str(n),frame_id=n))
        T=poses[n];photo_poses.append([stamp,*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat(),n])
    (detail/'frames.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in frames))
    save(native_dir/'calibration.json',{'color':native});save(registered/'metadata.json',dict(color=k,records=records))
    posefile=work/'camera-poses.txt';np.savetxt(posefile,photo_poses,fmt='%.12f')
    tex_start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=root,prefix='.texture-') as temp:
        fit=Path(temp)/'fit'
        with (folder/'texture-process.log').open('wb') as log:
            args=[sys.executable,str(Path(__file__).resolve().parents[1]/'texture_connected_mesh.py'),
                  str(folder/'surface.ply'),str(native_dir),str(registered),str(posefile),str(fit),'--smooth-seams']
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
        shutil.copy2(fit/'textured.glb',folder/'textured.glb')
    save(folder/'texture-state.json',dict(phase='finished',views=len(selected),seconds=time.monotonic()-tex_start,
         source=meta['capture'],bytes=(folder/'textured.glb').stat().st_size))
    graph=dict(revision=1,incremental=False,cloud='final.ply',surface='surface.ply',textured='textured.glb',
        nodes=len(ids),points=len(cloud.points),frame=ids[-1],first_camera=poses[ids[0]].ravel().tolist(),
        poses=[[n,poses[n].ravel().tolist()] for n in ids],capture_wall_s=rgb[ids[-1]]['stamp_s'],published_wall_s=time.time())
    save(folder/'graph.json',graph)
    with (folder/'tracking.jsonl').open('w',encoding='utf8') as stream:
        for row in meta['rows']:
            n=row['frame'];valid=n in poses
            value=dict(frame=n,source_stamp_s=row['stamp_s'],tracking=valid,relocalized=False,inliers=evidence[n]['depth_supported'] if valid else 0,
                       pose=poses[n].ravel().tolist() if valid else None,source='pc_sfm_raw_depth_checked')
            stream.write(json.dumps(value,separators=(',',':'))+'\n')
    summary=dict(mode='pc_refined',phase='finished',frames_sampled=len(rgb),source_raw_rgb=meta['raw_rgb_count'],
        camera_calls=0,source_capture=str(run_raw),original_capture=meta['capture'],original_map_version=meta['map_version'],
        elapsed_s=time.monotonic()-start,capture_seconds=max(r['stamp_s'] for r in rgb.values())-min(r['stamp_s'] for r in rgb.values()),
        graph=graph,checks=check.get('method','原始配准深度支持的地标及至少两个其他实拍视角的双向深度核验'),
        geometry_verified=len(ids),calibrated_source='已保存的D435i深度',metric_scale=model.get('scale',1.))
    save(folder/'summary.json',summary)
    save(folder/'progress.json',dict(phase='finished',source_mode='pc_refined',folder=name,frames=len(rgb),tracked=len(ids),
        lost=len(rgb)-len(ids),frame=ids[-1],message='电脑采后精修已保存，坐标由原始深度核验'))
    shutil.copy2(data/'images'/rgb[selected[len(selected)//2]]['image'],folder/'camera.jpg')
    folder.rename(final)
    print('saved',name,len(ids),len(selected),len(mesh.triangles),round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('data','model','checks','root'):p.add_argument(n,type=Path)
    p.add_argument('--box-source',required=True)
    p.add_argument('--retain-frame',action='append',type=int,default=[])
    a=p.parse_args();make(a.data,a.model,a.checks,a.root,a.box_source,a.retain_frame)

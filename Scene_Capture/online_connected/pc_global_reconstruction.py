"""从已存彩深的原始机位开始全局束调整，再尝试注册中断期间实际拍下的照片。"""
import argparse
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'target/scan_refine_runtime'))
import pycolmap as p


def make_pairs(data,meta,path,focus=(),starting_model=None):
    rows=meta['rows'];thumb=[];edges=[]
    for row in rows:
        raw=cv2.imread(str(data/'images'/row['image']),cv2.IMREAD_GRAYSCALE)
        small=cv2.resize(raw,(32,24),interpolation=cv2.INTER_AREA).astype(np.float32)
        thumb.append(((small-small.mean())/max(5.,small.std())).ravel())
        gx=cv2.Sobel(small,cv2.CV_32F,1,0);gy=cv2.Sobel(small,cv2.CV_32F,0,1)
        edges.append(np.hypot(gx,gy).ravel())
    def normalized(arr):
        v=np.asarray(arr);return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    a,b=normalized(thumb),normalized(edges);sim=.72*(a@a.T)+.28*(b@b.T)
    pairs=set()
    for i,row in enumerate(rows):
        for step in (1,2,3,4,5,6,8,11,16,24):
            if i+step<len(rows):pairs.add((i,i+step))
        seen=[]
        for j in np.argsort(-sim[i]):
            t=rows[j]['stamp_s']
            if abs(t-row['stamp_s'])<1.5 or any(abs(t-a)<1. for a in seen):continue
            pairs.add(tuple(sorted([i,int(j)])));seen.append(t)
            if len(seen)>=17:break
    if focus and starting_model:
        prior=json.loads((starting_model/'metric-poses.json').read_text(encoding='utf8'))
        anchor_ids={int(n) for n in prior['poses']}
        gallery=[i for i,r in enumerate(rows) if r['frame'] in anchor_ids]
        stride=max(1,len(gallery)//170)
        for i,row in enumerate(rows):
            if not any(a<=row['frame']<=b for a,b in focus):continue
            for other in [*gallery[::stride],*range(max(0,i-18),min(len(rows),i+19))]:
                if other!=i:pairs.add(tuple(sorted((i,other))))
    path.write_text(''.join(f"{rows[i]['image']} {rows[j]['image']}\n" for i,j in sorted(pairs)),encoding='utf8')
    return len(pairs)


def initial_seed(meta,db,folder):
    folder.mkdir(exist_ok=True);k=meta['native']
    rows={r['image']:r for r in meta['rows']}
    with sqlite3.connect(db) as conn:images=conn.execute('select image_id,name,camera_id from images order by image_id').fetchall()
    camera_ids={i[2] for i in images}
    if len(camera_ids)!=1:raise ValueError('单机拍摄的标定身份不唯一')
    camera=camera_ids.pop()
    (folder/'cameras.txt').write_text(f"{camera} PINHOLE "+' '.join(str(k[v]) for v in ('width','height','fx','fy','ppx','ppy'))+'\n')
    (folder/'points3D.txt').write_text('')
    with (folder/'images.txt').open('w') as stream:
        for num,name,_ in images:
            raw=rows[name]['pose']
            if raw is None:continue
            pose=np.asarray(raw).reshape(4,4);R=pose[:3,:3].T;t=-R@pose[:3,3]
            q=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
            stream.write(f'{num} '+' '.join(str(x) for x in [*q,*t])+f' {camera} {name}\n\n')


def metric_alignment(model,data,meta,out):
    rows={r['image']:r for r in meta['rows']};k=meta['native'];reg=meta['registered']
    depth_scales={};errors=[];rotations=[];original=[];estimated=[]
    for image in model.images.values():
        row=rows[image.name]
        if row['pose'] is None or image.num_points3D<20:continue
        path=data/'depth'/row['depth'];raw=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        points=[px for px in image.points2D if px.has_point3D()]
        xyz=np.array([model.points3D[px.point3D_id].xyz for px in points]);xy=np.array([px.xy for px in points])
        # COLMAP 左上像素中心为 (0.5,0.5)，转到配准深度索引。
        pix=np.floor(xy*np.array([reg['width']/k['width'],reg['height']/k['height']])).astype(int)
        u,v=pix.T;valid=(u>=1)&(v>=1)&(u<raw.shape[1]-1)&(v<raw.shape[0]-1)
        u,v=u[valid],v[valid];xyz=xyz[valid]
        if not len(u):continue
        values=np.stack([raw[v+j,u+i]/1000. for i,j in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]])
        z=values[0];projected=(xyz@image.cam_from_world().rotation.matrix().T+image.cam_from_world().translation)[:,2]
        ok=(values.min(0)>.25)&(values.max(0)<6)&(np.ptp(values,axis=0)<.06)&(projected>.15)
        ratio=z[ok]/projected[ok]
        if len(ratio)<12:continue
        depth_scales[row['frame']]=float(np.median(ratio))
        A=np.asarray(row['pose']).reshape(4,4);rotations.append(A[:3,:3]@image.cam_from_world().rotation.matrix())
        original.append(A[:3,3]);estimated.append(image.projection_center())
    if len(depth_scales)<8:raise ValueError('不足八个原机位能独立核对三维尺度')
    scale=float(np.median(list(depth_scales.values())))
    rotations=Rotation.from_matrix(rotations);avg=rotations.mean()
    diff=(avg.inv()*rotations).magnitude()
    ok=diff<=max(np.percentile(diff,80),math.radians(2))
    R=rotations[ok].mean().as_matrix()
    offsets=np.asarray(original)-scale*np.asarray(estimated)@R.T;t=np.median(offsets[ok],axis=0)
    model.transform(p.Sim3d(scale,p.Rotation3d(R),t))
    poses={};support={}
    for im in model.images.values():
        num=rows[im.name]['frame'];world=np.eye(4);world[:3,:3]=im.cam_from_world().rotation.matrix().T;world[:3,3]=im.projection_center()
        poses[num]=world.ravel().tolist()
        obs=[model.points3D[v.point3D_id].error for v in im.points2D if v.has_point3D()]
        support[num]=dict(points=im.num_points3D,median_point_reprojection_px=float(np.median(obs)) if obs else None)
    out.mkdir(exist_ok=True)
    model.write(out)
    payload=dict(session=meta['capture'],original_map_version=meta['map_version'],poses=poses,support=support,
                 points=model.num_points3D(),scale=scale,per_view_scale_p10_p50_p90=np.percentile(list(depth_scales.values()),[10,50,90]).tolist(),
                 scale_views=len(depth_scales),reprojection_px=model.compute_mean_reprojection_error(),
                 note='电脑重新优化的展示坐标；原始路线和量距单独保存')
    (out/'metric-poses.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
    print('metric',out.name,'images',len(poses),'points',payload['points'],'scale',scale,'error',payload['reprojection_px'],flush=True)


def reconstruction(data,out,phase,starting_model=None,focus=()):
    start=time.monotonic();meta=json.loads((data/'views.json').read_text(encoding='utf8'))
    out.mkdir(exist_ok=True,parents=True);images=data/'images';db=out/'features.db';threads=6
    k=meta['native'];reader=p.ImageReaderOptions();reader.camera_model='PINHOLE'
    # OpenCV 左上像素中心为 (0,0)，COLMAP 表示同一中心用 (0.5,0.5)。
    reader.camera_params=','.join(str(v) for v in (k['fx'],k['fy'],k['ppx']+.5,k['ppy']+.5))
    opts=p.IncrementalPipelineOptions();opts.num_threads=threads;opts.random_seed=724
    opts.triangulation.ignore_two_view_tracks=False;opts.triangulation.min_angle=.65
    opts.ba_refine_focal_length=False;opts.ba_refine_principal_point=False;opts.ba_refine_extra_params=False
    opts.multiple_models=False;opts.ba_global_frames_ratio=1.25;opts.ba_global_points_ratio=1.25
    opts.ba_global_max_num_iterations=35;opts.ba_global_max_refinements=2
    if phase=='features':
        ex=p.FeatureExtractionOptions();ex.num_threads=threads;ex.sift.max_num_features=2400
        p.extract_features(db,images,camera_mode=p.CameraMode.SINGLE,reader_options=reader,extraction_options=ex,device=p.Device.cpu)
        npairs=make_pairs(data,meta,out/'pairs.txt',focus,starting_model);print('features and pairs',npairs,'seconds',time.monotonic()-start,flush=True)
        return
    if phase=='match':
        options=p.FeatureMatchingOptions();options.num_threads=threads
        pairing=p.ImportedPairingOptions();pairing.match_list_path=out/'pairs.txt'
        p.match_image_pairs(db,matching_options=options,pairing_options=pairing,device=p.Device.cpu)
        return
    if phase=='seed':
        m2=dict(meta);m2['native']=dict(k,ppx=k['ppx']+.5,ppy=k['ppy']+.5)
        initial_seed(m2,db,out/'initial')
        tri=out/'triangulated';tri.mkdir(exist_ok=True)
        model=(p.Reconstruction(tri) if (tri/'images.bin').is_file() else
               p.triangulate_points(p.Reconstruction(out/'initial'),db,images,tri,options=opts))
        ba=p.BundleAdjustmentOptions();ba.refine_focal_length=False;ba.refine_principal_point=False;ba.refine_extra_params=False
        ba.ceres.solver_options.num_threads=threads;ba.ceres.solver_options.max_num_iterations=60
        p.bundle_adjustment(model,ba)
        manager=p.ObservationManager(model);manager.filter_all_points3D(4.,.5)
        p.bundle_adjustment(model,ba)
        metric_alignment(model,data,meta,out/'metric-seed')
        return
    extended=out/'extended';extended.mkdir(exist_ok=True)
    seed=p.Reconstruction(starting_model or out/'metric-seed')
    omit=[im.frame_id for im in seed.images.values() if im.num_points3D<18]
    for f in omit:
        if f in seed.reg_frame_ids():seed.deregister_frame(f)
    filtered=out/'seed-for-extension';filtered.mkdir(exist_ok=True);seed.write(filtered)
    opts.load_all_images=True
    if starting_model:opts.fix_existing_frames=True
    models=p.incremental_mapping(db,images,extended,options=opts,input_path=filtered)
    if not models:raise RuntimeError('全局延伸未产生模型')
    model=max(models.values(),key=lambda m:m.num_reg_images())
    metric_alignment(model,data,meta,out/'metric-extended')


if __name__=='__main__':
    p0=argparse.ArgumentParser();p0.add_argument('phase',choices=['features','match','seed','extend'])
    p0.add_argument('source',type=Path);p0.add_argument('out',type=Path)
    p0.add_argument('--initial',type=Path);p0.add_argument('--focus',nargs=2,type=int,action='append',default=[])
    a=p0.parse_args();reconstruction(a.source.resolve(),a.out.resolve(),a.phase,a.initial,a.focus)

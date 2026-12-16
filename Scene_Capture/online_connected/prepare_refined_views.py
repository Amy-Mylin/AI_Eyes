"""为重新优化的展示坐标选实拍图，并从同坐标下的原始深度重建高斯初始化点。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation


def prepare(source,model,baseline,out,limit):
    meta=json.loads((source/'views.json').read_text(encoding='utf8'))
    adjusted=json.loads(model.read_text(encoding='utf8'))
    if adjusted['session']!=meta['capture'] or adjusted['original_map_version']!=meta['map_version']:raise ValueError('展示模型来源不符')
    rows={r['frame']:r for r in meta['rows']};sup=adjusted['support'];quality={}
    for key,metric in sup.items():
        n=int(key)
        if 'points' in metric:
            if metric['points']<24 or (metric['median_point_reprojection_px'] or 0)>2.4:continue
        elif metric['cycle_edges']<2:continue
        grey=cv2.imread(str(source/'images'/rows[n]['image']),cv2.IMREAD_GRAYSCALE)
        small=cv2.resize(grey,(480,270),interpolation=cv2.INTER_AREA)
        exposure=np.mean((small>12)&(small<247));sharp=cv2.Laplacian(small,cv2.CV_32F).var()
        quality[n]=float((.5+.5*exposure)*np.log1p(sharp))
    if len(quality)<3:raise ValueError('至少需要三个经几何核验的机位，才能分出训练和留出视角')
    desired={int(p.stem.split('_')[-1]) for p in baseline.glob('*.png')}&quality.keys()
    # 同一批留出原图在旧版和新版均不参加外观训练。按文件名和相机号安排相同的留出位置。
    ordered=sorted(set(quality)-desired,key=lambda n:rows[n]['stamp_s'])
    cap=min(limit-len(desired),len(ordered))
    groups=np.array_split(np.asarray(ordered),cap)
    train=[int(max(group,key=quality.get)) for group in groups]
    selected=sorted(set(train)|desired,key=lambda n:rows[n]['stamp_s'])
    hold_slots=list(range(0,len(selected),10))
    if len(desired)>len(hold_slots):desired=set(sorted(desired)[:len(hold_slots)])
    protected=sorted(desired)
    others=[n for n in selected if n not in desired]
    chosen=[None]*len(selected)
    for i,n in zip(hold_slots,protected):chosen[i]=n
    sequence=iter(others)
    for i,n in enumerate(chosen):
        if n is None:chosen[i]=next(sequence)
    out.mkdir(parents=True,exist_ok=False)
    native=out/'native';files=native/'detail-frames';files.mkdir(parents=True);registered=out/'registered';registered.mkdir()
    table=[];frames=[];photos=[];point_list=[];color_list=[];k=meta['registered'];id_map={};hold=[]
    sample_ids=set(sorted(chosen)[::max(1,(len(chosen)+219)//220)])
    for i,n in enumerate(chosen):
        row=rows[n];T=np.asarray(adjusted['poses'][str(n)]).reshape(4,4)
        stem=f'{i:04d}_{n:06d}';id_map[stem]=n
        img=cv2.imread(str(source/'images'/row['image']))
        if not cv2.imwrite(str(files/(stem+'-rgb.png')),img,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise OSError('实拍图写入失败')
        table.append([row['stamp_s'],*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat(),n])
        frames.append({'stem':stem,'frame_id':n});photos.append({'frame':str(n),'stamp_s':row['stamp_s']})
        if i%10==0:hold.append(n)
        if n not in sample_ids:continue
        raw=cv2.imread(str(source/'depth'/row['depth']),cv2.IMREAD_UNCHANGED)
        z=raw.astype(np.float32)/1000.
        hi=cv2.dilate(z,None);lo=cv2.erode(z,None)
        y,x=np.nonzero(((lo>.25)&(hi<6)&(hi-lo<.07+.025*z))[::5,::5])
        x*=5;y*=5;d=z[y,x];points=np.column_stack(((x-k['ppx'])*d/k['fx'],(y-k['ppy'])*d/k['fy'],d))
        rgb=cv2.resize(img,(k['width'],k['height']),interpolation=cv2.INTER_AREA)
        point_list.append(points@T[:3,:3].T+T[:3,3]);color_list.append(rgb[y,x,::-1]/255.)
    seed=o3d.geometry.PointCloud();seed.points=o3d.utility.Vector3dVector(np.vstack(point_list));seed.colors=o3d.utility.Vector3dVector(np.vstack(color_list))
    seed=seed.voxel_down_sample(.025)
    if not o3d.io.write_point_cloud(str(out/'seed.ply'),seed):raise OSError('深度点云写入失败')
    (files/'frames.jsonl').write_text(''.join(json.dumps(f)+'\n' for f in frames))
    (native/'calibration.json').write_text(json.dumps({'color':meta['native']}))
    (registered/'metadata.json').write_text(json.dumps({'records':photos,'source':meta['capture']}))
    np.savetxt(out/'poses.txt',table,fmt='%.12f')
    origin=dict(source=meta['capture'],original_map_version=meta['map_version'],refined_poses=str(model),
        eligible_views=len(quality),views=len(chosen),shared_holdout=protected,expected_eval=hold,
        file_to_frame=id_map,geometry_init_frames=sorted(sample_ids),seed_points=len(seed.points))
    (out/'origin.json').write_text(json.dumps(origin),encoding='utf8')
    print('selected',len(chosen),'eligible',len(quality),'common appearance holdouts',len(protected),'seed',len(seed.points),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('source','model','baseline','out'):p.add_argument(arg,type=Path)
    p.add_argument('--limit',type=int,default=430)
    a=p.parse_args();prepare(a.source,a.model,a.baseline,a.out,a.limit)

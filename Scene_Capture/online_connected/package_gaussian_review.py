"""导出可自由查看的 Brush 高斯，并将原图视角和模型版本绑定至对应复查记录。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import open3d as o3d
from route_notebook import saved_route


def package(data,metric,training,seed,folder,origin,views):
    path=folder/'route_review/gaussian';path.mkdir(parents=True,exist_ok=True)
    meta=json.loads((data/'views.json').read_text(encoding='utf8'))
    optimized=json.loads(metric.read_text(encoding='utf8'))
    result=json.loads((training/'result.json').read_text(encoding='utf8'))
    route=saved_route(folder)
    if meta['map_version']!=optimized['original_map_version'] or meta['capture']!=origin:raise ValueError('高斯机位及原录像身份不符')
    ply=training/'fit'/f"export_{result['steps']}.ply";gaussians=None
    with ply.open('rb') as stream:
        header=stream.read(4096).split(b'end_header\n',1)[0].decode('ascii')
        for variable in ('opacity','scale_0','rot_0','f_dc_0'):
            if ' '+variable+'\n' not in header+'\n':raise ValueError('文件缺少高斯属性')
        gaussians=int(next(s.split()[-1] for s in header.splitlines() if s.startswith('element vertex ')))
    by_id={r['frame']:r for r in meta['rows']};camera=[]
    for n,label in views:
        pose=optimized['poses'][str(n)]
        shutil.copy2(data/'images'/by_id[n]['image'],path/(str(n)+'.jpg'))
        camera.append(dict(frame=n,label=label,pose=pose,stamp_s=by_id[n]['stamp_s']))
    cloud=o3d.io.read_point_cloud(str(seed));xyz=np.asarray(cloud.points);lo,hi=np.percentile(xyz,[2,98],axis=0)
    target=path/'scene.ply';shutil.copy2(ply,target)
    k=meta['native'];info=dict(source=folder.name,parent_capture=origin,original_map_version=route['map_version'],
        geometry_origin=optimized['original_map_version'],visual_coordinates='pc metric reconstruction',
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),bytes=target.stat().st_size,gaussians=gaussians,
        views_used=result['used_keyframes'],steps=result['steps'],training_seconds=result['seconds'],views=camera,
        native_pixels=[k['width'],k['height']],vertical_fov_deg=math.degrees(2*math.atan(k['height']/(2*k['fy']))),
        center=((hi+lo)*.5).tolist(),extent=float(np.linalg.norm(hi-lo)),is_live=False)
    (path/'model.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    print(folder.name,gaussians,target.stat().st_size,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for a in ('data','metric','training','seed','folder'):p.add_argument(a,type=Path)
    p.add_argument('--origin',required=True);p.add_argument('--view',nargs=2,action='append',required=True)
    args=p.parse_args();package(args.data,args.metric,args.training,args.seed,args.folder,args.origin,
        [(int(i),label) for i,label in args.view])

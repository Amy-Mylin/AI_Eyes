"""把固定的实测融合表面导成标准高斯PLY，不优化位置和形状。"""
from pathlib import Path
import argparse,json
import numpy as np,open3d as o3d
from scipy.spatial.transform import Rotation
from box_room_export import write_gaussians
parser=argparse.ArgumentParser();parser.add_argument('cloud',type=Path);parser.add_argument('poses',type=Path);parser.add_argument('output',type=Path)
parser.add_argument('--radius',type=float,default=.015);parser.add_argument('--fused-frames',type=int);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
cloud=o3d.io.read_point_cloud(str(args.cloud));cloud=cloud.voxel_down_sample(.03);xyz=np.asarray(cloud.points);rgb=np.clip(np.asarray(cloud.colors)*255,0,255)
rows=np.column_stack((xyz,np.full(len(xyz),args.radius),rgb[:,::-1],np.ones(len(xyz)))).astype(np.float32);write_gaussians(rows,args.output/'scene.ply')
r=np.loadtxt(args.poses)[0];pose=np.eye(4);pose[:3,:3]=Rotation.from_quat(r[4:8]).as_matrix();pose[:3,3]=r[1:4];lo,hi=np.percentile(xyz,[.5,99.5],axis=0)
validation=args.cloud.parent/'validation.json';report=json.loads(validation.read_text()) if validation.exists() else {}
metadata=dict(mode='fixed_surface',gaussians=len(xyz),first_camera=pose.tolist(),center=((lo+hi)/2).tolist(),extent=float(np.linalg.norm(hi-lo)),radius_m=args.radius,
    mapped_frames=len(np.loadtxt(args.poses)),fused_frames=args.fused_frames or report.get('fused_frames'),
    statement='高斯中心、球形尺度和颜色来自深度融合表面，不自由优化几何，不补未观察区域')
(args.output/'model.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2));print('surface gaussians',len(xyz),flush=True)

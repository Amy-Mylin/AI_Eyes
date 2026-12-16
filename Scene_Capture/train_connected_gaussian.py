"""以已验证的统一相机位姿训练高斯；不重新用稀疏帧匹配切碎场景。"""
from pathlib import Path
import argparse,json,shutil,subprocess,time,hashlib
from pc_cpu_policy import prefer_performance_cores
import numpy as np,cv2,open3d as o3d
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser();parser.add_argument('native_capture',type=Path);parser.add_argument('dataset',type=Path);parser.add_argument('poses',type=Path)
parser.add_argument('initial_cloud',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--steps',type=int,default=8000);args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
records=[json.loads(line) for line in (args.native_capture/'detail-frames/frames.jsonl').read_text().splitlines()]
cal=json.loads((args.native_capture/'calibration.json').read_text());k=cal['color'];meta=json.loads((args.dataset/'metadata.json').read_text())
source={row['frame']:row for row in meta['records']};rows=np.loadtxt(args.poses);poses=[];chosen=[]
for record in records:
    source_frame=source.get(str(record['frame_id']))
    if source_frame is None:continue
    index=int(np.argmin(abs(rows[:,0]-source_frame['stamp_s'])))
    if abs(rows[index,0]-source_frame['stamp_s'])>2e-6:continue
    value=rows[index];pose=np.eye(4);pose[:3,:3]=Rotation.from_quat(value[4:8]).as_matrix();pose[:3,3]=value[1:4]
    chosen.append(record);poses.append(pose)
data=args.output/'data';images=data/'images';sparse=data/'sparse/0';images.mkdir(parents=True);sparse.mkdir(parents=True)
(sparse/'cameras.txt').write_text('1 PINHOLE '+' '.join(str(k[key]) for key in ('width','height','fx','fy','ppx','ppy'))+'\n')
with (sparse/'images.txt').open('w') as stream:
    for index,(record,pose) in enumerate(zip(chosen,poses),1):
        name=record['stem']+'.png';shutil.copyfile(args.native_capture/'detail-frames'/(record['stem']+'-rgb.png'),images/name)
        rotation=pose[:3,:3].T;translation=-rotation@pose[:3,3];quat=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        stream.write(str(index)+' '+' '.join(map(str,[*quat,*translation]))+' 1 '+name+'\n\n')
cloud=o3d.io.read_point_cloud(str(args.initial_cloud));cloud=cloud.voxel_down_sample(.04);xyz=np.asarray(cloud.points);colors=np.clip(np.asarray(cloud.colors)*255,0,255).astype(np.uint8)
if len(xyz)>120000:
    selected=np.random.default_rng(42).choice(len(xyz),120000,replace=False);xyz=xyz[selected];colors=colors[selected]
with (sparse/'points3D.txt').open('w') as stream:
    for index,(point,color) in enumerate(zip(xyz,colors),1):stream.write(str(index)+' '+' '.join(map(str,[*point,*color]))+' 0\n')
fit=args.output/'fit';fit.mkdir();brush=Path(__file__).resolve().parent/'vendor/brush/brush_app.exe'
command=[str(brush),str(data.resolve()),'--seed','42','--total-steps',str(args.steps),'--sh-degree','1','--max-splats','500000','--refine-every','100','--growth-select-fraction','.2',
    '--export-every',str(args.steps),'--export-path',str(fit.resolve()),'--eval-split-every','10','--eval-save-to-disk']
with (args.output/'brush.log').open('wb') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,check=True,timeout=1800)
result=dict(source_keyframes=len(records),used_keyframes=len(chosen),native_resolution=[k['width'],k['height']],steps=args.steps,seconds=time.monotonic()-start,
    pose_source=str(args.poses),pose_sha256=hashlib.sha256(args.poses.read_bytes()).hexdigest(),initial_cloud=str(args.initial_cloud),initial_points=len(xyz),
    first_camera=poses[0].tolist(),poses={record['stem']:pose.tolist() for record,pose in zip(chosen,poses)},
    statement='统一光学机位；训练留出只排除外观学习，几何和机位仍来自同源RGB-D。非现场直播。')
(args.output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print({k:v for k,v in result.items() if k!='poses'},flush=True)

"""发布已连接图的点云与实测占据体素；没有图连接证据时拒绝合并展示。"""
from pathlib import Path
import argparse,json,sqlite3
from pc_cpu_policy import prefer_performance_cores
prefer_performance_cores()
import numpy as np,open3d as o3d
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser();parser.add_argument('cloud',type=Path);parser.add_argument('poses',type=Path);parser.add_argument('database',type=Path);parser.add_argument('output',type=Path)
parser.add_argument('--title',required=True);parser.add_argument('--source-frames',type=int,required=True);parser.add_argument('--mesh',type=Path);args=parser.parse_args()
db=sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro',uri=True)
node_stamps=dict(db.execute('select id,stamp from Node'));nodes=set(node_stamps);neighbors={i:set() for i in nodes}
for a,b in db.execute('select from_id,to_id from Link'):
    if a in nodes and b in nodes:neighbors[a].add(b);neighbors[b].add(a)
components=[];remaining=set(nodes)
while remaining:
    todo=[min(remaining)];part=set()
    while todo:
        node=todo.pop()
        if node in part:continue
        part.add(node);todo.extend(neighbors[node]-part)
    remaining-=part;components.append(part)
db.close()
if len(components)!=1:raise ValueError('存在未连接参考系，不能作为统一模型发布')
poses=[]
for line in args.poses.read_text().splitlines():
    if not line.strip() or line.startswith('#'):continue
    values=list(map(float,line.split()));matrix=np.eye(4);matrix[:3,3]=values[1:4];matrix[:3,:3]=Rotation.from_quat(values[4:8]).as_matrix()
    poses.append(dict(stamp=values[0],node=int(values[8]),matrix=matrix.tolist()))
if not poses or len({row['node'] for row in poses})!=len(poses) or {row['node'] for row in poses}!=nodes:
    raise ValueError('机位为空、重复或与连接图节点不符')
if any(abs(row['stamp']-node_stamps[row['node']])>2e-6 for row in poses):raise ValueError('机位时间与连接图不符')
cloud=o3d.io.read_point_cloud(str(args.cloud));cloud=cloud.voxel_down_sample(.035)
points=np.asarray(cloud.points);colors=np.asarray(cloud.colors)
valid=np.isfinite(points).all(axis=1)&np.isfinite(colors).all(axis=1);points=points[valid];colors=colors[valid]
args.output.mkdir(parents=True,exist_ok=True)
linear=np.where(colors<=.04045,colors/12.92,((colors+.055)/1.055)**2.4)
np.asarray(points,dtype='<f4').tofile(args.output/'positions.bin');np.asarray(linear,dtype='<f4').tofile(args.output/'colors.bin')
size=.08;cells=np.floor(points/size).astype(np.int32);unique,at=np.unique(cells,axis=0,return_index=True)
voxel_points=(unique+.5)*size;voxel_colors=linear[at];total_voxels=len(voxel_points)
if len(voxel_points)>80000:
    indices=np.linspace(0,len(voxel_points)-1,80000).astype(int);voxel_points=voxel_points[indices];voxel_colors=voxel_colors[indices]
np.asarray(voxel_points,dtype='<f4').tofile(args.output/'voxels.bin');np.asarray(voxel_colors,dtype='<f4').tofile(args.output/'voxel-colors.bin')
manifest=dict(title=args.title,source_frames=args.source_frames,mapped_frames=len(poses),graph_nodes=len(nodes),graph_components=1,
    point_count=len(points),bounds=[points.min(axis=0).tolist(),points.max(axis=0).tolist()],
    voxel_count=len(voxel_points),voxel_total=total_voxels,voxel_size_m=size,first_camera=poses[0]['matrix'],
    trajectory=[row['matrix'] for row in poses[::10]],pose_file=str(args.poses),
    statement='已有真实RGB-D离线重建；同坐标点云与8cm占据体素；未作绝对尺寸验收，未观测区域不补造')
validation=args.cloud.parent/'validation.json'
if validation.exists():
    report=json.loads(validation.read_text(encoding='utf8'));manifest['validation']=report.get('summary');manifest['fused_frames']=report['fused_frames'];manifest['held_out_frames']=report['held_out_frames']
if args.mesh:
    mesh=o3d.io.read_triangle_mesh(str(args.mesh));vertices=np.asarray(mesh.vertices);indices=np.asarray(mesh.triangles);rgb=np.clip(np.asarray(mesh.vertex_colors),0,1)
    rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    vertices.astype('<f4').tofile(args.output/'mesh-positions.bin');indices.astype('<u4').tofile(args.output/'mesh-indices.bin');rgb.astype('<f4').tofile(args.output/'mesh-colors.bin')
    manifest.update(mesh_vertices=len(vertices),mesh_triangles=len(indices))
(args.output/'model.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print(dict(points=len(points),voxels=len(voxel_points),bounds=manifest['bounds'],mapped_frames=len(poses)),flush=True)

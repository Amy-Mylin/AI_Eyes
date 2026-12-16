"""由实测表面提取平面占据片，不补造封闭房间；家具残余只显示为未分类占据块。"""
from pathlib import Path
import argparse,json,time
from pc_cpu_policy import prefer_performance_cores
prefer_performance_cores()
import numpy as np,open3d as o3d
from scipy.spatial import cKDTree

parser=argparse.ArgumentParser();parser.add_argument('surface',type=Path);parser.add_argument('poses',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();o3d.utility.random.seed(42)
cloud=o3d.io.read_point_cloud(str(args.surface));cloud=cloud.voxel_down_sample(.04);xyz=np.asarray(cloud.points);camera=np.loadtxt(args.poses)[:,1:4]
dist,_=cKDTree(camera).query(xyz);keep=(dist>.45)&(dist<4.5);cloud=cloud.select_by_index(np.flatnonzero(keep));planes=[]
for iteration in range(15):
    if len(cloud.points)<1000:break
    coefficients,indices=cloud.segment_plane(distance_threshold=.05,ransac_n=3,num_iterations=300)
    if len(indices)<1200:break
    points=np.asarray(cloud.points)[indices].copy();cloud=cloud.select_by_index(indices,invert=True)
    normal=np.asarray(coefficients[:3]);normal/=np.linalg.norm(normal);d=coefficients[3]/np.linalg.norm(coefficients[:3])
    if normal[2]<0:normal=-normal;d=-d
    planes.append(dict(normal=normal,d=float(d),points=points,count=len(points)))
floor_candidates=[(plane['count'],i) for i,plane in enumerate(planes) if plane['normal'][2]>.85 and .4<float(np.median(camera@plane['normal']+plane['d']))<2.5]
if not floor_candidates:raise ValueError('没有足够地面证据，不生成假地板布局')
floor_index=max(floor_candidates)[1];floor=planes[floor_index];up=floor['normal'];base=-floor['d']*up
mesh=o3d.geometry.TriangleMesh();parts=[];grid=.12
for index,plane in enumerate(planes):
    normal=plane['normal'];points=plane['points'];vertical=abs(normal@up)<.25
    if index!=floor_index and not vertical:continue
    heights=(points-base)@up;points=points[(heights>-.12)&(heights<3.4)]
    if len(points)<500:continue
    origin=-plane['d']*normal;axis=np.eye(3)[np.argmin(abs(normal))];u=np.cross(normal,axis);u/=np.linalg.norm(u);v=np.cross(normal,u)
    projected=np.column_stack(((points-origin)@u,(points-origin)@v));cells=np.floor(projected/grid).astype(np.int32);unique,counts=np.unique(cells,axis=0,return_counts=True);cells=unique[counts>=2]
    vertices=[];triangles=[]
    for cell in cells:
        corner=origin+u*cell[0]*grid+v*cell[1]*grid;offset=len(vertices)
        vertices.extend([corner,corner+u*grid,corner+(u+v)*grid,corner+v*grid]);triangles.extend([[offset,offset+1,offset+2],[offset,offset+2,offset+3]])
    if not vertices:continue
    patch=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.array(vertices)),o3d.utility.Vector3iVector(np.array(triangles)))
    patch.paint_uniform_color([.42,.54,.60] if index==floor_index else [.72,.80,.83]);mesh+=patch
    parts.append(dict(id=index,type='observed_floor' if index==floor_index else 'observed_vertical_patch',source_points=plane['count'],cells=len(cells),normal=normal.tolist(),offset_m=plane['d']))
residual=np.asarray(cloud.points);height=(residual-base)@up;residual=residual[(height>.1)&(height<1.8)]
cells=np.unique(np.floor(residual/.10).astype(np.int32),axis=0)
if len(cells)>7000:cells=cells[np.linspace(0,len(cells)-1,7000).astype(int)]
for cell in cells:
    cube=o3d.geometry.TriangleMesh.create_box(.09,.09,.09);cube.translate(cell*.10);cube.paint_uniform_color([.90,.65,.29]);mesh+=cube
mesh.compute_vertex_normals();o3d.io.write_triangle_mesh(str(args.output/'layout.ply'),mesh);o3d.io.write_triangle_mesh(str(args.output/'layout.glb'),mesh)
points=o3d.geometry.PointCloud();points.points=mesh.vertices;points.colors=mesh.vertex_colors;o3d.io.write_point_cloud(str(args.output/'layout-cloud.ply'),points)
report=dict(seconds=time.monotonic()-start,planes=parts,unclassified_occupied_blocks=len(cells),floor_normal=up.tolist(),floor_offset_m=floor['d'],
    source_range_m=[.45,4.5],planar_cell_m=grid,vertices=len(mesh.vertices),triangles=len(mesh.triangles),
    statement='12cm格实测平面片+10cm未分类占据块；不是自动识别的完整墙/家具，不补未观察处；仅简化呈现，不能据此作宽度测量或通路判断')
(args.output/'layout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(report,flush=True)

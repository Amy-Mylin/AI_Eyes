"""把真实照片投到固定实测网格；仅改变外观，不移动几何或补不存在的面。"""
from pathlib import Path
import argparse,json,time
from pc_cpu_policy import prefer_performance_cores
prefer_performance_cores()
import numpy as np,cv2,open3d as o3d,trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser();parser.add_argument('surface',type=Path);parser.add_argument('native_capture',type=Path);parser.add_argument('dataset',type=Path);parser.add_argument('poses',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--smooth-seams',action='store_true');args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();mesh=o3d.io.read_triangle_mesh(str(args.surface))
if len(mesh.triangles)>180000:mesh=mesh.simplify_quadric_decimation(180000)
mesh.compute_vertex_normals();vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles);center=vertices[faces].mean(axis=1);normal=np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
records=[json.loads(line) for line in (args.native_capture/'detail-frames/frames.jsonl').read_text().splitlines()];cal=json.loads((args.native_capture/'calibration.json').read_text());kn=cal['color'];meta=json.loads((args.dataset/'metadata.json').read_text());kd=meta['color'];source={r['frame']:r for r in meta['records']};rows=np.loadtxt(args.poses)
views=[];best=np.full(len(faces),-1,np.int16);score=np.zeros(len(faces));quality=[]
for record in records:
    origin=source.get(str(record['frame_id']))
    if origin is None:continue
    slot=int(np.argmin(abs(rows[:,0]-origin['stamp_s'])))
    if abs(rows[slot,0]-origin['stamp_s'])>2e-6:continue
    r=rows[slot];pose=np.eye(4);pose[:3,:3]=Rotation.from_quat(r[4:8]).as_matrix();pose[:3,3]=r[1:4]
    rgb=cv2.imread(str(args.native_capture/'detail-frames'/(record['stem']+'-rgb.png')));q=float(cv2.Laplacian(cv2.cvtColor(rgb[::2,::2],cv2.COLOR_BGR2GRAY),cv2.CV_32F).var());quality.append(q)
    views.append(dict(record=record,pose=pose,rgb=rgb,quality=q,depth_path=args.dataset/origin['depth']))
candidate_scores=[]
for index,view in enumerate(views):
    pose=view['pose'];camera=(center-pose[:3,3])@pose[:3,:3];z=camera[:,2];u=np.rint(camera[:,0]*kd['fx']/np.maximum(z,.01)+kd['ppx']).astype(int);v=np.rint(camera[:,1]*kd['fy']/np.maximum(z,.01)+kd['ppy']).astype(int)
    valid=(z>.3)&(u>=3)&(v>=3)&(u<kd['width']-3)&(v<kd['height']-3);ids=np.flatnonzero(valid)
    depth=cv2.imread(str(view['depth_path']),-1).astype(float)*.001;measured=depth[v[ids],u[ids]];error=abs(measured-z[ids]);agreement=(measured>.3)&(error<.4)
    direction=pose[:3,3]-center[ids];distance=np.linalg.norm(direction,axis=1);cosine=np.abs(np.sum(normal[ids]*direction,axis=1))/np.maximum(distance,1e-8)
    candidate=cosine**3/(.2+distance**2)*np.sqrt(min(2.,view['quality']/max(1,np.median(quality))))*np.exp(-error**2/(2*.12**2));candidate[~agreement]=0
    update=candidate>score[ids];chosen=ids[update];score[chosen]=candidate[update];best[chosen]=index
    if args.smooth_seams:
        scores=np.zeros(len(faces),np.float32);scores[ids]=candidate;candidate_scores.append(scores)
    if index%25==0:print('texture cameras',index,flush=True)
seam_stats={}
if args.smooth_seams:
    # 同一小片表面尽量使用相近照片，减轻逐三角面跳变；不改变几何或补空洞。
    adjacent=trimesh.Trimesh(vertices,faces,process=False).face_adjacency
    before=int(np.sum(best[adjacent[:,0]]!=best[adjacent[:,1]]));table=np.asarray(candidate_scores)
    src=np.r_[adjacent[:,0],adjacent[:,1]];dst=np.r_[adjacent[:,1],adjacent[:,0]];order=np.argsort(src,kind='stable');src=src[order];dst=dst[order]
    counts=np.bincount(src,minlength=len(faces));slots=np.arange(len(src))-np.repeat(np.cumsum(counts)-counts,counts)
    neighbors=np.repeat(np.arange(len(faces))[:,None],3,axis=1);neighbors[src,slots]=dst
    for _ in range(12):
        neighbor_labels=best[neighbors];candidates=np.column_stack((best,neighbor_labels));safe=np.maximum(candidates,0)
        candidate_score=table[safe,np.arange(len(faces))[:,None]]
        cost=-np.log(np.maximum(candidate_score,1e-15)/np.maximum(score[:,None],1e-15))+1.2*np.sum(candidates[:,:,None]!=neighbor_labels[:,None,:],axis=2)
        cost[(candidates<0)|(candidate_score<=0)]=1e9
        updated=candidates[np.arange(len(faces)),np.argmin(cost,axis=1)];updated[score<=0]=-1
        if np.array_equal(updated,best):break
        best=updated
    seam_stats=dict(before_adjacent_source_changes=before,after_adjacent_source_changes=int(np.sum(best[adjacent[:,0]]!=best[adjacent[:,1]])))
scene=trimesh.Scene();root_transform=np.eye(4);root_transform[:3,:3]=[[1,0,0],[0,0,1],[0,-1,0]]
parts=[]
for index in [-1]+list(range(len(views))):
    selected=np.flatnonzero(best==index)
    if not len(selected):continue
    old,inverse=np.unique(faces[selected].ravel(),return_inverse=True);points=vertices[old];triangles=inverse.reshape(-1,3)
    if index<0:
        color=np.clip(np.asarray(mesh.vertex_colors)[old]*255,0,255).astype(np.uint8);part=trimesh.Trimesh(points,triangles,vertex_colors=color,process=False)
    else:
        view=views[index];pose=view['pose'];camera=(points-pose[:3,3])@pose[:3,:3];uv=np.column_stack(((camera[:,0]*kn['fx']/camera[:,2]+kn['ppx'])/kn['width'],1-(camera[:,1]*kn['fy']/camera[:,2]+kn['ppy'])/kn['height']));uv=np.clip(uv,0,1)
        image=Image.fromarray(view['rgb'][:,:,::-1]);visual=trimesh.visual.texture.TextureVisuals(uv=uv,image=image)
        part=trimesh.Trimesh(points,triangles,visual=visual,process=False);parts.append(dict(source=view['record']['stem'],triangles=len(selected)))
    scene.add_geometry(part,node_name='photo_'+str(index),transform=root_transform)
scene.export(str(args.output/'textured.glb'))
report=dict(triangles=len(faces),textured_triangles=int(np.sum(best>=0)),source_views=len(views),seconds=time.monotonic()-start,parts=parts,
    seam_smoothing=args.smooth_seams,seam_stats=seam_stats,
    gltf_from_world=root_transform.tolist(),first_camera=views[0]['pose'].tolist(),
    statement='只把真实照片映射到已生成的固定网格，未改善测量误差；未被照片覆盖的面保留原颜色。glTF为Y向上，查看器逆变换回原世界坐标')
(args.output/'texture.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print({k:v for k,v in report.items() if k!='parts'},flush=True)

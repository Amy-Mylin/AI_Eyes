"""用训练表面作受视觉先验限制的点到面小幅校正；不在退化方向凭空补位移。"""
from pathlib import Path
import argparse,json,time
from connected_rgbd import frames,prepare,np,o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation,Slerp

parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path);parser.add_argument('dataset',type=Path);parser.add_argument('poses',type=Path);parser.add_argument('surface',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
meta=json.loads((args.dataset/'metadata.json').read_text());values=np.loadtxt(args.poses);stamps=values[:,0];keys={}
for index,record in enumerate(meta['records']):
    if index%10:continue
    slot=int(np.argmin(abs(stamps-record['stamp_s'])))
    if abs(stamps[slot]-record['stamp_s'])>2e-6:continue
    row=values[slot];p=np.eye(4);p[:3,:3]=Rotation.from_quat(row[4:8]).as_matrix();p[:3,3]=row[1:4];keys[record['frame']]=dict(pose=p,stamp=record['stamp_s'],slot=len(keys))
target=o3d.io.read_point_cloud(str(args.surface));target=target.voxel_down_sample(.055)
if not target.has_normals():target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.16,max_nn=24))
target.normalize_normals();xyz=np.asarray(target.points);normals=np.asarray(target.normals);tree=cKDTree(xyz);updated=[];reports=[];lever=2.
prior=np.diag(np.array([.03/.12]*3+[.03/(lever*.05)]*3)**2)
for frame,_ in frames(args.capture.resolve()):
    if frame.frame_id not in keys:continue
    info=keys[frame.frame_id];base=info['pose'];pose=base.copy();view=prepare(frame,640);zmap=view['raw_depth'];k=view['k']
    y,x=np.nonzero((zmap[::3,::3]>.5)&(zmap[::3,::3]<5));y*=3;x*=3;z=zmap[y,x];local=np.column_stack(((x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z))
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(local);local=np.asarray(cloud.voxel_down_sample(.055).points)
    corrections=[];eigen=None;count=0
    for iteration in range(7):
        world=local@pose[:3,:3].T+pose[:3,3];distances,indices=tree.query(world,workers=1);valid=distances<.25
        if np.count_nonzero(valid)<400:break
        source=world[valid];matched=xyz[indices[valid]];n=normals[indices[valid]];r=np.sum((source-matched)*n,axis=1)
        weights=np.minimum(1.,.06/np.maximum(abs(r),1e-8));j=np.column_stack((n,np.cross(source-pose[:3,3],n)/lever))
        h=(j.T*weights)@j/len(j);gradient=(j.T@(weights*r))/len(j);eigen=np.linalg.eigvalsh(h)
        total=np.r_[pose[:3,3]-base[:3,3],Rotation.from_matrix(pose[:3,:3]@base[:3,:3].T).as_rotvec()*lever]
        step=np.linalg.solve(h+prior,-gradient-prior@total)
        if np.linalg.norm(total[:3]+step[:3])>.25 or np.linalg.norm(total[3:]+step[3:])/lever>np.radians(6):break
        pose[:3,:3]=Rotation.from_rotvec(step[3:]/lever).as_matrix()@pose[:3,:3];pose[:3,3]+=step[:3];count=len(j);corrections.append(float(np.linalg.norm(step)))
        if np.linalg.norm(step)<1e-4:break
    updated.append(dict(stamp=info['stamp'],base=base,pose=pose))
    reports.append(dict(frame=frame.frame_id,correspondences=count,translation_m=float(np.linalg.norm(pose[:3,3]-base[:3,3])),
        rotation_deg=float(Rotation.from_matrix(pose[:3,:3]@base[:3,:3].T).magnitude()*180/np.pi),eigenvalues=None if eigen is None else eigen.tolist()))
    if len(updated)%40==0:print('surface corrections',len(updated),flush=True)
updated.sort(key=lambda r:r['stamp']);times=np.array([r['stamp'] for r in updated]);correction=np.array([r['pose']@np.linalg.inv(r['base']) for r in updated]);slerp=Slerp(times,Rotation.from_matrix(correction[:,:3,:3]));result=[]
for row in values:
    p=np.eye(4);p[:3,:3]=Rotation.from_quat(row[4:8]).as_matrix();p[:3,3]=row[1:4];t=np.clip(row[0],times[0],times[-1]);c=np.eye(4);c[:3,:3]=slerp([t]).as_matrix()[0];c[:3,3]=[np.interp(t,times,correction[:,i,3]) for i in range(3)];p=c@p
    result.append([row[0],*p[:3,3],*Rotation.from_matrix(p[:3,:3]).as_quat(),int(row[8])])
np.savetxt(args.output/'camera_poses.txt',np.array(result),fmt=['%.6f']+['%.9f']*7+['%d'],header='timestamp x y z qx qy qz qw id')
(args.output/'report.json').write_text(json.dumps(dict(keys=len(updated),seconds=time.monotonic()-start,corrections=reports,
    statement='仅使用融合训练帧及训练表面；需同一批未融合的原始深度复验后选择，不因拟合更小直接采用'),ensure_ascii=False,indent=2))
print('done',len(updated),time.monotonic()-start,flush=True)

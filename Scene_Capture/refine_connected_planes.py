"""以多次观察到的实测平面校正已连接机位；切向不可观测方向保留视觉先验。"""
from pathlib import Path
import argparse,json,time
from connected_rgbd import frames,prepare,np,o3d
from scipy.spatial.transform import Rotation,Slerp
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path);parser.add_argument('dataset',type=Path);parser.add_argument('poses',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();o3d.utility.random.seed(42)
meta=json.loads((args.dataset/'metadata.json').read_text());values=np.loadtxt(args.poses);pose_by_id={int(r[8]):r for r in values};stamps=values[:,0]
keys={}
for index,record in enumerate(meta['records']):
    if index%10:continue
    slot=int(np.argmin(abs(stamps-record['stamp_s'])))
    if abs(stamps[slot]-record['stamp_s'])>2e-6:continue
    r=values[slot];p=np.eye(4);p[:3,:3]=Rotation.from_quat(r[4:8]).as_matrix();p[:3,3]=r[1:4];keys[record['frame']]=dict(slot=len(keys),pose=p,stamp=record['stamp_s'])
observations=[];clusters=[]
for frame,_ in frames(args.capture.resolve()):
    if frame.frame_id not in keys:continue
    info=keys[frame.frame_id];view=prepare(frame,640);depth=view['raw_depth'];k=view['k'];y,x=np.nonzero((depth[::2,::2]>.4)&(depth[::2,::2]<5));y*=2;x*=2;z=depth[y,x]
    xyz=np.column_stack(((x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z));cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz);cloud=cloud.voxel_down_sample(.035)
    pose=info['pose'];initial_count=len(cloud.points)
    for _ in range(4):
        if len(cloud.points)<800:break
        plane,indices=cloud.segment_plane(distance_threshold=.025,ransac_n=3,num_iterations=120)
        if len(indices)<max(500,initial_count*.05):break
        points=np.asarray(cloud.points)[indices];cloud=cloud.select_by_index(indices,invert=True)
        n=np.array(plane[:3]);n/=np.linalg.norm(n);d=float(plane[3])/np.linalg.norm(plane[:3])
        covariance=np.linalg.eigvalsh(np.cov(points.T));area=np.sqrt(max(0,covariance[1]*covariance[2]))*12
        if area<.4:continue
        world_n=pose[:3,:3]@n;world_d=d-world_n@pose[:3,3]
        sign=1 if world_n[np.argmax(abs(world_n))]>0 else -1;n*=sign;d*=sign;world_n*=sign;world_d*=sign
        candidates=[]
        for j,cluster in enumerate(clusters):
            angle=np.degrees(np.arccos(np.clip(world_n@cluster['n'],-1,1)));delta=abs(world_d-cluster['d'])
            if angle<12 and delta<.4:candidates.append((angle/12+delta/.4,j))
        if candidates:j=min(candidates)[1]
        else:j=len(clusters);clusters.append(dict(n=world_n.copy(),d=world_d,count=0))
        cluster=clusters[j];weight=1/(cluster['count']+1);cluster['n']=(1-weight)*cluster['n']+weight*world_n;cluster['n']/=np.linalg.norm(cluster['n']);cluster['d']=(1-weight)*cluster['d']+weight*world_d;cluster['count']+=1
        observations.append(dict(camera=info['slot'],cluster=j,n=n,d=d,area=float(area),support=len(indices),frame=frame.frame_id))
    if info['slot']%40==0:print('planes',info['slot'],len(observations),len(clusters),flush=True)
good={j for j,cluster in enumerate(clusters) if cluster['count']>=4};renumber={j:i for i,j in enumerate(sorted(good))}
observations=[dict(row,cluster=renumber[row['cluster']]) for row in observations if row['cluster'] in good]
clusters=[clusters[j] for j in sorted(good)];ordered=sorted(keys.values(),key=lambda info:info['slot']);base=np.array([i['pose'] for i in ordered]);times=np.array([i['stamp'] for i in ordered]);ncam=len(base);nplane=len(clusters)
normals=np.array([c['n'] for c in clusters]);offsets=np.array([c['d'] for c in clusters]);tangents=[]
for n in normals:
    axis=np.eye(3)[np.argmin(abs(n))];first=np.cross(n,axis);first/=np.linalg.norm(first);tangents.append(np.column_stack((first,np.cross(n,first))))
tangents=np.array(tangents);cams=np.array([r['camera'] for r in observations]);groups=np.array([r['cluster'] for r in observations]);local_n=np.array([r['n'] for r in observations]);local_d=np.array([r['d'] for r in observations])
def decode(x):
    change=np.zeros((ncam,6));change[1:]=x[:(ncam-1)*6].reshape(-1,6);delta=np.tile(np.eye(4),(ncam,1,1));delta[:,:3,:3]=Rotation.from_rotvec(change[:,3:]).as_matrix();delta[:,:3,3]=change[:,:3];poses=base@delta
    params=x[(ncam-1)*6:].reshape(-1,3);n=normals+np.einsum('ijk,ik->ij',tangents,params[:,:2]);n/=np.linalg.norm(n,axis=1,keepdims=True);d=offsets+params[:,2]
    return poses,n,d,change
def residual(x):
    p,n,d,change=decode(x);pred=np.einsum('ijk,ik->ij',p[cams,:3,:3],local_n);pred_d=local_d-np.sum(pred*p[cams,:3,3],axis=1)
    plane=np.column_stack(((pred-n[groups])/.014,(pred_d-d[groups])/.025)).ravel()
    prior=(change[1:]/[.12,.12,.12,.05,.05,.05]).ravel()
    smooth=((change[1:]-change[:-1])/[.04,.04,.04,.018,.018,.018]).ravel()
    return np.r_[plane,prior,smooth]
count=len(observations);size=(ncam-1)*6+nplane*3;sparsity=lil_matrix((count*4+(ncam-1)*12,size),dtype=int)
for i,(camera,plane) in enumerate(zip(cams,groups)):
    if camera:sparsity[i*4:i*4+4,(camera-1)*6:camera*6]=1
    sparsity[i*4:i*4+4,(ncam-1)*6+plane*3:(ncam-1)*6+plane*3+3]=1
for i in range(1,ncam):
    row=count*4+(i-1)*6;sparsity[row:row+6,(i-1)*6:i*6]=1
    row=count*4+(ncam-1)*6+(i-1)*6;sparsity[row:row+6,(i-1)*6:i*6]=1
    if i>1:sparsity[row:row+6,(i-2)*6:(i-1)*6]=1
solution=least_squares(residual,np.zeros(size),jac_sparsity=sparsity.tocsr(),loss='soft_l1',max_nfev=90,verbose=0)
adjusted,n,d,change=decode(solution.x);correction=adjusted@np.linalg.inv(base);slerp=Slerp(times,Rotation.from_matrix(correction[:,:3,:3]));result=[]
for row in values:
    stamp=float(row[0]);p=np.eye(4);p[:3,:3]=Rotation.from_quat(row[4:8]).as_matrix();p[:3,3]=row[1:4]
    t=np.clip(stamp,times[0],times[-1]);c=np.eye(4);c[:3,:3]=slerp([t]).as_matrix()[0];c[:3,3]=[np.interp(t,times,correction[:,axis,3]) for axis in range(3)];p=c@p
    result.append([stamp,*p[:3,3],*Rotation.from_matrix(p[:3,:3]).as_quat(),int(row[8])])
np.savetxt(args.output/'camera_poses.txt',np.array(result),fmt=['%.6f']+['%.9f']*7+['%d'],header='timestamp x y z qx qy qz qw id')
report=dict(cameras=ncam,plane_landmarks=nplane,observations=len(observations),solver_success=bool(solution.success),nfev=solution.nfev,
    cost=float(solution.cost),max_camera_correction_m=float(np.max(np.linalg.norm(change[:,:3],axis=1))),seconds=time.monotonic()-start,
    initial_plane_residual_p50_p90=np.percentile(abs(residual(np.zeros(size))[:count*4].reshape(-1,4)[:,3])*.025,[50,90]).tolist(),
    final_plane_residual_p50_p90=np.percentile(abs(residual(solution.x)[:count*4].reshape(-1,4)[:,3])*.025,[50,90]).tolist(),
    statement='平面关联和视觉先验的实验校正；只能在留出原始深度改善且未损覆盖后采用，不以拟合残差自证精度')
(args.output/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(report,flush=True)

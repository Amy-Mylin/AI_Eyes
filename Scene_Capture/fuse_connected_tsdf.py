"""明确保留未融合帧，以原始有效深度检验同坐标表面；不使用补孔深度作真值。"""
from pathlib import Path
import argparse,json,time
from connected_rgbd import frames,prepare,np,cv2,o3d
from scipy.spatial.transform import Rotation

parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path);parser.add_argument('dataset',type=Path)
parser.add_argument('poses',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--voxel',type=float,default=.04)
parser.add_argument('--stride',type=int,default=5);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
metadata=json.loads((args.dataset/'metadata.json').read_text());pose_rows=np.loadtxt(args.poses);pose_stamps=pose_rows[:,0]
if Path(metadata['source']).resolve()!=args.capture.resolve():raise ValueError('注册输入和原录像路径不符')
if len(set(pose_stamps))!=len(pose_stamps):raise ValueError('导出机位时间重复')
pose_by_frame={}
matched_slots=set()
for index,record in enumerate(metadata['records']):
    slot=int(np.argmin(abs(pose_stamps-record['stamp_s'])))
    if abs(pose_stamps[slot]-record['stamp_s'])>2e-6:continue
    row=pose_rows[slot];pose=np.eye(4);pose[:3,:3]=Rotation.from_quat(row[4:8]).as_matrix();pose[:3,3]=row[1:4]
    if slot in matched_slots:raise ValueError('多个登记帧对应同一导出机位')
    matched_slots.add(slot)
    pose_by_frame[record['frame']]=dict(index=index,pose=pose,node=int(row[8]))
if len(matched_slots)!=len(pose_rows):raise ValueError('导出机位未能逐一对应登记输入')
registered={record['frame']:record for record in metadata['records']}
train={frame for frame,info in pose_by_frame.items() if info['index']%args.stride==0}
available=[frame for frame,info in pose_by_frame.items() if frame not in train]
held={available[i] for i in np.linspace(0,len(available)-1,min(36,len(available))).astype(int)}
volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=args.voxel,sdf_trunc=args.voxel*3,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
held_views=[];used=[];seen=set();start=time.monotonic()
for count,(frame,_) in enumerate(frames(args.capture.resolve())):
    if frame.frame_id not in train and frame.frame_id not in held:continue
    view=prepare(frame,metadata['color']['width']);info=pose_by_frame[frame.frame_id]
    record=registered[frame.frame_id]
    if abs(frame.rgb_timestamp_ms/1000-record['stamp_s'])>2e-6:raise ValueError('原录像帧时间与登记输入不符')
    if any(abs(view['k'][key]-metadata['color'][key])>1e-6 for key in ('width','height','fx','fy','ppx','ppy')):raise ValueError('原录像标定与登记输入不符')
    seen.add(frame.frame_id)
    if frame.frame_id in held:held_views.append((frame.frame_id,view,info['pose']));continue
    k=view['k'];depth=np.where((view['raw_depth']>.25)&(view['raw_depth']<6),view['raw_depth'],0).astype(np.float32)
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(view['color']),o3d.geometry.Image(depth),depth_scale=1.,depth_trunc=6.,convert_rgb_to_intensity=False)
    intr=o3d.camera.PinholeCameraIntrinsic(k['width'],k['height'],k['fx'],k['fy'],k['ppx'],k['ppy'])
    volume.integrate(rgbd,intr,np.linalg.inv(info['pose']));used.append(frame.frame_id)
    if len(used)%50==0:print('fused',len(used),flush=True)
if seen!=train|held:raise ValueError('原录像缺少待融合或待检查的登记帧')
mesh=volume.extract_triangle_mesh();mesh.compute_vertex_normals();o3d.io.write_triangle_mesh(str(args.output/'surface.ply'),mesh)
o3d.io.write_triangle_mesh(str(args.output/'surface.glb'),mesh)
cloud=volume.extract_point_cloud();o3d.io.write_point_cloud(str(args.output/'surface-cloud.ply'),cloud)
scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
results=[]
for frame,view,pose in held_views:
    k=view['k'];intr=np.array([[k['fx'],0,k['ppx']],[0,k['fy'],k['ppy']],[0,0,1]])
    rays=scene.create_rays_pinhole(intr,np.linalg.inv(pose),k['width'],k['height']);hit=scene.cast_rays(rays)['t_hit'].numpy()
    ray=rays.numpy();finite=np.isfinite(hit)
    world=ray[:,:,:3]+ray[:,:,3:]*np.where(finite,hit,0)[:,:,None]
    predicted=((world-pose[:3,3])@pose[:3,:3])[:,:,2]
    measured=view['raw_depth'];valid=(measured>.25)&(measured<6);common=valid&finite&(predicted>.25)
    error=np.abs(predicted[common]-measured[common]);signed=predicted[common]-measured[common]
    result=dict(frame=frame,valid_raw_pixels=int(valid.sum()),coverage=float(common.sum()/max(1,valid.sum())),
        depth_mae_m=float(np.mean(error)) if len(error) else None,depth_p50_p90_m=np.percentile(error,[50,90]).tolist() if len(error) else None,
        near_intrusion_gt20cm=float(np.mean(signed<-.2)) if len(error) else None,far_gt20cm=float(np.mean(signed>.2)) if len(error) else None)
    results.append(result)
    if len(results) in (1,12,24,36):print(result,flush=True)
summary=dict(source=str(args.capture),estimated_poses=len(pose_by_frame),fused_frames=len(used),held_out_frames=len(results),
    vertices=len(mesh.vertices),triangles=len(mesh.triangles),seconds=time.monotonic()-start,voxel_m=args.voxel,camera_calls=0,
    fused_frame_ids=used,held_out=results,statement='保留帧未进入表面融合；机位估计仍使用同源RGB-D，非独立量具真值。主指标只算原始有效深度，补孔不作真值')
summary['median_held_out_coverage']=float(np.median([r['coverage'] for r in results]))
summary['summary']={key:float(np.median([r[key] for r in results if r[key] is not None])) for key in ('coverage','depth_mae_m','near_intrusion_gt20cm','far_gt20cm')}
summary['summary']['median_frame_depth_p90_m']=float(np.median([r['depth_p50_p90_m'][1] for r in results if r['depth_p50_p90_m']]))
(args.output/'validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
print({k:v for k,v in summary.items() if k not in ('held_out','fused_frame_ids')},flush=True)

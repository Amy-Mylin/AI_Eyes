"""用未参与融合的真实深度图，对照重建表面交点的距离误差。"""
import numpy as np
import open3d as o3d


def raycheck(mesh,held,poses):
    scene=o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    results=[]
    for n,depth,k in held:
        pose=poses[n]
        K=np.float64([[k['fx'],0,k['ppx']],[0,k['fy'],k['ppy']],[0,0,1]])
        rays=scene.create_rays_pinhole(K,np.linalg.inv(pose),k['width'],k['height'])
        hit=scene.cast_rays(rays)['t_hit'].numpy();valid=(depth>.25)&(depth<6)
        finite=np.isfinite(hit);arr=rays.numpy()
        xyz=arr[:,:,:3]+arr[:,:,3:]*np.where(finite,hit,0)[:,:,None]
        predicted=((xyz-pose[:3,3])@pose[:3,:3])[:,:,2]
        common=valid&finite&(predicted>.25);errors=predicted[common]-depth[common];total=max(1,int(valid.sum()))
        row={'frame':n,'coverage':float(common.sum()/total),'common_pixels':int(common.sum()),
             'accurate_10cm_coverage':float(np.count_nonzero(abs(errors)<=.10)/total),
             'accurate_20cm_coverage':float(np.count_nonzero(abs(errors)<=.20)/total),
             'mae_m':None,'p90_m':None,'near_20cm':None,'far_20cm':None}
        if len(errors)>=100:
            row.update(mae_m=float(np.mean(abs(errors))),p90_m=float(np.percentile(abs(errors),90)),
                       near_20cm=float(np.mean(errors<-.2)),far_20cm=float(np.mean(errors>.2)))
        results.append(row)
    return {'per_view':results}

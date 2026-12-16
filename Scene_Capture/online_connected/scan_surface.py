"""用已结束扫描的真实深度和最终机位，在盒端生成可编辑表面。"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import open3d as o3d


def volume(voxel):
    return o3d.t.geometry.VoxelBlockGrid(
        attr_names=('tsdf','weight','color'),
        attr_dtypes=(o3d.core.float32,o3d.core.float32,o3d.core.float32),
        attr_channels=(1,1,3),voxel_size=voxel,block_resolution=16,
        block_count=2000,device=o3d.core.Device('CPU:0'))


def integrate(grid,color,depth,intrinsics,pose):
    matrix=np.array([[intrinsics['fx'],0,intrinsics['ppx']],
                     [0,intrinsics['fy'],intrinsics['ppy']],[0,0,1]],np.float64)
    intrinsic=o3d.core.Tensor(matrix)
    extrinsic=o3d.core.Tensor(np.linalg.inv(pose))
    millimeters=np.rint(np.where((depth>.25)&(depth<6),depth,0)*1000).astype(np.uint16)
    depth_image=o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(millimeters)))
    color_image=o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(color[:,:,::-1])))
    blocks=grid.compute_unique_block_coordinates(depth_image,intrinsic,extrinsic,1000.,6.)
    grid.integrate(blocks,depth_image,color_image,intrinsic,intrinsic,extrinsic,1000.,6.)


def plane_check():
    grid=volume(.04)
    depth=np.full((120,160),2.,np.float32)
    color=np.zeros((120,160,3),np.uint8);color[:,:,2]=255
    intrinsics=dict(fx=120.,fy=120.,ppx=80.,ppy=60.)
    for _ in range(4):integrate(grid,color,depth,intrinsics,np.eye(4))
    mesh=grid.extract_triangle_mesh(weight_threshold=2.).to_legacy()
    points=np.asarray(mesh.vertices)
    assert len(points)>1000,'2米平面未生成足够表面'
    error=float(np.max(abs(points[:,2]-2.)))
    assert error<.001,'2米平面尺度不符'
    rgb=np.asarray(mesh.vertex_colors)
    assert rgb[:,0].mean()>.95 and rgb[:,1:].max()<.01,'颜色通道不符'
    return dict(open3d=o3d.__version__,vertices=len(points),max_plane_error_m=error)


def build_surface(folder,voxel):
    from scan_session import registered_frame,atomic_json
    from box_recorded_frames import recorded_frames
    folder=Path(folder)
    summary=json.loads((folder/'summary.json').read_text())
    if summary['phase']!='finished':raise ValueError('扫描尚未结束，不读取正在写入的原片')
    graph=json.loads((folder/'graph.json').read_text())
    poses={int(node):np.array(values,np.float64).reshape(4,4) for node,values in graph['poses']}
    source=folder if (folder/'room_rgbd.db3').exists() else Path(summary['source_capture'])
    storage=cv2.FileStorage(str(folder/'registered-calibration.yaml'),cv2.FILE_STORAGE_READ)
    width=int(storage.getNode('width').real());storage.release()
    grid=volume(voxel)
    used=[];start=time.monotonic()
    if summary['mode']=='shared_replay':
        from shared_capture import shared_frames
        frames=shared_frames(source,'/home/mylin/Downloads/peizhi/classroom_scan/sdk-calibration-045322072127-640x480.json')
    else:
        frames=recorded_frames(source,full=True,frame_ids=set(poses))
    for frame,_ in frames:
        number=int(frame.frame_id)
        if number not in poses:continue
        if abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms)>40:
            raise ValueError('最终机位对应的彩深时间差超过40毫秒')
        color,depth,intrinsics=registered_frame(frame,width)
        integrate(grid,color,depth,intrinsics,poses[number]);used.append(number)
    if set(used)!=set(poses):raise ValueError('最终机位未逐一对应到已保存原片')
    mesh=grid.extract_triangle_mesh(weight_threshold=2.).to_legacy()
    mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles()
    original_triangles=len(mesh.triangles)
    if original_triangles>180000:mesh=mesh.simplify_quadric_decimation(180000)
    mesh.compute_vertex_normals()
    if len(mesh.triangles)<100:raise ValueError('融合表面为空或不足')
    temporary=folder/'surface.partial.ply'
    if not o3d.io.write_triangle_mesh(str(temporary),mesh):raise IOError('表面写入失败')
    temporary.replace(folder/'surface.ply')
    result=dict(phase='finished',source=str(source),frames=len(used),voxel_m=voxel,
                vertices=len(mesh.vertices),triangles=len(mesh.triangles),
                original_triangles=original_triangles,seconds=time.monotonic()-start,
                open3d=o3d.__version__,source_node_ids=used)
    atomic_json(folder/'surface-state.json',result)
    graph['surface']='surface.ply';graph['surface_revision']=1
    atomic_json(folder/'graph.json',graph)
    print(json.dumps({key:value for key,value in result.items() if key!='source_node_ids'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?')
    parser.add_argument('--voxel',type=float,default=.02)
    parser.add_argument('--plane-check',action='store_true')
    args=parser.parse_args()
    if args.plane_check:print(json.dumps(plane_check()),flush=True)
    else:
        from scan_session import atomic_json
        atomic_json(args.folder/'surface-state.json',dict(phase='running'))
        try:build_surface(args.folder,args.voxel)
        except Exception as error:
            atomic_json(args.folder/'surface-state.json',dict(phase='error',message=str(error)))
            raise

"""复用原生照片贴到固定表面，保留真实纹理和原有几何。"""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scan_session import HERE,registered_frame,atomic_json
from box_recorded_frames import recorded_frames

parser=argparse.ArgumentParser()
parser.add_argument('folder',type=Path)
parser.add_argument('--coverage-views',type=int,default=0)
args=parser.parse_args()
folder=args.folder.resolve();start=time.monotonic()
try:
    graph=json.loads((folder/'graph.json').read_text())
    summary=json.loads((folder/'summary.json').read_text())
    source=folder if (folder/'room_rgbd.db3').exists() else Path(summary['source_capture'])
    poses={int(node):np.array(matrix).reshape(4,4) for node,matrix in graph['poses']}
    numbers=sorted(poses)
    work=folder/'texture-input';work.mkdir(exist_ok=True)
    native=work/'native';detail=native/'detail-frames';detail.mkdir(parents=True,exist_ok=True)
    dataset=work/'registered';(dataset/'depth').mkdir(parents=True,exist_ok=True)
    storage=cv2.FileStorage(str(folder/'registered-calibration.yaml'),cv2.FILE_STORAGE_READ)
    width=int(storage.getNode('width').real());storage.release()
    def input_views(ids):
        if summary['mode']=='shared_replay':
            from shared_capture import shared_frames
            return shared_frames(source,'/home/mylin/Downloads/peizhi/classroom_scan/sdk-calibration-045322072127-640x480.json',frame_ids=ids)
        return recorded_frames(source,full=True,frame_ids=ids)
    selected={numbers[index] for index in np.linspace(0,len(numbers)-1,min(12,len(numbers))).astype(int)}
    selection=None
    if args.coverage_views:
        import open3d as o3d
        from coverage_photos import sample_surface,supported_faces,select_views
        candidates={numbers[i] for i in np.linspace(0,len(numbers)-1,min(96,len(numbers))).astype(int)}
        candidates.update(selected)
        mesh=o3d.io.read_triangle_mesh(str(folder/'surface.ply'))
        surface=sample_surface(mesh)
        scores={}
        for frame,_ in input_views(candidates):
            number=int(frame.frame_id)
            if abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms)>40:continue
            color,depth,k=registered_frame(frame,width)
            scores[number]=supported_faces(color,depth,k,poses[number],surface)
        chosen,gains=select_views(scores,surface[2],min(32,args.coverage_views))
        selected=set(chosen)
        selection=dict(candidate_count=len(scores),chosen=chosen,marginal_gains=gains,
                       sampled_faces=len(surface[0]),max_photos=args.coverage_views)
    if len(selected)<2:raise ValueError('贴图可用机位不足')
    frames=input_views(selected)
    records=[];metadata=[];pose_rows=[]
    for frame,_ in frames:
        number=int(frame.frame_id)
        stem=str(number);stamp=frame.rgb_timestamp_ms/1000
        color,depth,k=registered_frame(frame,width)
        cv2.imwrite(str(detail/(stem+'-rgb.png')),frame.rgb)
        cv2.imwrite(str(dataset/'depth'/(stem+'.png')),np.rint(depth*1000).astype(np.uint16))
        records.append(dict(stem=stem,frame_id=number))
        metadata.append(dict(frame=str(number),stamp_s=stamp,depth='depth/'+stem+'.png'))
        pose=poses[number];pose_rows.append([stamp,*pose[:3,3],*Rotation.from_matrix(pose[:3,:3]).as_quat(),number])
        calibration=frame.calibration
    if len(records)!=len(selected):raise ValueError('原生照片与选定机位未逐一对应')
    (detail/'frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
    (native/'calibration.json').write_text(json.dumps(calibration))
    (dataset/'metadata.json').write_text(json.dumps(dict(color=k,records=metadata)))
    pose_file=work/'camera-poses.txt';np.savetxt(pose_file,pose_rows,fmt='%.12f')
    output=folder/'texture-fit'
    if output.exists():
        if output.resolve().parent!=folder:raise ValueError('贴图缓存路径超出当前扫描目录')
        shutil.rmtree(output)
    command=[sys.executable,str(HERE/'texture_connected_mesh.py'),str(folder/'surface.ply'),str(native),str(dataset),str(pose_file),str(output),'--smooth-seams']
    subprocess.run(command,check=True)
    temporary=folder/'textured.partial.glb';shutil.copyfile(output/'textured.glb',temporary);temporary.replace(folder/'textured.glb')
    graph=json.loads((folder/'graph.json').read_text());graph['textured']='textured.glb';atomic_json(folder/'graph.json',graph)
    result=dict(phase='finished',views=len(records),seconds=time.monotonic()-start,bytes=(folder/'textured.glb').stat().st_size,source=str(source),selection=selection)
    atomic_json(folder/'texture-state.json',result);print(json.dumps(result),flush=True)
except Exception as error:
    atomic_json(folder/'texture-state.json',dict(phase='error',message=str(error)))
    raise

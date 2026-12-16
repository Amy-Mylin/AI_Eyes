"""把既有录像变为已注册的毫米深度序列，供独立SLAM测试；不访问相机。"""
from pathlib import Path
import argparse,json,time
from connected_rgbd import frames,prepare,cv2,np

parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path);parser.add_argument('output',type=Path)
parser.add_argument('--width',type=int,default=640);parser.add_argument('--limit',type=int,default=0);args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
for name in ('rgb','depth'):(args.output/name).mkdir()
rows=[];start=time.monotonic()
for index,(frame,record) in enumerate(frames(args.capture.resolve(),args.limit)):
    if abs(frame.rgb_timestamp_ms-frame.depth_timestamp_ms)>40:continue
    view=prepare(frame,args.width);k=view['k'];stamp=frame.rgb_timestamp_ms/1000;name=f'{stamp:.6f}.png'
    color=args.output/'rgb'/name;depth=args.output/'depth'/name
    cv2.imwrite(str(color),view['frame'].rgb,[cv2.IMWRITE_PNG_COMPRESSION,1])
    clean=np.where(np.isfinite(view['depth'])&(view['depth']>.2)&(view['depth']<=6),view['depth'],0)
    cv2.imwrite(str(depth),np.rint(clean*1000).astype(np.uint16),[cv2.IMWRITE_PNG_COMPRESSION,1])
    rows.append(dict(index=index,frame=frame.frame_id,stamp_s=stamp,rgb='rgb/'+name,depth='depth/'+name,
        pair_delta_ms=frame.depth_timestamp_ms-frame.rgb_timestamp_ms,source_record=record))
    if index%100==0:print(index,flush=True)
matrix=np.array([[k['fx'],0,k['ppx']],[0,k['fy'],k['ppy']],[0,0,1]],float)
fs=cv2.FileStorage(str(args.output/'camera.yaml'),cv2.FILE_STORAGE_WRITE)
fs.write('camera_name','camera');fs.write('image_width',k['width']);fs.write('image_height',k['height'])
fs.write('camera_matrix',matrix);fs.write('distortion_model','plumb_bob');fs.write('distortion_coefficients',np.zeros((1,5)))
fs.write('rectification_matrix',np.eye(3));fs.write('projection_matrix',np.column_stack((matrix,np.zeros(3))));fs.release()
(args.output/'metadata.json').write_text(json.dumps(dict(source=str(args.capture.resolve()),frames=len(rows),color=k,
    depth_scale_m=.001,depth_geometry='color_aligned',camera_calls=0,seconds=time.monotonic()-start,records=rows),indent=2))
ini='\n'.join(['[Core]','Rtabmap\\WorkingDirectory='+args.output.resolve().as_posix(),
    '[Camera]','type=0','imgRate=0','mirroring=false','calibrationName='+(args.output/'camera.yaml').resolve().as_posix(),
    'localTransform=0 0 0 0 0 0','imageDecimation=1','rgbd\\driver=7','rgbd\\rgbdColorOnly=false',
    'RGBDImages\\path_rgb='+(args.output/'rgb').resolve().as_posix(),
    'RGBDImages\\path_depth='+(args.output/'depth').resolve().as_posix(),
    'RGBDImages\\scale=1','RGBDImages\\start_index=0','RGBDImages\\max_frames=0',
    'Images\\filenames_as_stamps=true','Images\\sync_stamps=false','Images\\stamps=',
    'Images\\bayerMode=0'])
(args.output/'record.ini').write_text(ini,encoding='utf8');print('exported',len(rows),'seconds',time.monotonic()-start,flush=True)

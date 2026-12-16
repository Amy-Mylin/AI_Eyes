"""已有真实RGB-D的稠密连接试验；不打开相机，不把失跟片段强行放入同一坐标。"""
from pathlib import Path
import argparse,json,sqlite3,time,sys,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','8')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Main_Control/route_navigation'))
from pc_cpu_policy import prefer_performance_cores
POLICY=prefer_performance_cores()
import cv2,numpy as np,open3d as o3d
from navigation import Frame,VisualMap
from box_depth_projection import color_depth_map


def calibration(folder):
    path=folder/'calibration.json'
    if not path.exists():path=folder/'capture.json'
    source=json.loads(path.read_text(encoding='utf8'))
    return {key:source[key] for key in ('color','depth','depth_to_color','depth_scale_m')}


def frames(folder,limit=0,stride=1):
    cal=calibration(folder)
    database=next((folder/name for name in ('room_rgbd.db3','source.db3') if (folder/name).exists()),None)
    if database is None:
        records=[json.loads(line) for line in (folder/'detail-frames/frames.jsonl').read_text(encoding='utf8').splitlines()]
        for index,record in enumerate(records):
            if index%stride:continue
            if limit and index>=limit:break
            stem=record['stem'];rgb=cv2.imread(str(folder/'detail-frames'/(stem+'-rgb.png')));depth=cv2.imread(str(folder/'detail-frames'/(stem+'-depth.png')),-1)
            number=int(record['frame_id']);dn=int(record['depth_frame_id'])
            yield Frame(folder.name,'connected-replay','replay','rgbd',str(number),number,dn,record['rgb_t_ms'],record['depth_t_ms'],
                'timestamp_domain.system_time','timestamp_domain.system_time',rgb,depth,cal),record
        return
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
    try:
        topics={name:tid for tid,name in db.execute('select id,name from topics')}
        def messages(kind):
            prefix=next(name.rsplit('/',1)[0] for name in topics if name.endswith(kind+'_0/image/data'))
            data=list(db.execute('select id from messages where topic_id=? order by id',(topics[prefix+'/data'],)))
            metadata=list(db.execute('select data from messages where topic_id=? order by id',(topics[prefix+'/metadata'],)))
            if len(data)!=len(metadata):raise ValueError('录像数据与元数据数量不符')
            result={}
            for (mid,),(raw,) in zip(data,metadata):
                item=dict(part.split('=',1) for part in raw[8:-1].decode().split(';') if '=' in part)
                result[int(item['Frame number'])]=(float(item['timestamp']),mid)
            return result
        rgb=messages('Color');depth=messages('Depth');ds=np.array(sorted(depth));dt=np.array([depth[n][0] for n in ds])
        def image(mid,kind,dtype):
            blob=db.execute('select data from messages where id=?',(mid,)).fetchone()[0];k=cal[kind]
            shape=(k['height'],k['width'],3) if kind=='color' else (k['height'],k['width'])
            if len(blob)!=52+int(np.prod(shape))*np.dtype(dtype).itemsize:raise ValueError('原始图布局不符')
            return np.frombuffer(blob,dtype=dtype,offset=52).reshape(shape).copy()
        for index,number in enumerate(sorted(rgb)):
            if index%stride:continue
            if limit and index>=limit:break
            stamp,mid=rgb[number];dn=int(ds[np.argmin(np.abs(dt-stamp))]);d_stamp,dmid=depth[dn]
            yield Frame(folder.name,'connected-replay','replay','rgbd',str(number),number,dn,stamp,d_stamp,
                'timestamp_domain.system_time','timestamp_domain.system_time',image(mid,'color',np.uint8),image(dmid,'depth','<u2'),cal),{}
    finally:db.close()


def prepare(frame,width):
    from dataclasses import replace
    h,w=frame.rgb.shape[:2];ratio=min(1.,width/w);size=(round(w*ratio),round(h*ratio))
    k=frame.calibration['color'];ci=dict(k,width=size[0],height=size[1],fx=k['fx']*ratio,fy=k['fy']*ratio,
        ppx=(k['ppx']+.5)*ratio-.5,ppy=(k['ppy']+.5)*ratio-.5)
    small=replace(frame,rgb=cv2.resize(frame.rgb,size,interpolation=cv2.INTER_AREA),calibration=dict(frame.calibration,color=ci))
    depth=color_depth_map(small);raw_depth=depth
    near=cv2.erode(np.where(depth>0,depth,np.inf),np.ones((3,3),np.uint8));far=cv2.dilate(depth,np.ones((3,3),np.uint8))
    fill=(depth==0)&np.isfinite(near)&(near>.2)&(near<8)&(far>=near)&(far-near<.03+.01*far)
    depth=np.ascontiguousarray(np.where(fill,near,depth),np.float32)
    color=np.ascontiguousarray(small.rgb[:,:,::-1])
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(color),o3d.geometry.Image(depth),depth_scale=1.,depth_trunc=6.,convert_rgb_to_intensity=True)
    return dict(frame=small,depth=depth,raw_depth=raw_depth,color=color,rgbd=rgbd,k=ci)


def matrix_ok(transform):
    return transform.shape==(4,4) and np.isfinite(transform).all() and abs(np.linalg.det(transform[:3,:3])-1)<.001


def projection_quality(source,target,transform):
    z=source['depth'][::4,::4];y,x=np.nonzero((z>.25)&(z<6));z=z[y,x];x*=4;y*=4;k=source['k']
    points=np.column_stack(((x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z))@transform[:3,:3].T+transform[:3,3]
    positive=points[:,2]>.2;points=points[positive];x=x[positive];y=y[positive]
    if len(points)<100:return dict(overlap=0.,depth_inlier_fraction=0.,depth_rmse_m=999.,color_median=255.)
    u=np.rint(points[:,0]*k['fx']/points[:,2]+k['ppx']).astype(int);v=np.rint(points[:,1]*k['fy']/points[:,2]+k['ppy']).astype(int)
    inside=(u>=0)&(v>=0)&(u<k['width'])&(v<k['height']);u=u[inside];v=v[inside];p=points[inside]
    seen=target['depth'][v,u];valid=(seen>.25)&(seen<6)
    residual=np.abs(p[:,2]-seen);inlier=valid&(residual<.04+.01*seen)
    colors=np.abs(source['color'][y[inside],x[inside]].astype(float)-target['color'][v,u].astype(float)).mean(axis=1)
    return dict(overlap=float(np.mean(inside)),depth_inlier_fraction=float(np.sum(inlier)/max(1,len(points))),
        depth_rmse_m=float(np.sqrt(np.mean(residual[inlier]**2))) if np.any(inlier) else 999.,
        color_median=float(np.median(colors[inlier])) if np.any(inlier) else 255.)


def main(args):
    args.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(3)
    option=o3d.pipelines.odometry.OdometryOption();option.depth_diff_max=.07;option.depth_max=6.;option.depth_min=.25
    option.iteration_number_per_pyramid_level=o3d.utility.IntVector([30,20,10])
    previous=None;rows=[];trajectory=[];pose=np.eye(4);fragment=0;started=time.monotonic();last_motion=np.eye(4)
    old_visual=VisualMap(max_features=2200)
    with (args.output/'frames.jsonl').open('w',encoding='utf8') as log:
        for index,(native,record) in enumerate(frames(args.capture.resolve(),args.limit,args.stride)):
            current=prepare(native,args.width);k=current['k'];intr=o3d.camera.PinholeCameraIntrinsic(k['width'],k['height'],k['fx'],k['fy'],k['ppx'],k['ppy'])
            row=dict(frame=native.frame_id,stamp_ms=native.rgb_timestamp_ms,fragment=fragment)
            if previous is None:
                fragment+=1;pose=np.eye(4);row.update(state='anchor',fragment=fragment,T_world_camera=pose.tolist());previous=current
            else:
                init=last_motion if args.motion_init else np.eye(4)
                if record and previous.get('record') and record['epoch']==previous['record']['epoch']:
                    init=np.linalg.inv(np.array(record['T_epoch_camera']))@np.array(previous['record']['T_epoch_camera'])
                elif args.feature_init:
                    if 'features' not in previous:previous['features']=old_visual.features(previous['frame'])
                    current['features']=old_visual.features(current['frame'])
                    guess,_=old_visual.estimate(previous['features'],current['features'],current['frame'].calibration)
                    if guess is not None:init=guess
                tick=time.perf_counter();success,transform,information=o3d.pipelines.odometry.compute_rgbd_odometry(previous['rgbd'],current['rgbd'],intr,init,
                    o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),option)
                quality=projection_quality(previous,current,transform) if matrix_ok(transform) else dict(depth_inlier_fraction=0.,color_median=255.)
                angle=np.degrees(np.arccos(np.clip((np.trace(transform[:3,:3])-1)/2,-1,1))) if matrix_ok(transform) else 999.
                shift=np.linalg.norm(transform[:3,3]);elapsed=(native.rgb_timestamp_ms-previous['frame'].rgb_timestamp_ms)/1000
                accepted=bool(success and matrix_ok(transform) and shift<max(.25,elapsed*2) and angle<75 and quality['depth_inlier_fraction']>.4 and quality['color_median']<35)
                row.update(state='tracked' if accepted else 'lost',transform=transform.tolist(),success=success,quality=quality,
                    shift_m=float(shift),angle_deg=float(angle),processing_ms=(time.perf_counter()-tick)*1000,information_eigenvalues=np.linalg.eigvalsh(information).tolist())
                if accepted:
                    pose=pose@np.linalg.inv(transform);row['T_world_camera']=pose.tolist();previous=current;last_motion=transform
                elif elapsed>2:
                    previous=None;last_motion=np.eye(4)
            current['record']=record
            rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
            if row['state'] in ('anchor','tracked'):trajectory.append(dict(frame=native.frame_id,fragment=row['fragment'],T_world_camera=row['T_world_camera']))
            if index%50==0:print(index,row['state'],row['fragment'],flush=True)
    from collections import Counter
    summary=dict(source=str(args.capture),frames=len(rows),counts=Counter(r['state'] for r in rows),
        fragments=fragment,seconds=time.monotonic()-started,cpu_policy=POLICY,camera_calls=0,
        statement='试验结果尚需几何退化、反向闭合和完整场景检查，不以success作为通过')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2));(args.output/'trajectory.json').write_text(json.dumps(trajectory));print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--limit',type=int,default=0);parser.add_argument('--stride',type=int,default=1);parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--feature-init',action='store_true');parser.add_argument('--motion-init',action='store_true');main(parser.parse_args())

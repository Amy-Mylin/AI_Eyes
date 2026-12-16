"""盒端 RGB-D 增量高斯实验：深度更新中心与尺度，颜色用图像残差微调。"""
import argparse
import ctypes
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import box_rgbd_scan as inputs
from box_room_export import assemble, render_samples, save_joined_rooms,write_gaussians
from box_room_links import BackgroundRoomLinks
from box_recorded_frames import recorded_frames
from box_persistent_surface import PersistentSurface
from box_model_publisher import ModelPublisher
from box_return_observations import ReturnObservations,fuse_return_observations
from box_tracking_stream import TrackedFrame,TrackingStream
from navigation import LocalTracker, VisualMap, load_capture_frame
from box_depth_projection import color_depth_map,backend_counts
from box_paced_replay import PacedRecordedFrames

HERE=Path(__file__).resolve().parent
kernel=ctypes.CDLL(str(HERE/'splat.so')).splat
pointer=ctypes.c_void_p
kernel.argtypes=[ctypes.c_int,pointer,pointer,ctypes.c_int,ctypes.c_int,ctypes.c_int,pointer]

class ScanVisualMap(VisualMap):
    """仅在同一帧内复用原始深度投影，定位补孔后的深度不用于高斯融合。"""
    def __init__(self,hold_low_texture=False,feature_method='orb'):
        super().__init__()
        self.hold_low_texture=hold_low_texture
        if feature_method=='sift':
            self.orb=cv2.SIFT_create(nfeatures=1600)
            self.matcher=cv2.BFMatcher(cv2.NORM_L2)
    def project_depth(self,frame):
        self.depth_frame=frame
        self.depth_image=color_depth_map(frame)
        return self.depth_image

    def features(self,frame):
        features=super().features(frame)
        if self.hold_low_texture and len(features['uv'])<35:
            raise ValueError('scan_low_texture')
        return features


class ScanTracker(LocalTracker):
    """无纹理画面暂停地图；重新看见旧特征后沿已有参考系恢复。"""
    def update(self,frame,now_ms=None):
        pose=super().update(frame,now_ms)
        if pose.get('reason')=='invalid_calibration:scan_low_texture':
            pose['reason']='scan_low_texture'
        return pose

class GaussianMap:
    def __init__(self):
        self.index={}
        self.data=np.empty((0,8),np.float32)

    def integrate(self,frame,pose,depth=None):
        z=(color_depth_map(frame) if depth is None else depth)[::4,::4]
        y,x=np.nonzero((z>.25)&(z<4))
        k=frame.calibration['color']
        z=z[y,x];x*=4;y*=4
        xyz=np.column_stack(((x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z))
        world=xyz@pose[:3,:3].T+pose[:3,3]
        cells=np.floor(world/.012).astype(np.int32)
        _,at=np.unique(cells,axis=0,return_index=True)
        rows=np.column_stack((world,np.clip(3.5*z/k['fx'],.007,.035),frame.rgb[y,x],np.ones(len(x))))[at].astype(np.float32)
        ids=[]
        for key in map(tuple,cells[at]):
            if key not in self.index:self.index[key]=len(self.index)
            ids.append(self.index[key])
        if len(self.index)>len(self.data):
            self.data=np.vstack((self.data,np.zeros((len(self.index)-len(self.data),8),np.float32)))
        if not ids:return
        ids=np.array(ids);count=np.minimum(self.data[ids,7],24)+1
        self.data[ids,:7]+=(rows[:,:7]-self.data[ids,:7])/count[:,None]
        self.data[ids,7]=count

    def render(self,pose,k,target,fit=False,stride=1):
        h,w=target.shape[:2];sx=w/k['width'];sy=h/k['height']
        fx=k['fx']*sx;fy=k['fy']*sy
        data=self.data[::stride]
        pc=(data[:,:3]-pose[:3,3])@pose[:3,:3]
        ids=np.flatnonzero(pc[:,2]>.15)
        x,y,z=pc[ids].T;x=x/z;y=y/z
        u=(x*k['fx']+k['ppx']+.5)*sx-.5;v=(y*k['fy']+k['ppy']+.5)*sy-.5
        t=(data[ids,3]/z)**2
        xx=.25+t*fx**2*(1+x*x);yy=.25+t*fy**2*(1+y*y);xy=t*fx*fy*x*y
        det=xx*yy-xy**2;rx=3*np.sqrt(xx);ry=3*np.sqrt(yy)
        keep=np.flatnonzero((u+rx>=0)&(u-rx<w)&(v+ry>=0)&(v-ry<h))
        order=keep[np.argsort(z[keep])]
        params=np.ascontiguousarray(np.column_stack((u,v,yy/det,-xy/det,xx/det,rx,ry,data[ids,4:7]))[order],np.float32)
        image=np.zeros_like(target)
        cover=kernel(len(params),params.ctypes.data,target.ctypes.data,w,h,int(fit),image.ctypes.data)
        if cover<0:raise MemoryError('高斯合成缓冲分配失败')
        if fit:data[ids[order],4:7]=params[:,7:10]
        return image,cover/(w*h)

    def export(self,path):
        write_gaussians(self.data,path)

class DetailGaussianMap(GaussianMap):
    """历史表面与当前深度细节共同构成可导出的三维高斯。"""
    def __init__(self):
        self.index={}
        self.history=np.empty((0,8),np.float32)
        self.data=np.empty((0,8),np.float32)
        self.updates=0

    def fit_due(self):
        return self.updates%4==1

    @staticmethod
    def observed(frame,pose,zmap,step,radius):
        k=frame.calibration['color']
        z=zmap[::step,::step]
        y,x=np.nonzero((z>.25)&(z<4))
        z=z[y,x];x*=step;y*=step
        local=np.column_stack(((x-k['ppx'])*z/k['fx'],(y-k['ppy'])*z/k['fy'],z))
        xyz=local@pose[:3,:3].T+pose[:3,3]
        return np.column_stack((xyz,np.maximum(.0015,radius*z/k['fx']),frame.rgb[y,x],np.ones(len(z)))).astype(np.float32)

    def integrate(self,frame,pose,depth=None):
        self.updates+=1
        k=frame.calibration['color']
        if depth is None:depth=color_depth_map(frame)
        # 只填充有近邻且这些近邻深度一致的小孔，避免横跨前后景。
        kernel3=np.ones((3,3),np.uint8)
        near=cv2.erode(np.where(depth>0,depth,np.inf),kernel3)
        far=cv2.dilate(depth,kernel3)
        smooth_hole=(depth==0)&np.isfinite(near)&(far-near<.025+.015*far)
        filled=np.where(smooth_hole,near,depth)
        detail=self.observed(frame,pose,filled,2,1.45)
        coarse=self.observed(frame,pose,depth,6,4.8)
        cells=np.floor(coarse[:,:3]/.022).astype(np.int64)
        if np.any(np.abs(cells)>=524288):raise ValueError('local_map_out_of_range')
        cells+=524288
        keys=(cells[:,0]<<40)|(cells[:,1]<<20)|cells[:,2]
        unique,at=np.unique(keys,return_index=True)
        ids=np.array([self.index.setdefault(key,len(self.index)) for key in unique.tolist()],dtype=int)
        growth=len(self.index)-len(self.history)
        if growth:self.history=np.vstack((self.history,np.zeros((growth,8),np.float32)))
        if len(ids):
            count=np.minimum(self.history[ids,7],16)+1
            self.history[ids,:7]+=(coarse[at,:7]-self.history[ids,:7])/count[:,None]
            self.history[ids,7]=count
        # 当前视野用细高斯表示。其它方向与遮挡后的已观测表面保留历史模型。
        local=(self.history[:,:3]-pose[:3,3])@pose[:3,:3]
        ix=np.flatnonzero(local[:,2]>.15)
        u=np.rint(local[ix,0]*k['fx']/local[ix,2]+k['ppx']).astype(int)
        v=np.rint(local[ix,1]*k['fy']/local[ix,2]+k['ppy']).astype(int)
        on=(u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0])
        hits=ix[on];seen=filled[v[on],u[on]]
        retain=np.ones(len(self.history),bool)
        retain[hits[(seen>0)&(local[hits,2]<=seen+.04)]]=False
        self.data=np.vstack((self.history[retain],detail))


def save_detail_frame(folder, frame, epoch, camera_pose):
    """保留原生彩色、原始深度及同一次成功跟踪的位姿，供后续高斯纹理复核。"""
    folder.mkdir(exist_ok=True)
    stem=f"{epoch}-{frame.rgb_frame_id}"
    if not cv2.imwrite(str(folder/(stem+"-rgb.png")), frame.rgb):
        raise OSError("无法保存原生彩色关键帧")
    if not cv2.imwrite(str(folder/(stem+"-depth.png")), frame.depth):
        raise OSError("无法保存原始深度关键帧")
    with (folder/"frames.jsonl").open("a", encoding="utf8") as log:
        log.write(json.dumps(dict(epoch=epoch, stem=stem, T_epoch_camera=camera_pose.tolist(),
            rgb_t_ms=frame.rgb_timestamp_ms, depth_t_ms=frame.depth_timestamp_ms,
            frame_id=frame.rgb_frame_id, depth_frame_id=frame.depth_frame_id))+"\n")


def tracking_frame(native):
    """720p 保留原片，定位用同比缩小的彩色图和原始深度，二者共享相机原点。"""
    h,w=native.rgb.shape[:2]
    if w<=640:return native
    dst=(640,round(h*640/w))
    sx,sy=dst[0]/w,dst[1]/h
    k=native.calibration['color']
    intrinsics=dict(k,width=dst[0],height=dst[1],fx=k['fx']*sx,fy=k['fy']*sy,
        ppx=(k['ppx']+.5)*sx-.5,ppy=(k['ppy']+.5)*sy-.5)
    return replace(native,rgb=cv2.resize(native.rgb,dst,interpolation=cv2.INTER_AREA),
        calibration=dict(native.calibration,color=intrinsics))


def projected_depth(points, pose, intrinsics, shape):
    """独立几何光栅，用于贴图覆盖与当前遮挡复核。"""
    height,width=shape
    camera=(points-pose[:3,3])@pose[:3,:3]
    camera=camera[camera[:,2]>.15]
    sx,sy=width/intrinsics['width'],height/intrinsics['height']
    u=np.rint((camera[:,0]*intrinsics['fx']/camera[:,2]+intrinsics['ppx']+.5)*sx-.5).astype(int)
    v=np.rint((camera[:,1]*intrinsics['fy']/camera[:,2]+intrinsics['ppy']+.5)*sy-.5).astype(int)
    inside=(u>=0)&(u<width)&(v>=0)&(v<height)
    result=np.full(height*width,np.inf,np.float32)
    np.minimum.at(result,v[inside]*width+u[inside],camera[inside,2])
    return result.reshape(height,width)


def track_observation(native,tracker,visual,live,warming=False):
    received=time.monotonic();wall_ms=time.time()*1000
    frame=tracking_frame(native)
    light=cv2.cvtColor(frame.rgb[::4,::4],cv2.COLOR_BGR2GRAY)
    too_dark=float(light.mean())<10 and float(np.percentile(light,95))<25
    if warming:
        pose=dict(tracking='initializing',reference_epoch=tracker.epoch,reason='camera_exposure_settling')
    else:
        pose=(dict(tracking='lost',reference_epoch=tracker.epoch,reason='image_too_dark')
            if too_dark else tracker.update(frame,time.time()*1000 if live else None))
    if pose.get('reason')=='live_frame_expired_or_clock_invalid':
        pose['reason']='camera_time_synchronizing' if wall_ms-frame.rgb_timestamp_ms < -50 else 'camera_frame_delayed'
    features=tracker.previous if pose['tracking']=='tracking' else None
    depth=visual.depth_image if getattr(visual,'depth_frame',None) is frame else None
    return TrackedFrame(native,frame,pose,features,depth,tracker.calibration_key,received,wall_ms,
        wall_ms-native.rgb_timestamp_ms if live else None,(time.monotonic()-received)*1000)


class ReturnTexture:
    """后台保存同步原片；回接后用一张方向与位置接近的旧帧补充场景细节。"""
    def __init__(self, folder):
        self.folder=folder
        self.best=None
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='room-texture')
        self.job=None
        self.records=[]
        self.cached=None
        self.layer=GaussianMap()

    def capture(self, frame, epoch, pose):
        quality=float(cv2.Laplacian(cv2.cvtColor(frame.rgb[::2,::2],cv2.COLOR_BGR2GRAY),cv2.CV_32F).var())
        if self.best is None or self.best[1]!=epoch or quality>self.best[0]:
            self.best=(quality,epoch,frame,pose.copy())

    def flush_best(self):
        if self.best is None:return False
        if self.job is not None and not self.job.done():return False
        if self.job is not None:self.job.result()
        _,epoch,frame,pose=self.best
        self.best=None
        self.job=self.pool.submit(save_detail_frame,self.folder,frame,epoch,pose.copy())
        self.records.append((epoch,frame.rgb_frame_id,pose.copy()))
        return True

    def render(self, old_epochs, transform, view, frame, target, fallback, camera_pose=None):
        old=dict(old_epochs)
        world=transform@view
        best=None
        for epoch,number,pose in self.records:
            if epoch not in old:continue
            anchor=old[epoch]@pose
            distance=np.linalg.norm(world[:3,3]-anchor[:3,3])
            angle=np.degrees(np.arccos(np.clip((np.trace(world[:3,:3].T@anchor[:3,:3])-1)/2,-1,1)))
            if angle>24 or distance>.32:continue
            cost=angle/24+distance/.22
            if best is None or cost<best[0]:best=(cost,epoch,number,anchor)
        if best is None:return fallback
        _,epoch,number,anchor=best
        key=(epoch,number,anchor.tobytes())
        if key!=self.cached:
            stem=f'{epoch}-{number}'
            rgb=cv2.imread(str(self.folder/(stem+'-rgb.png')))
            depth=cv2.imread(str(self.folder/(stem+'-depth.png')),cv2.IMREAD_UNCHANGED)
            if rgb is None or depth is None:return fallback
            historical=replace(frame,rgb=rgb,depth=depth)
            z=color_depth_map(historical)
            near=cv2.erode(np.where(z>0,z,np.inf),np.ones((3,3),np.uint8))
            far=cv2.dilate(z,np.ones((3,3),np.uint8))
            fill=(z==0)&np.isfinite(near)&(far-near<.025+.015*far)
            self.layer.data=DetailGaussianMap.observed(historical,anchor,np.where(fill,near,z),1,1.)
            self.cached=key
        image,_=self.layer.render(world,frame.calibration['color'],target)
        old_depth=projected_depth(self.layer.data[:,:3],world,frame.calibration['color'],target.shape[:2])
        actual=transform@(view if camera_pose is None else camera_pose)
        current=DetailGaussianMap.observed(frame,actual,color_depth_map(frame),1,1.)
        now_depth=projected_depth(current[:,:3],world,frame.calibration['color'],target.shape[:2])
        valid=(np.isfinite(old_depth)&np.isfinite(now_depth)&
            (np.abs(np.where(np.isfinite(old_depth),old_depth,0)-np.where(np.isfinite(now_depth),now_depth,0))<.025+.01*np.where(np.isfinite(now_depth),now_depth,0))).astype(np.float32)
        weight=cv2.GaussianBlur(cv2.erode(valid,np.ones((5,5),np.uint8)),(7,7),1.5)[:,:,None]
        weight*=valid[:,:,None]
        return np.rint(fallback*(1-weight)+image*weight).astype(np.uint8)

    def close(self):
        if self.job is not None:self.job.result()
        self.flush_best()
        self.pool.shutdown()
        if self.job is not None:self.job.result()


def run(args):
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    inputs.out=out
    live=args.mode in ('live','paced_replay')
    capture=args.capture
    color_size=(1280,720) if args.hd_color else (640,480)
    if args.mode=='live':
        source=inputs.frames_live(out/'room_rgbd.db3' if args.record_rgbd else None,color_size,args.capture_fps)
    elif args.mode=='paced_replay':
        source=PacedRecordedFrames(capture,out)
    elif (capture/'room_rgbd.db3').exists():
        source=recorded_frames(capture,full=args.full_capture)
    else:
        source=((load_capture_frame(capture,i),[]) for i in range(len(json.loads((capture/'capture.json').read_text(encoding='utf8'))['samples'])))
    visual=ScanVisualMap(hold_low_texture=getattr(args,'hold_low_texture',False),feature_method=args.features)
    tracker=ScanTracker(visual=visual,mode='live' if live else 'offline_replay')
    map_type=DetailGaussianMap if args.fine_detail else GaussianMap
    cloud=map_type();epoch=None;counts=Counter();first=None;peak=0;start=time.monotonic()
    overview_pose=np.eye(4)
    overview_pose[:3,3]=[-.45,-1.2,-1.4]
    overview_pose[:3,:3]=np.array([[1.,0.,0.],[0.,.928,.371],[0.,-.371,.928]])
    overview_target=np.zeros((120,160,3),np.uint8)
    overview_at=None
    joins=BackgroundRoomLinks(out) if args.room_recovery else None
    closed_epochs=set()
    history_cloud=GaussianMap()
    history_key=None
    history_group=[]
    texture=ReturnTexture(out/'detail-frames') if args.hd_color or args.room_recovery else None
    detail_frame_at=None
    persistent=PersistentSurface() if args.persistent_detail else None
    publisher=ModelPublisher(out)
    displayed_identity=None
    last_good_view=None
    model_observation=None
    first_rgb_s=None
    first_rgb_from_launch_ms=None
    returned=ReturnObservations(out) if args.room_recovery else None
    root_maps={}
    accepted_frames=set()
    latest_return=None
    camera_started=None
    def processor(native):
        nonlocal camera_started
        if camera_started is None:camera_started=time.monotonic()
        return track_observation(native,tracker,visual,live,live and time.monotonic()-camera_started<2.)
    raw_source=source
    if args.async_tracking:
        source=TrackingStream(raw_source,processor,out)
    else:
        source=(processor(native) for native,_ in raw_source)
    try:
        with (out/'frames.jsonl').open('w') as log:
            for sample in source:
                received=time.perf_counter()
                native=sample.native;frame=sample.frame;pose=sample.pose
                if first_rgb_s is None:
                    first_rgb_s=sample.received_mono-start
                    launched=os.environ.get('CAPTURE_LAUNCHED_MS')
                    if launched:first_rgb_from_launch_ms=sample.received_wall_ms-float(launched)
                if not (out/'calibration.json').exists():
                    (out/'calibration.json').write_text(json.dumps(native.calibration))
                age_in_ms=sample.age_in_ms
                tracked=time.perf_counter()
                state=pose['tracking'];e=pose['reference_epoch'];counts[state]+=1
                target_shape=(320,round(320*frame.rgb.shape[0]/frame.rgb.shape[1]))
                if epoch!=e:
                    if texture:texture.flush_best()
                    if len(cloud.data):
                        cloud.export(out/f'epoch-{epoch}.ply')
                        closed_epochs.add(epoch)
                    epoch=e;cloud=map_type()
                    if persistent:persistent=PersistentSurface()
                    model_observation=None
                    overview_at=None
                    detail_frame_at=None
                    overview_target=np.zeros((target_shape[1]//2,160,3),np.uint8)
                    overview=overview_target.copy()
                target=cv2.resize(native.rgb,target_shape,interpolation=cv2.INTER_AREA)
                right=np.zeros_like(target);cov=0;ok=False
                prepared=integrated=fitted=rendered=time.perf_counter()
                drop='pose_expired_before_fusion' if state=='tracking' else pose.get('reason')
                if state=='tracking' and (not live or time.time()*1000<pose['valid_until_ms']):
                    T=np.array(pose['T_anchor_camera']);k=frame.calibration['color']
                    assert sample.depth is not None
                    if joins:joins.submit(frame,pose,sample)
                    if returned:returned.submit(native,pose,sample.features,frame.calibration)
                    if persistent:
                        native_depth=(lambda:color_depth_map(native)) if native is not frame else sample.depth
                        changed=persistent.observe(native,T,native_depth)
                        if changed:model_observation=(frame.frame_id,frame.rgb_timestamp_ms)
                        cloud.data=persistent.rows
                    else:cloud.integrate(frame,T,sample.depth)
                    integrated=time.perf_counter()
                    if not persistent and (not args.fine_detail or cloud.fit_due()):
                        cloud.render(T,k,target,fit=True)
                    fitted=time.perf_counter()
                    virtual=T.copy();virtual[:3,3]+=.05*T[:3,0]
                    right,cov=cloud.render(virtual,k,target,stride=max(1,(len(cloud.data)+89999)//90000) if persistent else 1)
                    rendered=time.perf_counter()
                    ok=cov>0 and (not live or time.time()*1000<pose['valid_until_ms'])
                    drop=None if ok else ('pose_expired_after_render' if cov>0 else 'empty_projection')
                elif joins:
                    joins.lost()
                    if returned:returned.lost()
                link=joins.snapshot(e) if joins else {}
                if returned:
                    merged_return=fuse_return_observations(returned.pop(),out,root_maps,accepted_frames,live)
                    if merged_return:latest_return=merged_return
                    if latest_return:
                        root=latest_return['root'];scene=GaussianMap();scene.data=root_maps[root].rows
                        checked=dict(status='verified_asset',root=root,revision=latest_return['sequence'],links={},T_root_epoch=np.eye(4).tolist())
                        publisher.publish(scene,latest_return['epoch'],checked,set(),str(latest_return['number']),latest_return['stamp'])
                identity=(e,link.get('root'),link.get('status'),link.get('revision'))
                if displayed_identity!=identity:
                    overview_at=None
                    overview=overview_target.copy()
                    displayed_identity=identity
                if not ok and cov==0 and last_good_view is not None:
                    right=last_good_view.copy()
                    cv2.putText(right,'SAVED VIEW - tracking unavailable',(7,42),cv2.FONT_HERSHEY_SIMPLEX,.4,(40,190,255),1)
                if persistent and ok and model_observation and not root_maps:
                    publisher.publish(cloud,e,{},set(),*model_observation)
                if ok and link.get('status')=='joined':
                    key=(e,link['root'],link['revision'])
                    if key!=history_key:
                        published=json.loads((out/'room-links.json').read_text())['links']
                        history_group=assemble(link['root'],published,closed_epochs)
                        history_cloud.data=render_samples(out,history_group)
                        history_key=key
                    transform=np.asarray(link['T_root_epoch'])
                    right=texture.render(history_group,transform,virtual,native,target,right,camera_pose=T)
                if ok and (overview_at is None or time.monotonic()-overview_at>=2):
                    view=overview_pose
                    overview_cloud=cloud
                    stride=max(1,(len(cloud.data)+29999)//30000)
                    if link.get('status')=='joined':
                        # 在当前段内渲染，再叠入已转换至房间坐标的旧高斯。
                        current=cloud.data[::stride].copy()
                        current[:,:3]=current[:,:3]@transform[:3,:3].T+transform[:3,3]
                        overview_cloud=GaussianMap()
                        overview_cloud.data=np.vstack((history_cloud.data,current))
                        stride=1
                    overview,_=overview_cloud.render(view,k,overview_target,stride=stride)
                    overview_at=time.monotonic()
                if ok and live and time.time()*1000>=pose['valid_until_ms']:
                    ok=False;drop='pose_expired_after_overview'
                overview_panel=cv2.resize(overview,target_shape)
                age='waiting' if overview_at is None else f'{time.monotonic()-overview_at:.1f}s ago'
                map_name=f"map {e} in {link['root']}" if link.get('status')=='joined' else f'map {e}'
                cv2.putText(overview_panel,f'{map_name} | {age}',(4,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1)
                panel=np.hstack((target,right,overview_panel))
                delayed=not ok and cov>0
                label='RGB-D Gaussian +5cm' if ok else str(drop)
                if delayed:
                    counts['delayed_display']+=1
                    label=f'DELAYED {(time.time()*1000-frame.rgb_timestamp_ms)/1000:.1f}s'
                cv2.putText(panel,label,(325,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(250,250,250),1)
                cv2.imwrite(str(out/'buffer.jpg'),panel);os.replace(out/'buffer.jpg',out/'preview.jpg')
                if live or args.mode=='replay':
                    progress=dict(frames=counts['tracking']+counts['initializing']+counts['lost'],
                                  gaussians=len(cloud.data),epoch=e,rendered=ok,reason=drop,
                                  delayed_display=delayed, room_link=link,
                                  color_size=list(native.rgb.shape[1::-1]),source_mode=args.mode)
                    if latest_return:
                        progress['verified_return']=dict(root=latest_return['root'],frame=latest_return['number'],
                            age_ms=frame.rgb_timestamp_ms-latest_return['stamp'],saved_observations=len(accepted_frames))
                    (out/'progress.tmp').write_text(json.dumps(progress))
                    os.replace(out/'progress.tmp',out/'progress.json')
                if ok:
                    last_good_view=right.copy()
                    if first is None:first=time.monotonic()-start
                    counts['rendered']+=1
                    if cov>0.45 and len(cloud.data)>peak:
                        cv2.imwrite(str(out/'example.jpg'),panel)
                    peak=max(peak,len(cloud.data))
                end=time.perf_counter()
                marks=[received,tracked,prepared,integrated,fitted,rendered,end]
                timing={name:round(1000*(b-a),2) for name,a,b in zip(
                    ('track','prepare','fuse','fit_color','render_view','output'),marks,marks[1:])}
                timing['track']=round(sample.track_ms,2)
                log.write(json.dumps(dict(frame=frame.frame_id,epoch=e,state=state,rendered=ok,
                    gaussians=len(cloud.data),coverage=cov,reason=pose.get('reason'),drop_reason=drop,
                    age_in_ms=age_in_ms,stage_ms=timing,elapsed_s=time.monotonic()-start,
                    room_link=link,used_room_root=link.get('root') if ok and link.get('status')=='joined' else None))+'\n');log.flush()
                # 原片归档使用该帧已核验的位姿，预览迟到时仍保留精修素材。
                if texture and state=='tracking' and sample.depth is not None:
                    texture.capture(native,e,np.asarray(pose['T_anchor_camera']))
                    if detail_frame_at is None or frame.rgb_timestamp_ms-detail_frame_at>=2000:
                        if texture.flush_best():detail_frame_at=frame.rgb_timestamp_ms
                if time.monotonic()-start>=args.seconds or (out/'stop.request').exists():break
    finally:
        source.close()
        if not args.async_tracking:raw_source.close()
        if joins:joins.close()
        if texture:texture.close()
        if returned:
            returned.close()
            merged_return=fuse_return_observations(returned.pop(),out,root_maps,accepted_frames,live)
            if merged_return:latest_return=merged_return
        if root_maps and latest_return:
            scene=GaussianMap();scene.data=root_maps[latest_return['root']].rows
            checked=dict(status='verified_asset',root=latest_return['root'],revision=latest_return['sequence'],links={},T_root_epoch=np.eye(4).tolist())
            publisher.publish(scene,latest_return['epoch'],checked,set(),str(latest_return['number']),latest_return['stamp'],force=True)
        elif epoch is not None and model_observation:
            publisher.publish(cloud,epoch,{},set(),
                *model_observation,force=True)
        publisher.close()
    cloud.export(out/f'epoch-{epoch}.ply')
    joined_files=[]
    for root,surface in root_maps.items():
        scene=GaussianMap();scene.data=surface.rows
        scene.export(out/f'verified-room-{root}.ply')
    sec=time.monotonic()-start
    result=dict(mode=args.mode,counts=counts,peak_gaussians=peak,elapsed_s=sec,first_s=first,rendered_updates_per_wall_s=counts['rendered']/sec,resolution=list(target_shape) if epoch is not None else None,virtual_shift_m=.05,joined_files=joined_files,verified_files=[f'verified-room-{root}.ply' for root in root_maps],verified_observations=len(accepted_frames))
    result.update(first_rgb_s=first_rgb_s,first_rgb_from_launch_ms=first_rgb_from_launch_ms)
    result.update(async_tracking=args.async_tracking,capture_fps=args.capture_fps if live else None)
    result['features']=args.features
    result['depth_projection_backend']=backend_counts()
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    cv2.setNumThreads(2);p=argparse.ArgumentParser();p.add_argument('mode',choices=['replay','paced_replay','live']);p.add_argument('output',type=Path);p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--capture',type=Path,default=Path.home()/'Desktop/Eyes/control_stack/data/captures/20261109_165408')
    p.add_argument('--record-rgbd',action='store_true')
    p.add_argument('--fine-detail',action='store_true')
    p.add_argument('--hd-color',action='store_true',help='采集 D435i 1280×720 原生彩色，并保存配对的纹理关键帧')
    p.add_argument('--room-recovery',action='store_true',help='后台核验回头重现的旧视角，导出已接回的房间分段')
    p.add_argument('--persistent-detail',action='store_true',help='保留原生RGB-D表面细节并导出')
    p.add_argument('--hold-low-texture',action='store_true',help='试验性保留无纹理画面前的定位参考')
    p.add_argument('--async-tracking',action='store_true',help='定位连续处理输入，建图与显示读取最新完整结果')
    p.add_argument('--capture-fps',type=int,choices=(6,15),default=6)
    p.add_argument('--full-capture',action='store_true',help='回放原始录像中的全部彩色帧')
    p.add_argument('--features',choices=('orb','sift'),default='orb')
    run(p.parse_args())


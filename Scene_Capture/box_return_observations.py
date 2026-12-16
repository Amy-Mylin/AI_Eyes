"""以多张旧RGB-D锚点验证返回观测，逐帧保存可追溯的回接小段。"""
import threading
import time
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from box_room_links import RoomLinks, Keyframe, signature, disagreement


class ReturnObservations:
    def __init__(self,folder):
        self.matcher=RoomLinks(folder)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="return-observations")
        self.job=None
        self.root=None
        self.pending=None
        self.last_anchor=None
        self.lock=threading.Lock()
        self.ready=deque(maxlen=10)
        self.source=None
        self.sequence=0
        self.generation=0
        self.last_lost=False

    def submit(self,native,tracking,features,calibration):
        if features is None or signature(features) is None:return
        if self.job and not self.job.done():return
        if self.job:self.job.result()
        if tracking["tracking"]!="tracking":
            if not self.last_lost:self.generation+=1
            self.last_lost=True
            return
        self.last_lost=False
        source=(native.source_capture,native.run_id,native.session_id,native.stream_id,json.dumps(calibration,sort_keys=True))
        self.job=self.pool.submit(self._observe,native,tracking.copy(),features,calibration,source,self.generation)

    def lost(self):
        if not self.last_lost:self.generation+=1
        self.last_lost=True

    def _observe(self,native,tracking,features,calibration,source,generation):
        epoch=tracking["reference_epoch"];pose=np.array(tracking["T_anchor_camera"])
        if self.source!=source:
            self.root=epoch;self.matcher.bank.clear();self.pending=None;self.last_anchor=None;self.source=source
        frame=Keyframe(epoch,native.rgb_frame_id,native.rgb_timestamp_ms,pose,features,signature(features))
        if epoch==self.root:
            # 按观察变化保留根地图的多方向锚点。
            if self.last_anchor is not None:
                distance,angle=disagreement(self.last_anchor.pose,pose)
                if angle<4 and distance<.03:return
            self.matcher.bank.append(frame)
            if len(self.matcher.bank)>40:del self.matcher.bank[1]
            self.last_anchor=frame
            return
        query=Keyframe(self.root+100000,frame.number,frame.stamp_ms,pose,features,frame.signature)
        best,ambiguous=self.matcher._match(query,calibration)
        if best is None:
            if ambiguous:self.pending=None
            elif self.pending and frame.stamp_ms-self.pending["stamp"]>1800:self.pending=None
            return
        _,root,transform,reference,_,independent,_=best
        if not independent:return
        absolute=transform@pose
        observation=dict(frame=native,root=root,pose=absolute,local_pose=pose,epoch=epoch,
            number=frame.number,stamp=frame.stamp_ms,reference=reference,generation=generation,
            confirmed_ms=time.time()*1000)
        previous=self.pending
        self.pending=observation
        if previous is None or previous["epoch"]!=epoch or previous["generation"]!=generation or frame.stamp_ms-previous["stamp"]>1800:return
        predicted=previous["pose"]@np.linalg.inv(previous["local_pose"])@pose
        distance,angle=disagreement(predicted,absolute)
        if distance>.06 or angle>3:return
        self.sequence+=1
        for accepted in (previous,observation):
            accepted=dict(accepted,sequence=self.sequence,translation_consistency_m=distance,rotation_consistency_deg=angle)
            with self.lock:self.ready.append(accepted)

    def pop(self):
        with self.lock:
            items=list(self.ready);self.ready.clear()
        return items

    def close(self):
        self.pool.shutdown()
        if self.job:self.job.result()


def fuse_return_observations(items,folder,root_maps,accepted_frames,live):
    """归档独立核实的旧观测，原始时间戳决定是否属于当前可用画面。"""
    from box_persistent_surface import PersistentSurface
    from box_room_export import read_gaussians
    from box_depth_projection import color_depth_map
    latest=None
    for observation in items:
        observed=observation["frame"];root=observation["root"]
        key=(root,observed.rgb_frame_id)
        if key in accepted_frames:continue
        if root not in root_maps:
            path=folder/f"epoch-{root}.ply"
            if not path.exists():continue
            values=read_gaussians(path);surface=PersistentSurface()
            colors=np.clip((values[:,[5,4,3]]*.2820947918+.5)*255,0,255)
            surface.rows=np.column_stack((values[:,:3],np.exp(values[:,7]),colors,np.ones(len(values)))).astype(np.float32)
            root_maps[root]=surface
        changed=root_maps[root].observe(observed,observation["pose"],color_depth_map(observed),force=True)
        record={name:value for name,value in observation.items() if name not in ("frame","pose","local_pose")}
        record.update(T_root_camera=observation["pose"].tolist(),fused=changed,
            sensor_age_at_confirmation_ms=observation["confirmed_ms"]-observed.rgb_timestamp_ms if live else None,
            source_mode="live" if live else "replay")
        with (folder/"verified-returns.jsonl").open("a") as stream:stream.write(json.dumps(record)+"\n")
        accepted_frames.add(key)
        if changed:latest=observation
    return latest


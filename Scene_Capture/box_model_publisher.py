"""通过不可变模型版本和原子清单发布房间高斯，后台完成跨段变换。"""
import json
import os
import time
import gzip
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from box_room_export import assemble,read_gaussians
from box_merge_surfaces import merge_surfaces


class ModelPublisher:
    def __init__(self,folder):
        self.folder=folder
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="room-model")
        self.job=None
        self.at=0.
        self.identity=None
        self.cached_key=None
        self.cached_rows=None
        self.cached_tree=None
        self.last_observation=None

    def publish(self,cloud,epoch,link,closed_epochs,frame_id,stamp_ms,force=False):
        if self.job and not self.job.done():
            if not force:return
            self.job.result()
        if self.job:self.job.result()
        joined=link.get("status")=="joined"
        verified=link.get("status")=="verified_asset"
        identity=(epoch,link.get("root") if joined or verified else epoch,link.get("revision"))
        if not len(cloud.data):return
        if not force and self.last_observation==(identity,frame_id):return
        if not force and identity==self.identity and time.monotonic()-self.at<2:return
        self.at=time.monotonic();self.identity=identity
        self.last_observation=(identity,frame_id)
        record=dict(epoch=epoch,root=identity[1],frame_id=frame_id,observed_ms=stamp_ms,capture_id=self.folder.name,
            scope="verified_asset" if verified else "joined" if joined else "local",
            links=link.get("links",{}),T_root_epoch=link.get("T_root_epoch"))
        self.job=self.pool.submit(self._write,cloud.data.copy(),record,set(closed_epochs))

    def _write(self,data,record,closed):
        parts=[]
        if record["scope"]=="joined":
            group=assemble(record["root"],record["links"],closed)
            key=json.dumps([(epoch,transform.tolist()) for epoch,transform in group])
            if key!=self.cached_key:
                for epoch,transform in group:
                    path=self.folder/f"epoch-{epoch}.ply"
                    if not path.exists():continue
                    values=read_gaussians(path)
                    xyz=values[:,:3]@transform[:3,:3].T+transform[:3,3]
                    rgb=np.clip((values[:,[5,4,3]]*.2820947918+.5)*255,0,255)
                    parts.append(np.column_stack((xyz,np.exp(values[:,7]),rgb,np.ones(len(values)))).astype(np.float32))
                self.cached_rows=merge_surfaces(parts)
                self.cached_tree=cKDTree(self.cached_rows[:,:3]) if len(self.cached_rows) else None
                self.cached_key=key
            transform=np.asarray(record["T_root_epoch"])
            data[:,:3]=data[:,:3]@transform[:3,:3].T+transform[:3,3]
            if self.cached_tree:
                nearest,_=self.cached_tree.query(data[:,:3],distance_upper_bound=.012,workers=1)
                data=np.vstack((self.cached_rows,data[np.isinf(nearest)]))
        scene=data
        revision=str(time.time_ns());name=f"model-{revision}.splat.gz"
        packed=np.empty(len(scene),dtype=np.dtype([("xyz","<f4",(3,)),("scale","<f4",(3,)),("rgba","u1",(4,)),("rotation","u1",(4,))]))
        packed["xyz"]=scene[:,:3];packed["scale"]=scene[:,3:4]
        packed["rgba"][:,:3]=np.clip(scene[:,[6,5,4]],0,255).astype(np.uint8);packed["rgba"][:,3]=204
        packed["rotation"]=[255,128,128,128]
        compressed=gzip.compress(packed.tobytes(),compresslevel=1)
        (self.folder/(name+".tmp")).write_bytes(compressed)
        os.replace(self.folder/(name+".tmp"),self.folder/name)
        record.update(revision=revision,file=name,format="splat",gaussians=len(scene),
            bytes_uncompressed=packed.nbytes,bytes_compressed=len(compressed),published_ms=time.time()*1000)
        (self.folder/"live-model.json.tmp").write_text(json.dumps(record))
        os.replace(self.folder/"live-model.json.tmp",self.folder/"live-model.json")
        snapshots=sorted(self.folder.glob("model-*.splat.gz"),key=lambda p:p.name)
        for old in snapshots[:-4]:old.unlink(missing_ok=True)

    def close(self):
        self.pool.shutdown()
        if self.job:self.job.result()

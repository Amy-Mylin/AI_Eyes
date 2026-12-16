"""扫描器深度投影，复用导航标定检查并批量规约同像素的最近深度。"""
import numpy as np
import ctypes
import hashlib,json
from pathlib import Path
from functools import lru_cache
from collections import Counter
from threading import Lock
from navigation import _calibration,VisualMap

COUNTS=Counter()
COUNTS_LOCK=Lock()


class ReusedDepthVisualMap(VisualMap):
    """离线对齐同帧复用已算出的原始投影；特征补孔不改动原始几何。"""
    def features(self,frame,depth=None):
        self.supplied_frame=frame;self.supplied_depth=depth
        try:return super().features(frame)
        finally:self.supplied_frame=None;self.supplied_depth=None

    def project_depth(self,frame):
        if getattr(self,'supplied_frame',None) is frame and self.supplied_depth is not None:
            return self.supplied_depth
        return color_depth_map(frame)


def count_backend(name):
    with COUNTS_LOCK:COUNTS[name]+=1


def backend_counts():
    with COUNTS_LOCK:return dict(COUNTS)

@lru_cache(maxsize=1)
def native_kernel():
    path=Path(__file__).resolve().parent/'depth_projection.so'
    try:
        stamp=path.with_name('depth_projection-build.json')
        if stamp.exists():
            metadata=json.loads(stamp.read_text(encoding='utf8'))
            if (metadata['source_sha256']!=hashlib.sha256(path.with_name('box_depth_projection.c').read_bytes()).hexdigest()
                or metadata['binary_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()):return None
        kernel=ctypes.CDLL(str(path)).project_depth
    except (OSError,AttributeError,ValueError,KeyError,TypeError):
        return None
    pointer=ctypes.c_void_p
    kernel.argtypes=[pointer,ctypes.c_int,ctypes.c_int,pointer,ctypes.c_float,ctypes.c_int,ctypes.c_int,pointer]
    kernel.restype=ctypes.c_int
    return kernel


def color_depth_map(frame):
    calibration=_calibration(frame)
    kernel=native_kernel()
    if kernel is not None and np.result_type(np.dtype('float32'),calibration[-1])==np.dtype('float32'):
        kd,kc,rotation,translation,scale=calibration
        values=np.empty(frame.rgb.shape[:2],np.float32)
        parameters=np.array([kd[0,0],kd[1,1],kd[0,2],kd[1,2],kc[0,0],kc[1,1],kc[0,2],kc[1,2],*rotation.ravel(),*translation],np.float64)
        depth=np.require(frame.depth,dtype=np.uint16,requirements=['C','A'])
        uncertain=kernel(depth.ctypes.data,depth.shape[0],depth.shape[1],parameters.ctypes.data,
            scale,values.shape[0],values.shape[1],values.ctypes.data)
        if not uncertain:
            count_backend('native');return values
        count_backend('pixel_boundary_fallback')
    else:
        count_backend('numpy_backend')
    return numpy_projection(frame,calibration)


def numpy_projection(frame,calibration):
    kd,kc,rotation,translation,scale=calibration
    depth=frame.depth.astype(np.float32)*scale
    y,x=np.nonzero((depth>=.2)&(depth<=8))
    z=depth[y,x]
    points=np.stack(((x-kd[0,2])*z/kd[0,0],(y-kd[1,2])*z/kd[1,1],z),axis=1)
    camera=points@rotation.T+translation
    camera=camera[camera[:,2]>0]
    pixels=np.rint(camera[:,:2]*np.array([kc[0,0],kc[1,1]])/camera[:,2:3]+np.array([kc[0,2],kc[1,2]])).astype(int)
    height,width=frame.rgb.shape[:2]
    inside=(pixels[:,0]>=0)&(pixels[:,0]<width)&(pixels[:,1]>=0)&(pixels[:,1]<height)
    indexes=pixels[inside,1]*width+pixels[inside,0]
    values=np.full(height*width,np.inf,np.float32)
    if len(indexes):
        order=np.argsort(indexes,kind="stable")
        ordered=indexes[order]
        starts=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
        values[ordered[starts]]=np.minimum.reduceat(camera[inside,2][order],starts)
    values[~np.isfinite(values)]=0
    return values.reshape(height,width)

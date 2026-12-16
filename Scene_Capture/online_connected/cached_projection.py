"""按相机标定复用射线，只缓存几何参数，每帧仍投影原始深度。"""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
from navigation import _calibration
from box_depth_projection import color_depth_map,numpy_projection


@lru_cache(maxsize=1)
def library():
    lib=ctypes.CDLL(str(Path(__file__).resolve().parent/'build/libprojection_rays.so'))
    ptr=ctypes.c_void_p;integer=ctypes.c_int
    lib.make_rays.argtypes=[ptr,integer,integer,ptr];lib.make_rays.restype=None
    lib.project_rays.argtypes=[ptr,ptr,integer,integer,ptr,ctypes.c_float,integer,integer,ptr]
    lib.project_rays.restype=integer
    return lib


@lru_cache(maxsize=3)
def calibrated_rays(height,width,k):
    params=np.array(k,np.float64)
    rays=np.empty((height,width,3),np.float64)
    library().make_rays(rays.ctypes.data,height,width,params.ctypes.data)
    return params,rays


def project(frame):
    checked=_calibration(frame)
    kd,kc,rotation,translation,scale=checked
    if np.result_type(np.dtype('float32'),scale)!=np.dtype('float32') or np.linalg.norm(translation)>.5:
        return color_depth_map(frame)
    raw=np.require(frame.depth,dtype=np.uint16,requirements=['C','A'])
    h,w=frame.rgb.shape[:2]
    keys=(kd[0,0],kd[1,1],kd[0,2],kd[1,2],kc[0,0],kc[1,1],kc[0,2],kc[1,2],*rotation.ravel(),*translation)
    params,rays=calibrated_rays(*raw.shape,keys)
    output=np.empty((h,w),np.float32)
    uncertain=library().project_rays(raw.ctypes.data,rays.ctypes.data,*raw.shape,params.ctypes.data,scale,h,w,output.ctypes.data)
    return numpy_projection(frame,checked) if uncertain else output

"""只读取 inputs.py 生成的相机包。每种方法独立生成增量，完全不读侧拍。"""
from inputs import CACHE,HERE,OUT,read
import ast,sys,ctypes as ct,hashlib,time
import numpy as np
from functools import lru_cache
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(CACHE/'opencv'))
import cv2 as cv
cv.setNumThreads(2)
cv.setRNGSeed(7)

def project_motion(images,t,K,base):
    # 只抽取已验证的几何函数，不导入旧诊断模块，杜绝对旧惯性数据或对时的隐式访问。
    path=HERE.parent/'双目复核.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='79b98ef584181f88a66c60ddc587121988d7ed6ab8a3b0b4c8518231e1e31d9a'
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    tree.body=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in ('flow','LocalMotion')]
    env=dict(cv=cv,np=np,Rotation=Rotation,lru_cache=lru_cache)
    exec(compile(tree,str(path),'exec'),env)
    cls=env['LocalMotion']
    obj=cls.__new__(cls)
    obj.frame=lambda i:images[i]
    obj.inv=np.linalg.inv(K);obj.fb=K[0,0]*base;obj.k=K
    obj.cap=type('Times',(),{'time':t})
    for i in range(len(t)):
        z=obj.delta(i-1,i) if i>0 and t[i]-t[i-1]<.15 else None
        yield (z[0],z[1],z[2]) if z and z[-1] else None

def viso(images,t,K,base):
    lib=ct.CDLL(str(CACHE/'vo.dll'))
    lib.start_stereo.argtypes=[ct.c_double]*4;lib.start_stereo.restype=ct.c_void_p
    lib.step_stereo.argtypes=[ct.c_void_p]*4;lib.step_stereo.restype=ct.c_int
    lib.stop_stereo.argtypes=[ct.c_void_p];lib.stop_stereo.restype=None
    obj=None
    try:
        for i,(l,r) in enumerate(images):
            if not i or t[i]-t[i-1]>.15:
                if obj:lib.stop_stereo(obj)
                obj=lib.start_stereo(K[0,0],K[0,2],K[1,2],base)
            T=np.zeros((4,4))
            n=lib.step_stereo(obj,l.ctypes.data,r.ctypes.data,T.ctypes.data)
            R=T[:3,:3].T
            yield (R,-R@T[:3,3],n) if n>0 else None
    finally:
        if obj:lib.stop_stereo(obj)

def rgbd(images,t,K,base):
    # 深度仅由这对红外图求取。半分辨率用于减轻稠密配准开销。
    K=K.copy();K[:2]/=2
    sgbm=cv.StereoSGBM_create(0,32,5,8*25,32*25,1,31,6,50,2,cv.STEREO_SGBM_MODE_SGBM_3WAY)
    odom=cv.rgbd.RgbdOdometry_create(K,0.32,7.0,0.18)
    for i,(l,r) in enumerate(images):
        a,b=[cv.resize(x,(320,240),interpolation=cv.INTER_AREA) for x in (l,r)]
        d=sgbm.compute(a,b).astype('float32')/16
        z=np.divide(np.float32(K[0,0]*base),d,out=np.zeros_like(d),where=d>1)
        if not i or t[i]-t[i-1]>.15:yield None
        else:
            ok,T=odom.compute(prev,pz,None,a,z,None)
            if ok:
                R=T[:3,:3].T
                yield R,-R@T[:3,3],1
            else:yield None
        prev,pz=a,z

def run(name,method):
    images,t,K,base=read(name)
    t0=time.perf_counter()
    rows=[]
    cv.setRNGSeed(7)
    for i,res in enumerate(dict(project=project_motion,viso=viso,rgbd=rgbd)[method](images,t,K,base)):
        if res is not None:
            R,p,n=res
            if not np.isfinite(R).all() or not np.isfinite(p).all() or np.linalg.norm(p)>2*(t[i]-t[i-1]) or np.trace(R)<2.5:res=None
        if res is None:R,p,n=np.eye(3),np.zeros(3),0
        rows.append([t[i],n,*p,*R.ravel()])
    assert len(rows)==len(images)
    np.savetxt(OUT/f'{name}_{method}.csv',rows,delimiter=',',fmt='%.10g',header='seconds,support,dx,dy,dz,'+','.join('r'+str(k) for k in range(9)),comments='')
    print(name,method,cv.__version__,len(t),sum(r[1]>0 for r in rows),round(time.perf_counter()-t0,2),flush=True)

if __name__=='__main__':
    import threading,concurrent.futures
    threading.stack_size(32*1024*1024)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        for code in sys.argv[2:] or ['B3','D','V','A']:
            pool.submit(run,code,sys.argv[1]).result()

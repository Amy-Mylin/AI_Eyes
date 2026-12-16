"""Stabinger 等 WACV 2016 的 FOE 采样重写，只用左眼。原文没有明确的参数见报告。"""
from inputs import read,OUT,CACHE
import sys
sys.path.insert(0,str(CACHE/'opencv'))
import cv2 as cv
import numpy as np
cv.setNumThreads(2)
def cross(a,b):return a[:,0]*b[:,1]-a[:,1]*b[:,0]
def focus(flow,rng,n=20000):
    h,w,_=flow.shape
    p,q=rng.integers([0,0],[w,h],(2,n,2),dtype=np.int32)
    r,s=-flow[p[:,1],p[:,0]],-flow[q[:,1],q[:,0]]
    det=cross(r,s)
    with np.errstate(divide='ignore',invalid='ignore'):
        t=cross(q-p,s)/det;u=cross(q-p,r)/det
        xy=p+t[:,None]*r
    valid=(np.abs(det)>1e-6)&(t>=0)&(u>=0)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    x,y=xy[valid].astype(np.int32).T
    hist=np.bincount(y*w+x,minlength=w*h).reshape(h,w).astype(np.float32)
    counts=cv.boxFilter(hist,-1,(21,21),normalize=False,borderType=cv.BORDER_CONSTANT)
    _,m,_,(x,y)=cv.minMaxLoc(counts)
    return x,y,m/n
def run(name):
    images,t,K,_=read(name);rng=np.random.default_rng(700)
    rows=[]
    for i,l in enumerate(images[:,0]):
        a=cv.resize(l,(320,240),interpolation=cv.INTER_AREA)
        if i and t[i]-t[i-1]<.15:
            flow=cv.calcOpticalFlowFarneback(prev,a,None,.5,3,15,3,5,1.2,0)
            x,y,score=focus(flow,rng)
            rows.append([t[i],2*x+.5,2*y+.5,score])
        else:rows.append([t[i],0,0,0])
        prev=a
    np.savetxt(OUT/f'{name}_foe.csv',rows,delimiter=',',header='seconds,x,y,confidence',comments='',fmt='%.10g')
    print(name,len(rows),sum(r[3]>=.02 for r in rows),flush=True)
if __name__=='__main__':
    for c in sys.argv[1:] or ['B3','D','V','A']:run(c)


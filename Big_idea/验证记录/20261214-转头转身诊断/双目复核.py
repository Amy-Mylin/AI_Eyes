"""对照用短段双目测量。仅诊断录制中的相机运动，不能把相机位移当成人体里程。"""
import csv
from functools import lru_cache

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from 诊断 import Capture, HERE, LIMIT

cv.setNumThreads(2)
cv.setRNGSeed(7)


def flow(a, b, pts, level):
    pars = dict(winSize=(21,21), maxLevel=level)
    q, good, _ = cv.calcOpticalFlowPyrLK(a,b,pts,None,**pars)
    pq, back, _ = cv.calcOpticalFlowPyrLK(b,a,q,None,**pars)
    ok = good.ravel().astype(bool) & back.ravel().astype(bool)
    ok &= np.linalg.norm(pq-pts,axis=1)<0.85
    ok &= (q[:,0]>7)&(q[:,0]<633)&(q[:,1]>7)&(q[:,1]<473)
    return q,ok


class LocalMotion:
    def __init__(self,cap):
        self.cap=cap
        rows=cap.csv('chunk_index')
        self.idx=[[x for x in rows if x['channel']==k] for k in ('cam0','cam1')]
        c=cap.cal['left']
        fx,fy=c['focal']
        cx,cy=c['center']
        self.k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        self.fb=fx*abs(cap.cal['left_to_right']['translation_m'][0])
        self.inv=np.linalg.inv(self.k)
        assert cap.cal['left']==cap.cal['right'] and not any(c['coeffs'])

    @lru_cache(maxsize=8)
    def frame(self,i):
        images=[]
        assert self.idx[0][i]['sensor_ns']==self.idx[1][i]['sensor_ns']
        for index in self.idx:
            row=index[i]
            f=self.cap.tar.extractfile('raw/'+row['chunk_file'])
            f.seek(int(row['offset']))
            frame=f.read(int(row['length']))
            assert frame[:-307200].split()==[b'P5',b'640',b'480',b'255']
            images.append(np.frombuffer(frame[-307200:],np.uint8).reshape(480,640))
        return images

    def pnp(self,points,pixels,depth):
        p3=((self.inv@np.c_[points,np.ones(len(points))].T).T*depth[:,None])
        ok,w,d,inl=cv.solvePnPRansac(p3,pixels,self.k,None,iterationsCount=120,
                                    reprojectionError=1.7,confidence=0.995,flags=cv.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl)<10:
            return None
        ids=inl.ravel()
        w,d=cv.solvePnPRefineLM(p3[ids],pixels[ids],self.k,None,w,d)
        R=cv.Rodrigues(w)[0]
        return R,d.ravel(),ids

    def delta(self,i,j):
        a,ar=self.frame(i)
        b,br=self.frame(j)
        p=cv.goodFeaturesToTrack(a,420,.004,9,blockSize=5)
        if p is None or len(p)<15:
            return None
        p=p.reshape(-1,2)
        q,ok=flow(a,b,p,3)
        pr,m=flow(a,ar,p,2)
        qr,n=flow(b,br,q,2)
        da,db=p[:,0]-pr[:,0],q[:,0]-qr[:,0]
        ok &= m & n & (abs(p[:,1]-pr[:,1])<1) & (abs(q[:,1]-qr[:,1])<1)
        ok &= (da>3)&(da<46)&(db>3)&(db<46)
        if ok.sum()<15:
            return None
        p,q,da,db=p[ok],q[ok],da[ok],db[ok]
        f=self.pnp(p,q,self.fb/da)
        rev=self.pnp(q,p,self.fb/db)
        if f is None or rev is None:
            return None
        R,d,ii=f
        Rr,dr,jj=rev
        keep=np.intersect1d(ii,jj)
        # 两个时刻各自的双目深度都应能解释同一组静物。限制点的空间分布与往返差。
        tiles=len({(int(x//160),int(y//120)) for x,y in p[keep]})
        err=np.linalg.norm(R.T@d+dr)
        re=np.linalg.norm(Rotation.from_matrix(Rr@R).as_rotvec(degrees=True))
        v=(dr-R.T@d)/2
        valid=(len(keep)>=12 and tiles>=4 and err<.065 and re<1.5 and
               np.linalg.norm(v)<2.0*(self.cap.time[j]-self.cap.time[i]))
        return (R.T,v,len(keep),tiles,err,re,valid)


def run(stride):
    cap=Capture()
    local=LocalMotion(cap)
    pos=np.zeros(3)
    basis=np.eye(3)
    epoch=0
    rows=[]
    lo,hi=np.searchsorted(cap.time,[0,LIMIT])
    for i in range(lo,hi,stride):
        good=False
        n=tiles=0
        err=re=None
        if i>lo:
            d=local.delta(i-stride,i)
            if d is not None:
                rot,v,n,tiles,err,re,good=d
            if good:
                pos+=basis@v
                basis=basis@rot
            else:
                epoch+=1
                pos=np.zeros(3)
                basis=np.eye(3)
        rows.append([i,cap.time[i],epoch,int(good),n,tiles,err,re,*pos,*basis.ravel()])
    with (HERE/f'双目间隔{stride}.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['index','time','segment','linked','inliers','tiles','back_m','back_deg','x','y','z']+
                   ['r'+str(i) for i in range(9)])
        w.writerows(rows)
    print(stride,len(rows),'断点',epoch,[round(r[1],2) for r in rows[1:] if not r[3]][:60])
    cap.tar.close()


if __name__=='__main__':
    for stride in (1,2):
        run(stride)

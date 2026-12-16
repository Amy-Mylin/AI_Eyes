"""保留原生彩深关键帧表面，通过新观察的可见深度替换旧表面。"""
import cv2
import numpy as np


def spatial_unique_indices(cells):
    """在可无损打包的范围内按三维字典序去重，范围外沿用原算法。"""
    offset=1<<20
    if len(cells) and cells.min()>=-offset and cells.max()<offset:
        keys=(cells[:,0].astype(np.int64)+offset)<<42
        keys|=(cells[:,1].astype(np.int64)+offset)<<21
        keys|=cells[:,2].astype(np.int64)+offset
        return np.unique(keys,return_index=True)[1]
    return np.unique(cells,axis=0,return_index=True)[1]

class PersistentSurface:
    def __init__(self, voxel=.006, budget=650000):
        self.budget=budget
        self.rows=np.empty((0,8),np.float32)
        self.last_pose=None
        self.last_stamp=None
        self.last_quality=0.
        self.last_color=None

    def observe(self,frame,pose,depth,force=False):
        gray=cv2.cvtColor(frame.rgb,cv2.COLOR_BGR2GRAY)
        sharp=float(cv2.Laplacian(gray[::2,::2],cv2.CV_32F).var())
        color=frame.rgb[::8,::8].mean(axis=(0,1))
        color_changed=self.last_color is not None and float(np.max(np.abs(color-self.last_color)))>8
        refresh_color=False
        if sharp<8:return False
        if self.last_pose is not None and not force:
            elapsed=frame.rgb_timestamp_ms-self.last_stamp
            angle=np.degrees(np.arccos(np.clip((np.trace(self.last_pose[:3,:3].T@pose[:3,:3])-1)/2,-1,1)))
            distance=np.linalg.norm(pose[:3,3]-self.last_pose[:3,3])
            refresh_color=elapsed>=2000 and color_changed
            if elapsed<700 or (angle<5 and distance<.035 and sharp<self.last_quality*1.2 and not refresh_color):return False
            if angle<12 and sharp<self.last_quality*.5 and not refresh_color:return False
        # 通过融合门限后再算原生深度，静止视角跳过重复投影。
        if callable(depth):depth=depth()
        k=frame.calibration["color"];kernel=np.ones((3,3),np.uint8)
        near=cv2.erode(np.where(depth>0,depth,np.inf),kernel)
        far=cv2.dilate(depth,kernel)
        fill=(depth==0)&np.isfinite(near)&(far-near<.025+.015*far)
        zmap=np.where(fill,near,depth)
        step=2 if frame.rgb.shape[1]>=1000 else 1
        yy,xx=np.nonzero((zmap[::step,::step]>.25)&(zmap[::step,::step]<4))
        if len(yy)==0:return False
        yy*=step;xx*=step;z=zmap[yy,xx]
        xyz=np.column_stack(((xx-k["ppx"])*z/k["fx"],(yy-k["ppy"])*z/k["fy"],z))
        world=xyz@pose[:3,:3].T+pose[:3,3]
        radius=np.maximum(.001,1.05*step*z/k["fx"])
        points=np.column_stack((world,radius,frame.rgb[yy,xx],np.ones(len(z)))).astype(np.float32)
        if len(self.rows):
            local=(self.rows[:,:3]-pose[:3,3])@pose[:3,:3]
            ids=np.flatnonzero(local[:,2]>.15)
            u=np.rint(local[ids,0]*k["fx"]/local[ids,2]+k["ppx"]).astype(int)
            v=np.rint(local[ids,1]*k["fy"]/local[ids,2]+k["ppy"]).astype(int)
            inside=(u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0])
            hits=ids[inside];seen=zmap[v[inside],u[inside]]
            keep=np.ones(len(self.rows),bool)
            measured=depth[v[inside],u[inside]]
            comparable=(measured>.25)&(measured<4)&(np.abs(local[hits,2]-measured)<.045)
            if refresh_color:
                # 自动曝光/白平衡稳定后更新同一表面的颜色，几何仍由实测深度决定。
                same_surface=(seen>.25)&(seen<4)&(np.abs(local[hits,2]-seen)<.02+.005*seen)
                self.rows[hits[same_surface],4:7]=frame.rgb[v[inside][same_surface],u[inside][same_surface]]
            keep[hits[comparable]]=False
            self.rows=self.rows[keep]
        self.rows=np.vstack((self.rows,points))
        # 超预算时空间均匀疏化，保留各处表面。
        if len(self.rows)>self.budget:
            cells=np.floor(self.rows[:,:3]/.007).astype(np.int32)
            idx=spatial_unique_indices(cells)
            self.rows=self.rows[idx]
            if len(self.rows)>self.budget:
                idx=np.linspace(0,len(self.rows)-1,self.budget).astype(int)
                self.rows=self.rows[idx]
        self.last_pose=pose.copy();self.last_stamp=frame.rgb_timestamp_ms;self.last_quality=sharp;self.last_color=color
        return True


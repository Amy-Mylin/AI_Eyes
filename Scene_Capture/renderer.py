# 复用既有 effects.py 的投影、球谐颜色与高斯椭圆合成；无训练或硬件访问。
from pathlib import Path
import os, json, shutil, subprocess, math
import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from numba import njit
from plyfile import PlyData, PlyElement
from PIL import Image, ImageDraw, ImageFont
base=Path(__file__).parent
dest=base.parent/'Big_idea/验证记录/20261109-走廊点云与高斯重建'
font_path='C:/Windows/Fonts/msyh.ttc'
def columns(v,names): return np.column_stack([v[n] for n in names])
def pref(v,p,n):return columns(v,[p+str(i) for i in range(n)])
def sig(x):return 1/(1+np.exp(-x))
metadata=json.loads((base/'assets/cameras.json').read_text())
cam=SimpleNamespace(params=np.array(metadata['params']),width=metadata['width'],height=metadata['height'])
gauss=PlyData.read(dest/'走廊高斯模型.ply')['vertex'].data
xyz=columns(gauss,'xyz')
quat=pref(gauss,'rot_',4)
axes=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix()*np.exp(pref(gauss,'scale_',3))[:,None,:]
cov=axes@axes.transpose(0,2,1)
opa=sig(gauss['opacity'])
dc=pref(gauss,'f_dc_',3)
sh=pref(gauss,'f_rest_',9).reshape(-1,3,3)
dense=PlyData.read(dest/'走廊稠密点云.ply')['vertex'].data
pts=columns(dense,'xyz'); colors=columns(dense,['red','green','blue'])
def cloud_image(R,C,w,h):
 kx,ky,cx,cy=cam.params*np.array([w/cam.width,h/cam.height,w/cam.width,h/cam.height])
 z=(pts-C)@R.T
 ok=z[:,2]>.01
 z=z[ok]; ids=np.flatnonzero(ok)
 uv=np.round(z[:,:2]/z[:,2,None]*[kx,ky]+[cx,cy]).astype(int)
 inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
 uv,z,ids=uv[inside],z[inside,2],ids[inside];far=np.argsort(z)[::-1]
 img=np.zeros((h,w,3),np.uint8);img[:]=[18,22,25]
 img[uv[far,1],uv[far,0]]=colors[ids[far]]
 return Image.fromarray(img)
@njit(cache=True)
def composite(image, order, uv, inv, rx,ry, op, rgb):
 h,w=image.shape[:2]
 for i in order:
  u,v=uv[i]
  for y in range(max(0,int(v-ry[i])),min(h,int(v+ry[i])+1)):
   dy=y+0.5-v
   for x in range(max(0,int(u-rx[i])),min(w,int(u+rx[i])+1)):
    dx=x+0.5-u
    q=inv[i,0]*dx*dx+2*inv[i,1]*dx*dy+inv[i,2]*dy*dy
    if q>12:continue
    a=min(.99,op[i]*math.exp(-q*.5))
    if a<1/255:continue
    for k in range(3):image[y,x,k]=rgb[i,k]*a+(1-a)*image[y,x,k]
 return image
def splat_image(R,C,w,h):
 fx,fy,cx,cy=cam.params*np.array([w/cam.width,h/cam.height,w/cam.width,h/cam.height])
 pc=(xyz-C)@R.T
 good=pc[:,2]>.05; ids=np.flatnonzero(good);pc=pc[ids]
 x,y,z=pc.T; uv=pc[:,:2]/z[:,None]*[fx,fy]+[cx,cy]
 J=np.zeros((len(z),2,3));J[:,0,0]=fx/z;J[:,1,1]=fy/z
 J[:,0,2]=-fx*x/z**2;J[:,1,2]=-fy*y/z**2
 JR=J@R;k=JR@cov[ids]@JR.transpose(0,2,1)
 k[:,0,0]+=.3;k[:,1,1]+=.3
 xx,xy,yy=k[:,0,0],k[:,0,1],k[:,1,1]
 inv=np.column_stack((yy,-xy,xx))/(xx*yy-xy**2)[:,None]
 rx=np.sqrt(xx)*3.5;ry=np.sqrt(yy)*3.5
 dx,dy,dz=((xyz[ids]-C)/np.linalg.norm(xyz[ids]-C,axis=1)[:,None]).T
 basis=.4886025119*np.stack([-dy,dz,-dx],axis=1)
 rgb=np.maximum(0,.5+.2820947918*dc[ids]+(sh[ids]*basis[:,None,:]).sum(axis=2))
 vis=(uv[:,0]+rx>=0)&(uv[:,0]-rx<w)&(uv[:,1]+ry>=0)&(uv[:,1]-ry<h)
 order=np.flatnonzero(vis)[np.argsort(z[vis])[::-1]]
 result=composite(np.zeros((h,w,3),np.float32),order,uv,inv,rx,ry,opa[ids],rgb)
 return Image.fromarray(np.uint8(np.clip(result*255,0,255)))
def plate(images,titles,subtitle):
 iw,ih=images[0].size
 sheet=Image.new('RGB',(3*iw,ih+102),'#f4f3ef'); draw=ImageDraw.Draw(sheet)
 for col,(im,label) in enumerate(zip(images,titles)):
  draw.text((col*iw+12,10),label,font=ImageFont.truetype(font_path,24),fill='#142526')
  sheet.paste(im,(col*iw,48))
 draw.text((12,ih+58),subtitle,font=ImageFont.truetype(font_path,19),fill='#273536')
 return sheet

"""使用本轮相机轨迹拼接真实深度，保留尺度一致性诊断。"""
from pathlib import Path
import argparse,json
import numpy as np
import cv2,pycolmap
from plyfile import PlyData,PlyElement

pa=argparse.ArgumentParser();pa.add_argument('capture');a=pa.parse_args();base=Path(a.capture)
meta=json.loads((base/'capture.json').read_text());work=base/'reconstruction'
r=pycolmap.Reconstruction(work/'dataset/sparse/0');cam=r.cameras[1]
k=meta['depth']; c=meta['color'];ext=meta['depth_to_color']
# SDK外参旋转数组按列存储；零畸变已在本轮内参记录中核对。
if any(k['coeffs']) or any(c['coeffs']):raise RuntimeError('需要畸变校正')
Rd=np.array(ext['rotation']).reshape(3,3,order='F');td=np.array(ext['translation'])
y,x=np.mgrid[:k['height'],:k['width']]
rays=np.stack([(x-k['ppx'])/k['fx'],(y-k['ppy'])/k['fy'],np.ones_like(x)],-1)
def load(im):
    raw=cv2.imread(str(base/'depth'/im.name),cv2.IMREAD_UNCHANGED)
    xyz=(rays*(raw*meta['depth_scale_m'])[:,:,None]).reshape(-1,3)@Rd.T+td
    good=(raw.ravel()>0)&(xyz[:,2]>.15)&(xyz[:,2]<6)
    xyz=xyz[good];uv=np.round(xyz[:,:2]/xyz[:,2,None]*[c['fx'],c['fy']]+[c['ppx'],c['ppy']]).astype(int)
    good=(uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<480)
    xyz,uv=xyz[good],uv[good]
    zmap=np.zeros((480,640),np.float32);order=np.argsort(xyz[:,2])[::-1]
    zmap[uv[order,1],uv[order,0]]=xyz[order,2]
    rgb=cv2.imread(str(base/'rgb'/im.name))[:,:,::-1]
    return xyz,uv,rgb,zmap

ratios=[];per=[]
for im in r.images.values():
    _,_,_,zmap=load(im);pose=im.cam_from_world();rs=[]
    for p in im.points2D:
        if not p.has_point3D():continue
        u,v=np.round(p.xy).astype(int)
        if not (2<=u<638 and 2<=v<478):continue
        zsf=(pose.rotation.matrix()@r.points3D[p.point3D_id].xyz+pose.translation)[2]
        patch=zmap[v-2:v+3,u-2:u+3];valid=patch[patch>0]
        if len(valid)>10 and zsf>0:
            rs.append(float(np.median(valid)/zsf))
    if rs:
        per.append({'frame':im.name,'pairs':len(rs),'scale_median':float(np.median(rs))});ratios+=rs
scale=float(np.median(ratios));allpts=[];allcols=[];views={}
for im in r.images.values():
    xyz,uv,rgb,zmap=load(im)
    # 只保留彩色像素处最前层对应深度，避免后层误着色。
    visible=xyz[:,2]<=zmap[uv[:,1],uv[:,0]]+.02
    xyz,uv=xyz[visible][::2],uv[visible][::2]
    R=im.cam_from_world().rotation.matrix();C=im.projection_center()
    allpts.append((xyz/scale)@R+C);allcols.append(rgb[uv[:,1],uv[:,0]])
    views[im.name]={'R':R.tolist(),'C':C.tolist()}
pts=np.concatenate(allpts);colors=np.concatenate(allcols)
_,ids=np.unique(np.floor(pts/(.005/scale)).astype(np.int64),axis=0,return_index=True)
pts,colors=pts[ids],colors[ids]
vertices=np.empty(len(pts),dtype=[(n,'<f4') for n in 'xyz']+[(n,'u1') for n in ['red','green','blue']])
for j,n in enumerate('xyz'):vertices[n]=pts[:,j]
for j,n in enumerate(['red','green','blue']):vertices[n]=colors[:,j]
PlyData([PlyElement.describe(vertices,'vertex')],text=False).write(work/'depth_fused.ply')
(work/'cameras.json').write_text(json.dumps({'params':cam.params.tolist(),'width':cam.width,'height':cam.height,'views':views}))
report={'source':'本轮真实Z16深度及RGB，COLMAP相机轨迹','points':len(pts),'scale_m_per_sfm_unit':scale,'scale_ratio_p10_p90':np.percentile(ratios,[10,90]).tolist(),'per_view':per,'scope':'试验性拼接；尺度由深度配对拟合，未做独立量距验收；玻璃反射和位姿误差可能形成重影'}
(work/'depth_fusion.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in report.items() if k!='per_view'},ensure_ascii=False))

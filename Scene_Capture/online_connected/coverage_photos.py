"""在固定网格上按可用照片的新覆盖和清晰度选择实拍视角。"""
import numpy as np
import cv2


def sample_surface(mesh,limit=22000):
    faces=np.asarray(mesh.triangles)
    points=np.asarray(mesh.vertices)
    chosen=np.linspace(0,len(faces)-1,min(limit,len(faces)),dtype=int)
    triangles=points[faces[chosen]]
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    size=np.linalg.norm(normals,axis=1)
    normals/=np.maximum(size[:,None],1e-10)
    # 平衡大墙面面积和细小桌椅表面；保持采样确定，可复现相同输入。
    area=np.clip(size,1e-8,np.percentile(size,97))
    mass=.5*area/area.sum()+.5/len(area)
    return triangles.mean(axis=1),normals,mass


def supported_faces(color,depth,k,pose,surface):
    centers,normals,_=surface
    camera=(centers-pose[:3,3])@pose[:3,:3]
    z=camera[:,2]
    u=np.rint(camera[:,0]*k['fx']/np.maximum(z,.01)+k['ppx']).astype(int)
    v=np.rint(camera[:,1]*k['fy']/np.maximum(z,.01)+k['ppy']).astype(int)
    ids=np.flatnonzero((z>.3)&(z<6)&(u>=3)&(u<k['width']-3)&(v>=3)&(v<k['height']-3))
    grey=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)
    gradient=np.abs(cv2.Laplacian(grey,cv2.CV_32F))
    contrast=cv2.blur(gradient,(15,15))
    hit=depth[v[ids],u[ids]]
    diff=np.abs(hit-z[ids])
    visible=(hit>.25)&(diff<.06+.035*z[ids])
    ids=ids[visible]
    direction=pose[:3,3]-centers[ids]
    distance=np.linalg.norm(direction,axis=1)
    cosine=np.abs(np.sum(normals[ids]*direction,axis=1))/np.maximum(distance,1e-5)
    sharp=contrast[v[ids],u[ids]]
    score=(.4+.6*cosine)*(.4+.6*sharp/(sharp+8.))/(1+.12*distance)
    values=np.zeros(len(centers),np.float32)
    values[ids]=score
    return values


def select_views(scores,mass,limit):
    ids=np.array(sorted(scores))
    quality=np.asarray([scores[i] for i in ids])
    current=np.zeros(len(mass),np.float32)
    selected=[]
    margins=[]
    for _ in range(min(limit,len(ids))):
        improvement=np.maximum(0.,quality-current)
        # 优先补从未在照片里看见的区域；质量相同时保留确定性顺序。
        gains=np.sum(improvement*(mass*(1+2*(current==0))),axis=1)
        if selected:gains[selected]=-1
        index=int(np.argmax(gains));gain=float(gains[index])
        if gain<=0 or (len(selected)>=12 and gain<.001):break
        selected.append(index);margins.append(gain)
        current=np.maximum(current,quality[index])
    return [int(ids[i]) for i in selected],margins

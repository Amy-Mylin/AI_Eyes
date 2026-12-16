"""在精修照片上离线提出物品标签，使用原深度选可见表面点，跨视角回投后再归组。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from route_notebook import saved_route,photo_sources,source_point,atomic_file


NAMES={'chair':'椅子','computer chair':'椅子','stool':'凳子','table':'桌子','computer desk':'桌子',
       'computer monitor':'显示器','computer screen':'显示器','monitor':'显示器','keyboard':'键盘',
       'door':'门','blackboard':'黑板','whiteboard':'白板','eraser':'擦拭用品'}


def main(folder):
    start=time.monotonic();lab=Path(__file__).resolve().parents[2]/'Moxing/perception_lab'
    weight=lab/'models/yoloe_object_frontend_v1/yoloe-26n-seg-pf.pt'
    sha=hashlib.sha256(weight.read_bytes()).hexdigest()
    if sha!=json.loads((weight.parent/'pf_asset.json').read_text(encoding='utf8'))['sha256']:raise ValueError('检测权重校验不符')
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(lab/'.cache/ultralytics'))
    def local_only(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('物品候选推理只读取本地文件')
    sys.addaudithook(local_only)
    import torch
    from ultralytics import YOLOE
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    torch.set_num_threads(3);cv2.setNumThreads(2)
    model=YOLOE(str(weight));classes=[i for i,name in model.names.items() if name in NAMES]
    device=0 if torch.cuda.is_available() else 'cpu'
    predictor=SegmentationPredictor(overrides=dict(imgsz=960,quantize=32,device=device,batch=1,conf=.38,
        iou=.50,classes=classes,retina_masks=True,agnostic_nms=True,augment=False,compile=False,save=False,verbose=False,task='segment',mode='predict'))
    predictor.setup_model(model=model.model,verbose=False);predictor.done_warmup=True
    route=saved_route(folder,read_only=True);sources=photo_sources(folder,route)
    poses={int(n):np.asarray(T).reshape(4,4) for n,T in json.loads((folder/'graph.json').read_text(encoding='utf8'))['poses']}
    views={};detections=[];raw_count=0
    for n,(root,elapsed) in sources.items():
        img=cv2.imread(str(root/'native/detail-frames'/f'{n}-rgb.png'));raw=cv2.imread(str(root/'registered/depth'/f'{n}.png'),cv2.IMREAD_UNCHANGED)
        k=json.loads((root/'registered/metadata.json').read_text(encoding='utf8'))['color'];h,w=raw.shape
        native_h,native_w=img.shape[:2];views[n]=(raw,k,poses[n])
        result=predictor(source=img,stream=False)[0]
        if result.masks is None:continue
        boxes=result.boxes.data.detach().cpu().numpy();masks=result.masks.data.detach().cpu().numpy()
        for box,mask in zip(boxes,masks):
            name=model.names[int(box[5])]
            if name not in NAMES:continue
            raw_count+=1
            m=(cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0).astype(np.uint8)
            distance=cv2.distanceTransform(m,cv2.DIST_L2,3);inside=(distance>=2)&(raw>=250)&(raw<=6000)
            y,x=np.nonzero(inside)
            if len(x)<18:continue
            median=float(np.median(raw[y,x]));merit=distance[y,x]/(1+abs(raw[y,x]-median)/max(90.,.10*median))
            endpoint=None
            for index in np.argsort(-merit)[::max(1,len(x)//250)][:25]:
                px=[int((x[index]+.5)*native_w/w),int((y[index]+.5)*native_h/h)]
                try:endpoint=source_point(folder,route,n,px);break
                except ValueError:continue
            if not endpoint:continue
            contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if not contours:continue
            c=max(contours,key=cv2.contourArea);poly=cv2.approxPolyDP(c,max(1.,.009*cv2.arcLength(c,True)),True).reshape(-1,2)
            polygon=np.rint((poly+.5)*[native_w/w,native_h/h]-.5).astype(int).tolist()
            # 保留掩膜内部一批真实表面点，用于区分相邻物体和同一物体的不同可见部位。
            within=np.flatnonzero(abs(raw[y,x]-median)<max(180.,.18*median))
            samples=within[np.linspace(0,len(within)-1,min(120,len(within)),dtype=int)] if len(within) else within
            z=raw[y[samples],x[samples]].astype(float)/1000.
            xyz=np.column_stack(((x[samples]-k['ppx'])*z/k['fx'],(y[samples]-k['ppy'])*z/k['fy'],z))
            cloud=xyz@poses[n][:3,:3].T+poses[n][:3,3]
            detections.append(dict(frame=n,name=NAMES[name],model_class=name,score=float(box[4]),elapsed_s=elapsed,
                xyxy=np.rint(box[:4]).astype(int).tolist(),polygon=polygon,pixel=endpoint['pixel'],xyz_m=endpoint['xyz_m'],mask=m,cloud=cloud))
    def sees(a,b):
        raw,k,pose=views[b['frame']];p=(np.asarray(a['xyz_m'])-pose[:3,3])@pose[:3,:3]
        if p[2]<=.25:return False
        u=int(round(p[0]*k['fx']/p[2]+k['ppx']));v=int(round(p[1]*k['fy']/p[2]+k['ppy']))
        if not 1<=u<raw.shape[1]-1 or not 1<=v<raw.shape[0]-1 or not b['mask'][v,u]:return False
        z=raw[v,u]*.001
        return z>.25 and abs(z-p[2])<.085+.020*p[2]
    def overlaps(a,b):
        raw,k,pose=views[b['frame']];xyz=(a['cloud']-pose[:3,3])@pose[:3,:3];z=xyz[:,2]
        u=np.rint(xyz[:,0]*k['fx']/np.maximum(z,.01)+k['ppx']).astype(int)
        v=np.rint(xyz[:,1]*k['fy']/np.maximum(z,.01)+k['ppy']).astype(int)
        valid=(z>.25)&(u>=0)&(u<raw.shape[1])&(v>=0)&(v<raw.shape[0])
        if valid.sum()<15:return False
        x,y=u[valid],v[valid];d=z[valid]
        hit=(b['mask'][y,x]>0)&(raw[y,x]>.25*1000)&(abs(raw[y,x]*.001-d)<.07+.017*d)
        return hit.sum()>=12 and hit.mean()>=.42
    groups=[]
    for candidate in sorted(detections,key=lambda a:-a['score']):
        match=None
        for group in groups:
            if group[0]['name']!=candidate['name'] or any(x['frame']==candidate['frame'] for x in group):continue
            if not sees(candidate,group[0]) or not sees(group[0],candidate):continue
            if any(np.linalg.norm(np.subtract(candidate['xyz_m'],x['xyz_m']))>.55 for x in group):continue
            match=group;break
        if match is None:groups.append([candidate])
        else:match.append(candidate)
    merged=[]
    for group in groups:
        existing=None;frames={o['frame'] for o in group}
        for old in merged:
            if old[0]['name']!=group[0]['name'] or frames&{o['frame'] for o in old}:continue
            votes=[(a['frame'],b['frame']) for a in group for b in old if overlaps(a,b) and overlaps(b,a)]
            if len(votes)>=2 and len({pair[0] for pair in votes}|{pair[1] for pair in votes})>=3:
                existing=old;break
        if existing is None:merged.append(group)
        else:existing.extend(group)
    retained=[]
    for group in merged:
        first=group[0]
        # 至少两个不同时间的实拍都把同一空间位置投回同类目标内部，才进入人工确认列表。
        if not any(abs(o['elapsed_s']-first['elapsed_s'])>=.75 for o in group[1:]):continue
        observations=[{k:v for k,v in o.items() if k not in ('mask','cloud')} for o in group]
        identity=hashlib.sha256(json.dumps([route['map_version'],sha,first['name'],first['frame'],first['pixel']]).encode()).hexdigest()[:20]
        retained.append(dict(id=identity,name=first['name'],observations=observations,source='offline_pc_segmentation'))
    evidence=dict(schema=1,session=folder.name,map_version=route['map_version'],model='YOLOE-26n-seg-pf',model_sha256=sha,
         input_views=len(sources),raw_detections=raw_count,depth_anchored=len(detections),two_view_groups=len(retained),
         candidates=retained,seconds=time.monotonic()-start,device=str(device),runtime_network_calls=0,
         unreviewed=True,source_weight=str(weight),product_license='沿用项目感知模块对开发验证权重的许可边界')
    atomic_file(folder/'route_review/object-candidates.json',evidence)
    print(folder.name,len(sources),raw_count,len(detections),[(r['name'],len(r['observations'])) for r in retained],round(evidence['seconds'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();main(a.folder.resolve())

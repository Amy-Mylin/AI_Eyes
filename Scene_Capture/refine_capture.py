"""把一次采集的原生RGB-D关键帧精修成可独立打开的高斯模型。"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"Main_Control/route_navigation"))
from navigation import Frame
from box_depth_projection import color_depth_map,ReusedDepthVisualMap
from box_cached_match import CachedMatcher
from box_room_links import RoomLinks,disagreement


def inverse(poses):
    poses=np.asarray(poses)
    result=np.tile(np.eye(4),poses.shape[:-2]+(1,1))
    result[...,:3,:3]=np.swapaxes(poses[...,:3,:3],-2,-1)
    result[...,:3,3]=-(result[...,:3,:3]@poses[...,:3,3:4])[...,0]
    return result


def pose_errors(poses,a,b,measurements):
    error=inverse(measurements)@inverse(poses[b])@poses[a]
    return np.column_stack((error[:,:3,3],Rotation.from_matrix(error[:,:3,:3]).as_rotvec()))


def optimize_graph(poses,edges):
    count=len(poses)
    if len(edges)<count-1:
        return poses,dict(applied=False,reason="insufficient_connected_constraints",edges=len(edges))
    neighbors={node:set() for node in range(count)}
    for first,second,_ in edges:
        neighbors[first].add(second);neighbors[second].add(first)
    connected={0};pending=[0]
    while pending:
        node=pending.pop()
        for other in neighbors[node]-connected:
            connected.add(other);pending.append(other)
    if len(connected)!=count:
        return poses,dict(applied=False,reason="disconnected_camera_graph",connected=len(connected),nodes=count)
    a=np.array([edge[0] for edge in edges]);b=np.array([edge[1] for edge in edges])
    measured=np.array([edge[2] for edge in edges])
    def updated(x):
        delta=np.tile(np.eye(4),(count,1,1));x=x.reshape(count-1,6)
        delta[1:,:3,:3]=Rotation.from_rotvec(x[:,3:]).as_matrix()
        delta[1:,:3,3]=x[:,:3]
        return poses@delta
    def residual(x):
        current=updated(x)
        observations=pose_errors(current,a,b,measured)/[.025,.025,.025,.018,.018,.018]
        prior=inverse(poses[1:])@current[1:]
        prior_error=np.column_stack((prior[:,:3,3],Rotation.from_matrix(prior[:,:3,:3]).as_rotvec()))
        return np.r_[observations.ravel(),(prior_error/[.75,.75,.75,.4,.4,.4]).ravel()]
    sparsity=lil_matrix((6*(len(edges)+count-1),6*(count-1)),dtype=int)
    for i,(first,second,_) in enumerate(edges):
        for node in (first,second):
            if node:sparsity[6*i:6*i+6,6*node-6:6*node]=1
    for node in range(1,count):
        row=len(edges)+node-1;sparsity[6*row:6*row+6,6*node-6:6*node]=1
    result=least_squares(residual,np.zeros(6*(count-1)),jac_sparsity=sparsity.tocsr(),
        loss="soft_l1",max_nfev=50)
    adjusted=updated(result.x)
    before=pose_errors(poses,a,b,measured);after=pose_errors(adjusted,a,b,measured)
    stats=dict(applied=True,edges=len(edges),solver_success=bool(result.success),
        translation_before_m=float(np.median(np.linalg.norm(before[:,:3],axis=1))),
        translation_after_m=float(np.median(np.linalg.norm(after[:,:3],axis=1))))
    if not np.all(np.isfinite(adjusted)) or stats["translation_after_m"]>stats["translation_before_m"]:
        return poses,dict(stats,applied=False,reason="optimization_did_not_improve")
    return adjusted,stats


def refine(capture,output,brush,steps=4000,minimum_views=5):
    output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    observed_ms=None
    def status(phase,**values):
        state=dict(phase=phase,elapsed_s=time.monotonic()-started,observed_ms=observed_ms,**values)
        (output/"refine-state.tmp").write_text(json.dumps(state,ensure_ascii=False),encoding="utf8")
        os.replace(output/"refine-state.tmp",output/"refine-state.json")
        print(json.dumps(state,ensure_ascii=False),flush=True)
    records=list(map(json.loads,(capture/"detail-frames/frames.jsonl").read_text(encoding="utf8").splitlines()))
    counts=Counter(record["epoch"] for record in records)
    if not counts:raise ValueError("这次采集没有可用彩深关键帧")
    root=counts.most_common(1)[0][0]
    chosen=[record for record in records if record["epoch"]==root]
    observed_ms=max(record["rgb_t_ms"] for record in chosen)
    if len(chosen)>48:chosen=[chosen[index] for index in np.linspace(0,len(chosen)-1,48).astype(int)]
    if len(chosen)<minimum_views:raise ValueError("可用关键帧不足，需要更多有重叠的场景")
    cal=json.loads((capture/"calibration.json").read_text(encoding="utf8"))
    matcher=RoomLinks(output);frames=[];features=[];depths=[]
    matcher.visual=ReusedDepthVisualMap();matcher.visual.matcher=CachedMatcher()
    status("读取彩深关键帧",root=root,keyframes=len(chosen))
    for record in chosen:
        stem=record["stem"]
        if Path(stem).name!=stem:raise ValueError("关键帧文件名无效")
        rgb=cv2.imread(str(capture/"detail-frames"/(stem+"-rgb.png")))
        depth=cv2.imread(str(capture/"detail-frames"/(stem+"-depth.png")),-1)
        if rgb is None or depth is None:raise ValueError("关键帧图像缺失")
        number=int(record["frame_id"])
        frame=Frame(capture.name,"refine","refine","rgbd",str(number),number,int(record["depth_frame_id"]),
            record["rgb_t_ms"],record["depth_t_ms"],"timestamp_domain.system_time","timestamp_domain.system_time",rgb,depth,cal)
        frames.append(frame);depths.append(color_depth_map(frame));features.append(matcher.visual.features(frame,depths[-1]))
    def estimate(first,second):
        relative,quality=matcher.visual.estimate(features[first],features[second],cal)
        if relative is None or quality["inliers"]<35 or quality["inlier_ratio"]<.65:return None
        if quality["reprojection_median_px"]>1.6 or min(quality["inlier_span_px"])<65:return None
        if not matcher._depth_support(features[first],features[second],relative,cal):return None
        return relative
    status("校正相机位姿",root=root,keyframes=len(chosen))
    edges=[]
    for first in range(len(chosen)):
        for second in range(first+1,len(chosen)):
            forward=estimate(first,second)
            if forward is None:continue
            reverse=estimate(second,first)
            if reverse is None:continue
            distance,angle=disagreement(np.eye(4),reverse@forward)
            if distance<=.04 and angle<=2.5:edges.append((first,second,forward))
    initial=np.array([record["T_epoch_camera"] for record in chosen])
    neighbors={node:set() for node in range(len(chosen))}
    for first,second,_ in edges:
        neighbors[first].add(second);neighbors[second].add(first)
    components=[];unvisited=set(neighbors)
    while unvisited:
        component=set();pending=[min(unvisited)]
        while pending:
            node=pending.pop()
            if node in component:continue
            component.add(node);pending.extend(neighbors[node]-component)
        unvisited-=component;components.append(component)
    selected=sorted(max(components,key=len))
    if len(selected)<minimum_views:raise ValueError("清晰关键帧之间的重叠不足，请补拍连接区域")
    original_count=len(chosen)
    reindex={old:new for new,old in enumerate(selected)}
    edges=[(reindex[first],reindex[second],measurement) for first,second,measurement in edges if first in reindex and second in reindex]
    skipped=[record["stem"] for index,record in enumerate(chosen) if index not in reindex]
    chosen=[chosen[index] for index in selected];frames=[frames[index] for index in selected]
    depths=[depths[index] for index in selected];initial=initial[selected]
    observed_ms=max(record["rgb_t_ms"] for record in chosen)
    adjusted,stats=optimize_graph(initial,edges)
    stats.update(original_keyframes=original_count,used_keyframes=len(chosen),unconnected_keyframes=skipped)
    (output/"pose-refinement.json").write_text(json.dumps(stats,indent=2))
    (output/"poses.json").write_text(json.dumps({record["stem"]:pose.tolist() for record,pose in zip(chosen,adjusted)}))
    data=output/"data";images=data/"images";sparse=data/"sparse/0"
    images.mkdir(parents=True,exist_ok=True);sparse.mkdir(parents=True,exist_ok=True)
    k=cal["color"]
    (sparse/"cameras.txt").write_text("1 PINHOLE "+" ".join(str(k[key]) for key in ("width","height","fx","fy","ppx","ppy"))+"\n")
    points=[];colors=[]
    with (sparse/"images.txt").open("w") as stream:
        for index,(record,frame,pose,depth) in enumerate(zip(chosen,frames,adjusted,depths),1):
            name=record["stem"]+".png";cv2.imwrite(str(images/name),frame.rgb)
            rotation=pose[:3,:3].T;translation=-rotation@pose[:3,3]
            quaternion=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
            stream.write(str(index)+" "+" ".join(map(str,[*quaternion,*translation]))+" 1 "+name+"\n\n")
            y,x=np.nonzero((depth[::6,::6]>.25)&(depth[::6,::6]<4));y*=6;x*=6;z=depth[y,x]
            xyz=np.column_stack(((x-k["ppx"])*z/k["fx"],(y-k["ppy"])*z/k["fy"],z))@pose[:3,:3].T+pose[:3,3]
            points.append(xyz);colors.append(frame.rgb[y,x,::-1])
    points=np.vstack(points);colors=np.vstack(colors)
    if not len(points):raise ValueError("关键帧中没有0.25至4米范围内的有效表面")
    _,at=np.unique(np.floor(points/.015).astype(np.int32),axis=0,return_index=True)
    if len(at)>120000:at=at[np.linspace(0,len(at)-1,120000).astype(int)]
    with (sparse/"points3D.txt").open("w") as stream:
        for index,row in enumerate(at,1):stream.write(str(index)+" "+" ".join(map(str,[*points[row],*colors[row]]))+" 0\n")
    status("精修高斯模型",root=root,keyframes=len(chosen),steps=steps)
    fit=output/"fit";fit.mkdir(exist_ok=True)
    args=[str(brush),str(data.resolve()),"--seed","42","--total-steps",str(steps),"--sh-degree","1",
        "--max-splats","350000","--refine-every","100","--growth-select-fraction",".2",
        "--export-every",str(steps),"--export-path",str(fit.resolve()),"--eval-split-every","8"]
    with (output/"brush.log").open("wb") as log:
        result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,
            **({"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}),timeout=1800)
    result.check_returncode()
    model=fit/f"export_{steps}.ply"
    if not model.is_file():raise RuntimeError("精修结束但没有生成模型")
    header,body=model.read_bytes().split(b"end_header\n",1)
    fields=[line.split()[-1].decode() for line in header.splitlines() if line.startswith(b"property float ")]
    rows=np.frombuffer(body,dtype="<f4").reshape(-1,len(fields))
    center=np.median(rows[:,[fields.index(name) for name in ("x","y","z")]],axis=0)
    directions=center-adjusted[:,:3,3]
    directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-8)
    scores=np.sum(adjusted[:,:3,2]*directions,axis=1)
    view=adjusted[int(np.argmax(scores))]
    coverage=dict(saved_keyframes=len(records),selected_epoch=root,selected_epoch_keyframes=original_count,used_keyframes=len(chosen),saved_epochs=sorted(counts))
    coverage['source_epochs']=sorted({record.get('source_epoch',record['epoch']) for record in records})
    coverage['selected_source_epochs']=sorted({record.get('source_epoch',record['epoch']) for record in chosen})
    status("完成",root=root,view_space=chosen[0].get('alignment_space',f'epoch-{root}'),
        model=str(model),bytes=model.stat().st_size,view_pose=view.tolist(),coverage=coverage)
    return model


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("capture",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--brush",type=Path,required=True);parser.add_argument("--steps",type=int,default=4000)
    parser.add_argument("--minimum-views",type=int,choices=(2,5),default=5)
    args=parser.parse_args()
    cv2.setNumThreads(3)
    refine(args.capture,args.output,args.brush,args.steps,args.minimum_views)

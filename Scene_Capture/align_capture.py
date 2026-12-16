"""将已保存RGB-D关键帧按实测跨帧约束对齐，保留每一个不连通区域。"""
import argparse,json,itertools,time,sys,os,hashlib,uuid
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"Main_Control/route_navigation"))
from navigation import Frame
from box_depth_projection import color_depth_map,ReusedDepthVisualMap
from box_room_links import RoomLinks,disagreement
from box_persistent_surface import PersistentSurface
from box_room_export import write_gaussians
from box_alignment_cache import PairCache,valid_edge,canonical
from box_cached_match import CachedMatcher


def components(count,edges):
    neighbors={i:set() for i in range(count)}
    for edge in edges:
        neighbors[edge["i"]].add(edge["j"]);neighbors[edge["j"]].add(edge["i"])
    remaining=set(neighbors);groups=[]
    while remaining:
        group=set();todo=[min(remaining)]
        while todo:
            node=todo.pop()
            if node in group:continue
            group.add(node);todo.extend(neighbors[node]-group)
        remaining-=group;groups.append(sorted(group))
    return sorted(groups,key=lambda nodes:(-len(nodes),nodes[0]))


def fit_component(nodes,edges,records):
    index={node:slot for slot,node in enumerate(nodes)}
    ordered=sorted(edges,key=lambda edge:-edge["inliers"])
    poses={nodes[0]:np.array(records[nodes[0]]["T_epoch_camera"],float)}
    while len(poses)<len(nodes):
        changed=False
        for edge in ordered:
            first,second=edge["i"],edge["j"];relative=np.array(edge["M"])
            if first in poses and second not in poses:
                poses[second]=poses[first]@np.linalg.inv(relative);changed=True
            elif second in poses and first not in poses:
                poses[first]=poses[second]@relative;changed=True
        if not changed:raise ValueError("相机约束图未连接")
    base=np.array([poses[node] for node in nodes])
    if len(nodes)<2:return base,dict(edges=0,optimized=False)
    a=np.array([index[e["i"]] for e in edges]);b=np.array([index[e["j"]] for e in edges])
    measured_inverse=np.linalg.inv(np.array([e["M"] for e in edges]))
    def updated(x):
        delta=np.tile(np.eye(4),(len(nodes),1,1));x=x.reshape(-1,6)
        delta[1:,:3,:3]=Rotation.from_rotvec(x[:,3:]).as_matrix();delta[1:,:3,3]=x[:,:3]
        return base@delta
    def errors(p):
        residual=measured_inverse@np.linalg.inv(p[b])@p[a]
        return np.column_stack((residual[:,:3,3],Rotation.from_matrix(residual[:,:3,:3]).as_rotvec()))
    def objective(x):
        return (errors(updated(x))/[.025,.025,.025,.018,.018,.018]).ravel()
    sparse=lil_matrix((len(edges)*6,(len(nodes)-1)*6),dtype=int)
    for row,(first,second) in enumerate(zip(a,b)):
        for node in (first,second):
            if node:sparse[6*row:6*row+6,6*(node-1):6*node]=1
    solved=least_squares(objective,np.zeros((len(nodes)-1)*6),jac_sparsity=sparse.tocsr(),loss="soft_l1",max_nfev=65)
    adjusted=updated(solved.x);residual=errors(adjusted)
    distances=np.linalg.norm(residual[:,:3],axis=1);angles=np.degrees(np.linalg.norm(residual[:,3:],axis=1))
    return adjusted,dict(edges=len(edges),optimized=True,solver_success=bool(solved.success),
        translation_p50_p90_m=np.percentile(distances,[50,90]).tolist(),rotation_p50_p90_deg=np.percentile(angles,[50,90]).tolist(),
        outlier_edges=[k for k,(d,a) in enumerate(zip(distances,angles)) if d>.08 or a>4])


def align_capture(capture,output,cache_dir=None,feature_method='orb'):
    output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    records=[json.loads(line) for line in (capture/"detail-frames/frames.jsonl").read_text(encoding="utf8").splitlines()]
    calibration=json.loads((capture/"calibration.json").read_text())
    stage={};tick=time.monotonic()
    calibration_hash=hashlib.sha256((capture/'calibration.json').read_bytes()).digest()
    algorithm=hashlib.sha256(calibration_hash)
    import navigation
    for code in (HERE/'align_capture.py',HERE/'box_room_links.py',HERE/'box_cached_match.py',
                 HERE/'box_depth_projection.py',HERE/'box_alignment_cache.py',Path(navigation.__file__)):
        algorithm.update(hashlib.sha256(code.read_bytes()).digest())
    algorithm.update((cv2.__version__+'|'+np.__version__+'|'+feature_method).encode())
    native=HERE/'depth_projection.so'
    if native.exists():algorithm.update(hashlib.sha256(native.read_bytes()).digest())
    pairs=PairCache(cache_dir,algorithm.hexdigest()) if cache_dir is not None else None
    frame_keys=[]
    matcher=RoomLinks(output);features=[];frames=[];depths=[];errors=[]
    matcher.visual=ReusedDepthVisualMap();matcher.visual.matcher=CachedMatcher()
    if feature_method=='sift':
        matcher.visual.orb=cv2.SIFT_create(nfeatures=1600)
        matcher.visual.matcher=CachedMatcher(cv2.NORM_L2)
    elif feature_method!='orb':raise ValueError('不支持的特征方法')
    for record in records:
        stem=record["stem"]
        if Path(stem).name!=stem:raise ValueError("无效关键帧名")
        content=hashlib.sha256(calibration_hash)
        for suffix in ('rgb','depth'):
            content.update(hashlib.sha256((capture/'detail-frames'/(stem+'-'+suffix+'.png')).read_bytes()).digest())
        frame_keys.append(content.hexdigest())
        rgb=cv2.imread(str(capture/"detail-frames"/(stem+"-rgb.png")));depth=cv2.imread(str(capture/"detail-frames"/(stem+"-depth.png")),-1)
        frame=Frame(capture.name,"alignment","alignment","rgbd",str(record["frame_id"]),record["frame_id"],record["depth_frame_id"],
            record["rgb_t_ms"],record["depth_t_ms"],"timestamp_domain.system_time","timestamp_domain.system_time",rgb,depth,calibration)
        frames.append(frame);depths.append(color_depth_map(frame))
        try:features.append(matcher.visual.features(frame,depths[-1]))
        except ValueError as error:features.append(None);errors.append(dict(stem=stem,reason=str(error)))
    stage['read_features_projection']=time.monotonic()-tick;tick=time.monotonic()
    source_hash=hashlib.sha256(algorithm.digest())
    source_hash.update(json.dumps(records,sort_keys=True).encode())
    source_hash.update(canonical(frame_keys))
    signature=source_hash.hexdigest()
    cache=output/'edges-v3.json';cached={}
    try:
        cached=json.loads(cache.read_text())
        if not isinstance(cached,dict):raise ValueError('整图缓存格式无效')
        checksum=cached.pop('checksum')
        if checksum!=hashlib.sha256(canonical(cached)).hexdigest():raise ValueError('整图缓存校验失败')
        if cached.get('schema')!=3 or not isinstance(cached.get('edges'),list):raise ValueError('整图缓存格式无效')
        seen=set()
        for edge in cached['edges']:
            i,j=edge['i'],edge['j']
            if (not valid_edge(edge) or type(i) is not int or type(j) is not int or not 0<=i<j<len(records)
                or (i,j) in seen or edge['cross_epoch']!=(records[i]['epoch']!=records[j]['epoch'])):raise ValueError('整图缓存约束无效')
            seen.add((i,j))
    except (OSError,ValueError,KeyError,TypeError):cached={}
    if cached.get('signature')==signature:
        edges=cached["edges"]
        if pairs is not None:pairs.count['full_snapshot_hit']+=1
    else:
        edges=[]
        def estimate(i,j):
            if features[i] is None or features[j] is None:return None
            relative,q=matcher.visual.estimate(features[i],features[j],calibration)
            if relative is None or q["inliers"]<35 or q["inlier_ratio"]<.65 or q["reprojection_median_px"]>1.6:return None
            if min(q["inlier_span_px"])<65 or max(q["inlier_span_px"])<140:return None
            if not matcher._depth_support(features[i],features[j],relative,calibration):return None
            return relative,q
        for i,j in itertools.combinations(range(len(records)),2):
            if pairs is not None:
                hit,edge=pairs.read(frame_keys[i],frame_keys[j])
                if hit:
                    if edge is not None:edges.append(dict(edge,i=i,j=j,cross_epoch=records[i]['epoch']!=records[j]['epoch']))
                    continue
            forward=estimate(i,j)
            if forward is None:
                if pairs is not None:pairs.write(frame_keys[i],frame_keys[j],None)
                continue
            reverse=estimate(j,i)
            if reverse is None:
                if pairs is not None:pairs.write(frame_keys[i],frame_keys[j],None)
                continue
            distance,angle=disagreement(np.eye(4),reverse[0]@forward[0])
            edge=None if distance>.04 or angle>2.5 else dict(M=forward[0].tolist(),inliers=min(forward[1]['inliers'],reverse[1]['inliers']))
            if pairs is not None:pairs.write(frame_keys[i],frame_keys[j],edge)
            if edge is not None:edges.append(dict(edge,i=i,j=j,cross_epoch=records[i]['epoch']!=records[j]['epoch']))
        temporary=output/('edges-'+uuid.uuid4().hex+'.tmp')
        content=dict(schema=3,signature=signature,edges=edges)
        content['checksum']=hashlib.sha256(canonical(content)).hexdigest()
        temporary.write_text(json.dumps(content))
        os.replace(temporary,cache)
    stage['pair_matching']=time.monotonic()-tick;tick=time.monotonic()
    # 剔除闭环中明显冲突的约束，重新分组；独立区域继续保留。
    for _ in range(3):
        rejected=set()
        for nodes in components(len(records),edges):
            subset=[edge for edge in edges if edge["i"] in nodes and edge["j"] in nodes]
            _,quality=fit_component(nodes,subset,records)
            rejected.update(id(subset[k]) for k in quality.get("outlier_edges",[]))
        if not rejected:break
        edges=[edge for edge in edges if id(edge) not in rejected]
    bridges=[]
    for edge in edges:
        if not edge["cross_epoch"]:continue
        other=[item for item in edges if item is not edge]
        connected=next(group for group in components(len(records),other) if edge["i"] in group)
        if edge["j"] not in connected:bridges.append(edge)
    bridge_ids={id(edge) for edge in bridges}
    edges=[edge for edge in edges if id(edge) not in bridge_ids]
    # 不收敛或仍有矛盾的分组退回独立图像，保留观测而不发布错误连接。
    rejected=set()
    for nodes in components(len(records),edges):
        subset=[edge for edge in edges if edge["i"] in nodes and edge["j"] in nodes]
        _,quality=fit_component(nodes,subset,records)
        if not quality.get("solver_success",True) or quality.get("outlier_edges"):
            rejected.update(id(edge) for edge in subset)
    edges=[edge for edge in edges if id(edge) not in rejected]
    stage['pose_graph']=time.monotonic()-tick;tick=time.monotonic()
    version=str(time.time_ns())
    groups=[]
    for group_id,nodes in enumerate(components(len(records),edges),1):
        subset=[edge for edge in edges if edge["i"] in nodes and edge["j"] in nodes]
        poses,quality=fit_component(nodes,subset,records)
        surface=PersistentSurface()
        fused=[]
        for node,pose in zip(nodes,poses):
            if surface.observe(frames[node],pose,depths[node],force=True):fused.append(records[node]["stem"])
        filename=f"aligned-{version}-group-{group_id}.ply"
        if len(surface.rows):write_gaussians(surface.rows,output/filename)
        else:filename=None
        view=poses[0]
        if len(surface.rows):
            direction=np.median(surface.rows[:,:3],axis=0)-poses[:,:3,3]
            direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-8)
            view=poses[int(np.argmax(np.sum(poses[:,:3,2]*direction,axis=1)))]
        groups.append(dict(id=group_id,epochs=sorted({records[n]["epoch"] for n in nodes}),keyframes=len(nodes),stems=[records[n]["stem"] for n in nodes],fused_stems=fused,view_pose=view.tolist(),
            file=filename,gaussians=len(surface.rows),poses={records[n]["stem"]:pose.tolist() for n,pose in zip(nodes,poses)},quality=quality))
    manifest=dict(capture_id=capture.name,version=version,signature=signature,source_keyframes=len(records),source_epochs=sorted({r["epoch"] for r in records}),
        pending_bridges=[dict(first=records[edge["i"]]["stem"],second=records[edge["j"]]["stem"],reason="single_cross_epoch_bridge") for edge in bridges],
        groups=groups,feature_errors=errors,seconds=time.monotonic()-started,
        stage_seconds=dict(stage,fuse_export=time.monotonic()-tick),cache=dict(pairs.count) if pairs is not None else None,
        statement="各组内部由双向RGB-D约束对齐，不同组使用独立坐标；不把独立组摆成同一房间")
    temporary=output/('atlas-'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    os.replace(temporary,output/"atlas.json")
    print(json.dumps(dict(seconds=manifest["seconds"],groups=[{k:g[k] for k in ("id","epochs","keyframes","gaussians","quality")} for g in groups]),ensure_ascii=False),flush=True)
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("capture",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args();cv2.setNumThreads(3);align_capture(args.capture,args.output)


def aligned_input(capture,output,manifest):
    """精修读取已经对齐的独立组，原始epoch和stem仍可追溯。"""
    import shutil
    output.mkdir(parents=True,exist_ok=True)
    frames=output/"detail-frames";frames.mkdir(exist_ok=True)
    shutil.copyfile(capture/"calibration.json",output/"calibration.json")
    original={record["stem"]:record for record in committed_source_records(capture)}
    records=[]
    for group in manifest["groups"]:
        for stem,pose in group["poses"].items():
            record=dict(original[stem],source_epoch=original[stem]["epoch"],epoch=group["id"],T_epoch_camera=pose,
                alignment_space=f"group-{group['id']}-{group['stems'][0]}")
            records.append(record)
            for kind in ("rgb","depth"):
                name=stem+"-"+kind+".png"
                shutil.copyfile(capture/"detail-frames"/name,frames/name)
    (frames/"frames.jsonl").write_text("".join(json.dumps(record)+"\n" for record in records),encoding="utf8")
    return output


def committed_source_records(folder):
    return [json.loads(line) for line in (folder/"detail-frames/frames.jsonl").read_text(encoding="utf8").splitlines()]


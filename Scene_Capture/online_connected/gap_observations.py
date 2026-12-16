"""从原录像保存断点内看得见的局部表面，用时间两侧相互独立的实拍约束核验房间坐标。"""
import argparse
from collections import defaultdict,deque
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scan_session import atomic_json
from box_recorded_frames import recorded_frames,recording_index
from recover_keyviews import KeyViews
from repair_intervals import inverse,disagreement


def source_ranges(index,gaps,hz,anchors):
    ids=sorted(index,key=lambda n:index[n][0])
    for left,right in gaps:
        middle=[];last=-np.inf
        for n in ids:
            if left<n<right and index[n][0]-last>=1000/hz:
                middle.append(n);last=index[n][0]
        if not middle:continue
        surrounding=[n for n in anchors if n not in middle and
            min(abs(index[n][0]-index[middle[0]][0]),abs(index[n][0]-index[middle[-1]][0]))<2300]
        yield middle,surrounding


def path_votes(order,views,world,roots,edges):
    found={}
    for n in order:
        if n in world:
            found[n]=[([n],world[n],roots[n],[])]
            continue
        options=[]
        for other,relative,proof in edges[n]:
            for nodes,pose,anchors,matches in found.get(other,[]):
                if len(nodes)>5 or abs(views[n].stamp-views[nodes[0]].stamp)>2.6:continue
                options.append((nodes+[n],pose@relative,anchors,matches+[proof]))
        # 单侧同时保留不同实测锚点；每个起点只取证据较强的短路径。
        options.sort(key=lambda v:(len(v[0]),-min(e['inliers'] for e in v[3])))
        choices={}
        for v in options:choices.setdefault(v[0][0],v)
        found[n]=list(choices.values())[:5]
    return found


def emit_fragment(path,samples,poses):
    points=[];colors=[]
    for number in sorted(poses)[::max(1,(len(poses)+47)//48)]:
        xyz,rgb=samples[number]
        matrix=poses[number]
        points.append(xyz@matrix[:3,:3].T+matrix[:3,3]);colors.append(rgb)
    xyz=np.vstack(points);rgb=np.vstack(colors)
    if len(xyz)<100:return 0
    cells=np.floor(xyz/.025).astype(np.int32)
    _,keep=np.unique(cells,axis=0,return_index=True)
    xyz=xyz[keep];rgb=rgb[keep]
    packed=np.empty(len(keep),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    packed['xyz']=xyz;packed['rgb']=rgb
    with path.open('wb') as stream:
        stream.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(keep))+
                      '\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        packed.tofile(stream)
    return len(keep)


def anchored_paths(sequence,targets,views,world,roots,edges):
    left=path_votes(sequence,views,world,roots,edges)
    right=path_votes(reversed(sequence),views,world,roots,edges)
    for n in sorted(targets-world.keys()):
        best=None
        for a,p,ra,ma in left[n]:
            for b,q,rb,mb in right[n]:
                if ra&rb or set(a[:-1])&set(b[:-1]):continue
                delta,angle=disagreement(p,q)
                if delta>.07 or angle>3.5:continue
                score=min(m['inliers'] for m in ma+mb)/(len(a)+len(b)+12*delta+angle)
                if best is None or score>best[0]:
                    best=(score,dict(frame=n,stamp_s=views[n].stamp,pose=(p if len(a)<=len(b) else q).ravel().tolist(),
                        anchors=sorted(ra|rb),paths=[a,b],hops=max(len(a),len(b))-1,
                        inliers=[min(m['inliers'] for m in ma),min(m['inliers'] for m in mb)],
                        held_px=max(m['held_px'] for m in ma+mb),held_depth_m=max(m['held_depth_m'] for m in ma+mb),
                        anchor_difference_m=delta,anchor_difference_deg=angle,method='two_disjoint_temporal_RGBD_paths'))
        if best:yield best[1]


def run(source,record,previous,output,hz):
    start=time.monotonic();output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(2);cv2.setRNGSeed(15734)
    data=json.loads(previous.read_text())
    if Path(data['source']).resolve()!=source.resolve() or Path(data['run']).resolve()!=record.resolve():raise ValueError('原片和补建批次不符')
    graph=json.loads((record/'graph.json').read_text())
    version_data=json.dumps(sorted(graph['poses']),separators=(',',':'),allow_nan=False).encode()
    version=hashlib.sha256(version_data+b'\n'+hashlib.sha256((record/'tracking.jsonl').read_bytes()).digest()).hexdigest()
    if data['map_version']!=version:raise ValueError('原地图已更新')
    first_camera=np.eye(4);first_camera[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
    world={int(n):np.asarray(p).reshape(4,4) for n,p in graph['poses']}
    roots={n:{n} for n in world};original_nodes=set(roots)
    before={r['frame'] for r in data['accepted']}
    for r in data['accepted']:
        world[r['frame']]=np.asarray(r['pose']).reshape(4,4);roots[r['frame']]=set(r['anchors'])
    index,_=recording_index(source)
    ranges=list(source_ranges(index,data['gaps'],hz,original_nodes))
    required={n for middle,near in ranges for n in middle+near}
    views={};samples={};engine=KeyViews(640,700)
    for f,_ in recorded_frames(source,full=True,frame_ids=required):
        if abs(f.rgb_timestamp_ms-f.depth_timestamp_ms)>40:continue
        v=engine.extract(f);n=v.number;views[n]=v
        depth=v.depth[::5,::5];y,x=np.nonzero((depth>=.25)&(depth<6));d=depth[y,x];u=x*10;w=y*10
        xyz=np.column_stack(((u-engine.k['ppx'])*d/engine.k['fx'],(w-engine.k['ppy'])*d/engine.k['fy'],d))
        color=cv2.resize(f.rgb,(engine.k['width'],engine.k['height']),interpolation=cv2.INTER_AREA)
        samples[n]=(xyz,np.ascontiguousarray(color[w,u,::-1]))
    sections=[];accepted=[];all_target=set();local_observed=set();held_errors=[];held_total=0
    with (output/'edges.jsonl').open('w') as log:
        for group,(middle,near) in enumerate(ranges,1):
            target=set(middle)&views.keys();all_target.update(target)
            sequence=sorted((target|set(near))&views.keys(),key=lambda n:views[n].stamp)
            edges=defaultdict(list)
            for j,n in enumerate(sequence):
                for other in reversed(sequence[:j]):
                    if views[n].stamp-views[other].stamp>1.12:break
                    if n not in target and other not in target:continue
                    match=engine.match(views[n],views[other])
                    if match is None:continue
                    relative=match.pop('a_to_b');edges[n].append((other,relative,match));edges[other].append((n,inverse(relative),match))
                    log.write(json.dumps(dict(a=n,b=other,a_to_b=relative.ravel().tolist(),**match))+'\n')
            accepted.extend(anchored_paths(sequence,target,views,world,roots,edges))
            # 将部分已知原片机位整批藏起，检查同一推算方法能否靠两端找回其位置。
            held=set(sorted(target&before)[1::3]);held_total+=len(held)
            available={i:p for i,p in world.items() if i not in held}
            for check in anchored_paths(sequence,held,views,available,roots,edges):
                n=check['frame']
                distance,angle=disagreement(world[n],np.asarray(check['pose']).reshape(4,4))
                held_errors.append({'frame':n,'distance_m':distance,'angle_deg':angle})
            # 片段单独看，只沿经过双向图像和原深度核对的边放相机。
            todo=set(target);section=0
            while todo:
                root=min(todo);pose={root:first_camera};queue=deque([root]);todo.remove(root)
                while queue:
                    current=queue.popleft()
                    for other,relative,_ in sorted(edges[current],key=lambda v:-v[2]['inliers']):
                        if other not in todo:continue
                        pose[other]=pose[current]@inverse(relative);todo.remove(other);queue.append(other)
                if len(pose)<3:continue
                section+=1;asset=f'local-{group}-{section}.ply';count=emit_fragment(output/asset,samples,pose)
                if not count:continue
                local_observed.update(pose);sections.append(dict(group=group,section=section,asset=asset,points=count,
                    coordinate='local_only',frames=sorted(pose),first_camera=first_camera.ravel().tolist()))
    all_accepted=data['accepted']+accepted
    if len({r['frame'] for r in all_accepted})!=len(all_accepted):raise ValueError('补建帧重复')
    record_count=len(all_target|before)
    result=dict(data,accepted=all_accepted,target_frames=record_count,extra_paths=len(accepted),previous_targets=data['target_frames'],
                previous_accepted=len(before),fragment_seconds=time.monotonic()-start,held_views=held_total,held_recovered=held_errors)
    atomic_json(output/'recovery.json',result)
    atomic_json(output/'local-sections.json',dict(run=record.name,map_version=version,origin='after_save_raw_RGBD',
                sections=sections,covered_targets=len(local_observed),sampled=record_count,rooms_linked=0))
    if sections:atomic_json(output/'local-current.json',sections[-1])
    print(record.name,'new',len(accepted),'total',len(all_accepted),'sampled',record_count,'local',len(local_observed),'sections',len(sections),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','record','previous','output'):p.add_argument(name,type=Path)
    p.add_argument('--hz',type=float,default=6.)
    a=p.parse_args();run(a.source,a.record,a.previous,a.output,a.hz)

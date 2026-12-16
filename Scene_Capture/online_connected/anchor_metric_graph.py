"""用两条互不共享中间帧的实测彩深约束，将缺口内的机位逐一核对到原地图。"""
import argparse
from collections import defaultdict
import heapq
import json
from pathlib import Path

import numpy as np
from metric_pose_graph import delta,invert,select_consistent


def estimate(n,links,root_pose,root_sources,times):
    if n not in links:return None
    votes=[];visited=set();heap=[];seq=0
    for other,T,e in links[n][:18]:
        seq+=1;heapq.heappush(heap,(1,-min(180,e['inliers']),seq,(n,other),T,(e,)))
    while heap and len(votes)<75:
        depth,negative,_,path,T,proof=heapq.heappop(heap);last=path[-1]
        identity=(path[1],last)
        if identity in visited:continue
        visited.add(identity)
        if last in root_pose:
            votes.append((path,root_pose[last]@T,root_sources[last],proof));continue
        if depth>=4 or len(visited)>260:continue
        for other,extra,e in links[last][:15]:
            if other in path:continue
            seq+=1;heapq.heappush(heap,(depth+1,max(negative,-e['inliers']),seq,path+(other,),extra@T,proof+(e,)))
    candidates=[]
    for i,(a,P,ra,ma) in enumerate(votes):
        aa=a[-1]
        for b,Q,rb,mb in votes[i+1:]:
            bb=b[-1]
            if aa==bb or set(a[1:])&set(b[1:]) or ra&rb or abs(times[aa]-times[bb])<.75:continue
            displacement,turn=delta(root_pose[aa],root_pose[bb])
            if displacement<.07 and turn<5:continue
            error,angle=delta(P,Q)
            if error>.075 or angle>3.5:continue
            strength_a=min(m['inliers'] for m in ma);strength_b=min(m['inliers'] for m in mb)
            merit=min(160,strength_a,strength_b)/(len(ma)+len(mb)+12*error+.2*angle)
            candidates.append((merit,P if len(ma)<len(mb) or (len(ma)==len(mb) and strength_a>=strength_b) else Q,
                        a,b,sorted(ra|rb),[strength_a,strength_b],max(e['depth_error_m'] for e in ma+mb),error,angle))
    if not candidates:return None
    candidates.sort(key=lambda c:-c[0]);best=candidates[0]
    for c in candidates[1:]:
        if c[0]<.75*best[0]:break
        d,deg=delta(c[1],best[1])
        if d>.12 or deg>5:return None
    _,pose,a,b,anchors,counts,depth_error,dist,angle=best
    return dict(frame=n,pose=pose.ravel().tolist(),stamp_s=times[n],paths=[a,b],anchors=anchors,inliers=counts,
                hops=max(len(a),len(b))-1,held_depth_m=depth_error,anchor_difference_m=dist,anchor_difference_deg=angle,
                method='two_vertex_disjoint_measured_RGBD_chains')


def run(data,edges,base,run,out):
    meta=json.loads((data/'views.json').read_text(encoding='utf8'));results=json.loads(base.read_text(encoding='utf8'))
    if meta['map_version']!=results['map_version'] or meta['capture']!=run.name:raise ValueError('原始图版本不一致')
    times={r['frame']:r['stamp_s'] for r in meta['rows']}
    world={r['frame']:np.asarray(r['pose']).reshape(4,4) for r in meta['rows'] if r['pose'] is not None}
    contested=set(results.get('common_disagreement',[]))
    prior={r['frame']:r for r in results['accepted'] if r['frame'] in times and r['frame'] not in contested};root={n:{n} for n in world}
    links=defaultdict(list)
    for e in select_consistent([json.loads(s) for s in edges.read_text().splitlines()]):
        if e['cycle_votes']<1:continue
        a,b=e['a'],e['b'];T=np.asarray(e['T']).reshape(4,4)
        links[a].append((b,T,e));links[b].append((a,invert(T),e))
    for v in links.values():v.sort(key=lambda t:-(min(t[2]['inliers'],160)+min(10,t[2]['cycle_votes'])*3))
    first=meta['first_original_s'];validation=[];tested=len(world)
    for fold in range(5):
        held={n for n in world if int((times[n]-first)//2)%5==fold}
        available={n:v for n,v in world.items() if n not in held}
        for n in sorted(held):
            estimate_row=estimate(n,links,available,root,times)
            if estimate_row:
                diff=delta(np.asarray(estimate_row['pose']).reshape(4,4),world[n])
                validation.append(dict(frame=n,fold=fold,error_m=diff[0],angle_deg=diff[1]))
    verified=(len(validation)>=15 and np.percentile([v['error_m'] for v in validation],90)<=.11 and
              np.percentile([v['angle_deg'] for v in validation],90)<=5)
    for n,r in prior.items():
        world[n]=np.asarray(r['pose']).reshape(4,4);root[n]=set(r['anchors'])
    live=[json.loads(s) for s in (run/'tracking.jsonl').read_text().splitlines()]
    good={r['frame'] for r in live if r['tracking']};gaps=meta['gaps'];candidates=[]
    for n in sorted(set(times)-world.keys()-good-contested):
        if not any(a<=times[n]-first<=b for a,b in gaps):continue
        row=estimate(n,links,world,root,times)
        if row:candidates.append(row)
    if verified:results['accepted']=results['accepted']+candidates
    confirmed=[r for r in results['accepted'] if r['frame'] not in contested]
    known_stamps=[r['source_stamp_s'] for r in live if r['tracking']]+[r['stamp_s'] for r in confirmed]
    results.update(raw_path_holdout=validation,raw_paths_validated=bool(verified),raw_path_candidates=len(candidates),
        raw_path_published=len(candidates) if verified else 0,confirmed_count=len(confirmed),after_pc_max_gap_s=float(max(np.diff(sorted(set(known_stamps))))))
    out.mkdir(exist_ok=True,parents=True)
    (out/'recovery.json').write_text(json.dumps(results,ensure_ascii=False),encoding='utf8')
    print('withheld',len(validation),tested,'p90',[round(np.percentile([r[k] for r in validation],90),3) for k in ('error_m','angle_deg')] if validation else [],
        'candidate',len(candidates),'published',results['raw_path_published'],'total',len(results['accepted']),'longest',results['after_pc_max_gap_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('data','edges','base','record','out'):parser.add_argument(k,type=Path)
    a=parser.parse_args();run(a.data,a.edges,a.base,a.record,a.out)

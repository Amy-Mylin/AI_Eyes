"""用电脑全局视觉重建且原深度核验过的同帧机位，检查盒端回放写下的位置。"""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from crossview_quality import world_poses
from scan_session import atomic_json


def errors(world,ref,ids):
    if not ids:return {'matched':0}
    pos=[];angles=[]
    for n in ids:
        a,b=world[n],ref[n]
        pos.append(np.linalg.norm(a[:3,3]-b[:3,3]));angles.append(np.degrees(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()))
    return dict(matched=len(ids),position_p50_p90_m=np.percentile(pos,[50,90]).tolist(),
          angle_p50_p90_deg=np.percentile(angles,[50,90]).tolist(),
          within_15cm_6deg=int(np.sum((np.asarray(pos)<=.15)&(np.asarray(angles)<=6))))


def check(run,reference):
    summary=json.loads((run/'summary.json').read_text());source=Path(summary.get('source_capture') or run).name
    if source!=reference['source']:raise ValueError('回放与电脑复查来自不同录像')
    estimates=world_poses(run);poses={int(n):np.asarray(m).reshape(4,4) for n,m in reference['poses'].items()}
    known=set(reference['original_nodes'])&poses.keys()&estimates.keys()
    ids=sorted(known);hold=set(ids[1::4]);train=sorted(known-hold)
    if len(train)<8:return dict(train=len(train),scored=False)
    rot=Rotation.from_matrix([poses[n][:3,:3]@estimates[n][:3,:3].T for n in train])
    med=rot.mean();err=(med.inv()*rot).magnitude();ok=err<=max(.04,np.percentile(err,75));R=rot[ok].mean().as_matrix()
    t=np.median(np.stack([poses[n][:3,3]-R@estimates[n][:3,3] for n in train])[ok],axis=0)
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=t;world={n:T@m for n,m in estimates.items()}
    gap=set(reference['gap_frames'])&poses.keys();matched=gap&world.keys()
    return dict(run=run.name,train=len(train),original_node_holdout=errors(world,poses,hold),gap_eligible=len(gap),
        original_gaps=errors(world,poses,matched),common_frame_ids=sorted(matched),matched_poses={n:world[n].ravel().tolist() for n in matched})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('output',type=Path);p.add_argument('runs',nargs='+',type=Path)
    a=p.parse_args();ref=json.loads(a.reference.read_text());results=[check(run,ref) for run in a.runs]
    common=set.intersection(*(set(r['common_frame_ids']) for r in results))
    truth={int(n):np.asarray(m).reshape(4,4) for n,m in ref['poses'].items()}
    for r in results:
        estimated={n:np.asarray(m).reshape(4,4) for n,m in r.pop('matched_poses').items()}
        r['paired_original_gaps']=errors(estimated,truth,common)
    atomic_json(a.output,dict(source=ref['source'],comparison='same captured frames, independent PC geometry; no field ground truth',
         common_ids=sorted(common),results=results))
    print([(r['run'],r['original_gaps']['matched'],r['original_gaps'].get('within_15cm_6deg')) for r in results],flush=True)

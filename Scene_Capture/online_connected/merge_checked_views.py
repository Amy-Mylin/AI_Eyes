"""在原地图中登记电脑复核过的同帧位置，保留已有机位与缺口，逐原帧去重。"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def main(run,gallery,prior,checks,pc,out):
    original=json.loads(prior.read_text(encoding='utf8'));extra=json.loads(pc.read_text(encoding='utf8'))
    source=json.loads(gallery.read_text(encoding='utf8'))
    if original['map_version']!=extra['map_version'] or extra['map_version']!=source['map_version'] or run.name!=source['capture']:
        raise ValueError('原地图、核验机位及参考照片来源不同')
    track=[json.loads(s) for s in (run/'tracking.jsonl').read_text().splitlines()]
    successful={r['frame'] for r in track if r['tracking']};stamps=[r['source_stamp_s'] for r in track if r['tracking']]
    known={r['frame']:r for r in original['accepted']};nodes={int(n) for n,_ in json.loads((run/'graph.json').read_text())['poses']}
    photos={r['frame']:r for r in source['rows']};overlap=[];new=[];disputed=set(original.get('common_disagreement',[]))
    for row in extra['accepted']:
        n=row['frame']
        if n in successful:continue
        if n not in photos or abs(row['stamp_s']-photos[n]['stamp_s'])>1e-6 or len(set(row['anchors'])&nodes)<2:
            raise ValueError('新增机位缺少对应原帧或两个独立地图锚点')
        if n in known:
            A=np.asarray(row['pose']).reshape(4,4);B=np.asarray(known[n]['pose']).reshape(4,4)
            d=float(np.linalg.norm(A[:3,3]-B[:3,3]));ang=float(np.degrees(Rotation.from_matrix(A[:3,:3].T@B[:3,:3]).magnitude()))
            overlap.append(dict(frame=n,position_m=d,angle_deg=ang))
            if d>.11 or ang>5:disputed.add(n)
        else:new.append(row)
    target={json.loads(s)['frame'] for s in checks.read_text().splitlines()}|set(original.get('target_frame_ids',[]))
    first=source['first_original_s']
    target.update(n for n,r in photos.items() if n not in nodes and any(a<=r['stamp_s']-first<=b for a,b in source['gaps']))
    accepted=list(known.values())+new
    if not {r['frame'] for r in accepted}<=target:raise ValueError('核验计数缺少源帧')
    def unknown(ts):return float(np.max(np.diff(sorted(set(ts)))))
    eligible=[r for r in accepted if r['frame'] not in disputed]
    merged=dict(original,accepted=accepted,target_frames=len(target),target_frame_ids=sorted(target),confirmed_count=len(eligible),prior_samples=original['target_frames'],
        prior_accepted=len(known),pc_geo_accepted=len(new),common_cross_method=overlap,common_disagreement=sorted(disputed),
        original_max_gap_s=unknown(stamps),after_box_max_gap_s=unknown(stamps+[r['stamp_s'] for r in known.values()]),
        after_pc_max_gap_s=unknown(stamps+[r['stamp_s'] for r in eligible]),scope='individually observed positions; no path interpolation')
    out.mkdir(parents=True,exist_ok=True);(out/'recovery.json').write_text(json.dumps(merged,ensure_ascii=False),encoding='utf8')
    print(len(known),'+',len(new),'=',len(accepted),'/',len(target),'gap',merged['original_max_gap_s'],merged['after_box_max_gap_s'],merged['after_pc_max_gap_s'],'disputed',disputed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','gallery','prior','checks','pc','out'):p.add_argument(k,type=Path)
    a=p.parse_args();main(a.run,a.gallery,a.prior,a.checks,a.pc,a.out)

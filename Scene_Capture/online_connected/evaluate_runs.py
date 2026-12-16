"""从同一原片回放的帧号、图边和资源记录汇总，保留失跟时间与结果依据。"""
from pathlib import Path
import argparse
import hashlib
import json
import sqlite3
import numpy as np


def evaluate(folder):
    summary=json.loads((folder/'summary.json').read_text())
    with (folder/'tracking.jsonl').open() as stream:
        tracking=[json.loads(line) for line in stream]
    with (folder/'paced-input.jsonl').open() as stream:
        source=[json.loads(line) for line in stream]
    stamps={int(row['frame']):row['original_ms']/1000 for row in source}
    ids=[row['frame'] for row in tracking]
    if len(set(ids))!=len(ids) or not set(ids)<=stamps.keys():
        raise ValueError('跟踪帧不唯一或无法对应原片')
    valid=[r for r in tracking if r['tracking']]
    times=[source[0]['original_ms']/1000]+[stamps[r['frame']] for r in valid]+[source[-1]['original_ms']/1000]
    gaps=np.diff(times)
    raw_times=np.array([r['original_ms']/1000 for r in source])
    valid_times=np.array([stamps[r['frame']] for r in valid])
    recent_fraction=0.
    if len(valid_times):
        prev=np.searchsorted(valid_times,raw_times,side='right')-1
        recent_fraction=float(np.mean((prev>=0)&(raw_times-valid_times[np.maximum(prev,0)]<=.5)))
    if np.min(gaps)<0:raise ValueError('源时间出现回退')
    graph=json.loads((folder/'graph.json').read_text())
    db=sqlite3.connect((folder/'scene.db').resolve().as_uri()+'?mode=ro',uri=True)
    nodes={r[0] for r in db.execute('select id from Node')}
    edges={key:set() for key in nodes}
    for a,b,t in db.execute('select from_id,to_id,transform from Link'):
        if a in nodes and b in nodes and t and len(t)==48:edges[a].add(b);edges[b].add(a)
    db.close()
    assert {int(n) for n,_ in graph['poses']}==nodes
    left=set(nodes);parts=[]
    while left:
        stack=[min(left)];seen=set()
        while stack:
            n=stack.pop()
            if n not in seen:seen.add(n);stack.extend(edges[n]-seen)
        left-=seen;parts.append(len(seen))
    timing=[json.loads(line) for line in (folder/'mapping.jsonl').read_text().splitlines()]
    pub=[r for r in timing if r['published']]
    saved_resource=folder.parent/(folder.name+'.json')
    usage=json.loads(saved_resource.read_text()) if saved_resource.exists() else {}
    def q(rows,key):
        return [float(v) for v in np.percentile([r[key] for r in rows],[50,95])] if rows else []
    full_count=summary.get('archive_audit',{}).get('stored_rgb')
    return dict(capture=Path(summary['source_capture']).name,source=len(source),processed=len(tracking),
                archived_rgb=full_count,whole_source=(len(stamps)==full_count) if full_count else None,
                valid=len(valid),valid_source_rate=len(valid)/len(source),max_gap_s=float(gaps.max()),
                long_gap_total_s=float(gaps[gaps>1].sum()),last_gap_s=float(gaps[-1]),source_times_with_pose_in_last_half_second=recent_fraction,
                first_model_s=summary['first_model_s'],relocations=[{'frame':r['frame'],'anchor':r['recovery_anchor'],
                'inliers':r['recovery_inliers'],'short_second':r.get('short_motion_second_anchor',0)} for r in valid if r.get('relocalized')],
                track_ms=q(tracking,'track_ms'),pose_age_ms=q(tracking,'ready_age_ms'),publish_ms=q(pub,'publish_ms'),
                published_age_ms=q(pub,'age_ms'),components=sorted(parts,reverse=True),tree_peak_mib=usage.get('sampled_peak_tree_rss_kib',0)/1024,
                source_signature=hashlib.sha256(json.dumps([(r['frame'],r['original_ms']) for r in source],separators=(',',':')).encode()).hexdigest(),
                processed_signature=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                gyro_priors=sum(bool(r.get('gyro_prior_used')) for r in tracking))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    results={}
    for folder in sorted(args.root.iterdir()):
        if folder.is_dir() and (folder/'summary.json').is_file() and (folder/'paced-input.jsonl').is_file():
            results[folder.name]=evaluate(folder)
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2))
    for name,r in results.items():print(name,r['valid'],round(r['max_gap_s'],2),round(r['track_ms'][1],1),r['components'])

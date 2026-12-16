"""汇总盒端实拍回放，按原片唯一帧号排除未完整播放的对照，并保留失败边界。"""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluate_runs import evaluate
from scan_session import atomic_json
from box_recorded_frames import recording_index


def collect(studies,source_root):
    original={}
    for folder in sorted(source_root.glob('20261115_*_live_*')):
        if not (folder/'room_rgbd.db3').is_file():continue
        rgb,depth=recording_index(folder)
        tr=[json.loads(s) for s in (folder/'tracking.jsonl').read_text().splitlines()]
        valid=[r for r in tr if r['tracking']];start=min(v[0] for v in rgb.values())/1000;end=max(v[0] for v in rgb.values())/1000
        ticks=np.asarray([start,*[rgb[r['frame']][0]/1000 for r in valid],end])
        original[folder.name]=dict(raw_rgb=len(rgb),raw_depth=len(depth),recorded_span_s=end-start,
            processed=len(tr),located=len(valid),longest_gap_s=float(np.diff(ticks).max()),
            capture_rejoins=[dict(frame=r['frame'],anchor=r.get('recovery_anchor'),inliers=r.get('recovery_inliers')) for r in valid if r.get('relocalized')])
    prefixes=('fixed12-','paced-final-','prepared-pipe','confirm12-','lossless-','flow-fallback-','turn-','landmarks-','alternate-fixed-','release-check-','sift-paced-','survivor-','final-option-')
    rows=[];incomplete=[]
    for f in sorted(studies.iterdir()):
        if not f.is_dir() or not f.name.startswith(prefixes) or not (f/'summary.json').is_file():continue
        summary=json.loads((f/'summary.json').read_text());capture=Path(summary.get('source_capture') or '?').name
        if capture not in original:continue
        preload=json.loads((f/'preload.json').read_text()) if (f/'preload.json').is_file() else None
        if summary['phase']!='finished' or not (f/'graph.json').is_file() or not (f/'paced-input.jsonl').is_file():
            incomplete.append(dict(name=f.name,phase=summary['phase'],counts=summary['counts'],preload=preload));continue
        x=evaluate(f)
        if x['source']!=original[capture]['raw_rgb']:
            incomplete.append(dict(name=f.name,scheduled=x['source'],required=original[capture]['raw_rgb'],preload=preload));continue
        timed=[json.loads(s) for s in (f/'paced-input.jsonl').read_text().splitlines()]
        row=dict(name=f.name,mode=summary['mode'],source=capture,raw=x['source'],processed=x['processed'],valid=x['valid'],
             max_gap_s=x['max_gap_s'],long_gaps_total_s=x['long_gap_total_s'],past_half_second_fraction=x['source_times_with_pose_in_last_half_second'],
             first_model_s=x['first_model_s'],track_p50_p95_ms=x['track_ms'],pose_age_p50_p95_ms=x['pose_age_ms'],
             map_publish_ms=x['publish_ms'],components=x['components'],tree_peak_mib=x['tree_peak_mib'],preload=preload,
             source_signature=x['source_signature'],processed_signature=x['processed_signature'],relocations=x['relocations'])
        late=[r['release_late_mono_ms'] for r in timed if r.get('release_late_mono_ms') is not None]
        read=[r['source_read_ms'] for r in timed if r.get('source_read_ms') is not None]
        row['max_source_release_late_ms']=max(late,default=None);row['max_file_read_ms']=max(read,default=None)
        src=f/'run-provenance.json'
        if src.is_file():
            provenance=json.loads(src.read_text());row.update(binary=provenance['backend_sha256'],parameters=provenance['parameters_sha256'])
        rows.append(row)
    return dict(original=original,complete=rows,incomplete=incomplete,
        definitions={'past_half_second_fraction':'在每个真实源时间点检查此前0.5秒是否有定位',
          'pose_age_p50_p95_ms':'已输出帧在盒端可用的年龄，原速回放另外模拟70毫秒传输',
          'tree_peak_mib':'本扫描进程树抽样RSS峰值，含预读缓存的实验单列，不是整机显存',
          'ordered_replay':'固定源帧输入；允许处理落后，不作实时延迟依据'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('studies',type=Path);p.add_argument('sources',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();result=collect(a.studies,a.sources);atomic_json(a.out,result)
    print('complete',len(result['complete']),'incomplete',len(result['incomplete']))

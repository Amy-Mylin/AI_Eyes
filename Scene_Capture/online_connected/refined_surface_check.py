"""在同一批真实留出视角下，比较原现场图与电脑精修图的米制表面。"""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','3')
import cv2
import numpy as np
from scan_surface import integrate,volume
from surface_metrics import raycheck


def run(data,global_model,verified,out):
    meta=json.loads((data/'views.json').read_text(encoding='utf8'));m=json.loads(global_model.read_text(encoding='utf8'));v=json.loads(verified.read_text(encoding='utf8'))
    if not v['map_version']==meta['map_version']==m['original_map_version']:raise ValueError('不同来源')
    rows={r['frame']:r for r in meta['rows']};old={n:np.asarray(r['pose']).reshape(4,4) for n,r in rows.items() if r['pose']}
    new={int(n):np.asarray(m['poses'][n]).reshape(4,4) for n in v['geometry_verified']}
    anchored={r['frame']:np.asarray(r['pose']).reshape(4,4) for r in v['accepted']}
    k=meta['registered'];size=(k['width'],k['height']);cv2.setNumThreads(2)
    def image(n):
        row=rows[n];c=cv2.resize(cv2.imread(str(data/'images'/row['image'])),size,interpolation=cv2.INTER_AREA)
        z=cv2.imread(str(data/'depth'/row['depth']),cv2.IMREAD_UNCHANGED).astype(np.float32)/1000.
        return c,z
    suites={}
    for name,eligible,sources,orig_test in [('same_anchors',sorted(old.keys()&new.keys()),[old.keys()&new.keys()]*2,old),('previously_lost',sorted(anchored.keys()&new.keys()),[old.keys(),new.keys()],anchored)]:
        if len(eligible)<3:continue
        ids=[eligible[i] for i in np.linspace(0,len(eligible)-1,min(24,len(eligible)),dtype=int)]
        held_times=np.array([rows[n]['stamp_s'] for n in ids]);held=[(n,image(n)[1],k) for n in ids];methods=[]
        for keys,poses,evaluation in zip(sources,[old,new],[orig_test,new]):
            train=[n for n in sorted(keys) if np.min(abs(rows[n]['stamp_s']-held_times))>=.25]
            grid=volume(.035)
            for n in train:
                color,depth=image(n);integrate(grid,color,depth,k,poses[n])
            mesh=grid.extract_triangle_mesh(weight_threshold=2.).to_legacy()
            result=raycheck(mesh,held,evaluation);result['train']=train;methods.append(result)
        joint=[i for i in range(len(ids)) if all(r['per_view'][i]['mae_m'] is not None for r in methods)]
        for result in methods:
            result['median']={k0:float(np.median([result['per_view'][i][k0] for i in joint])) for k0 in
                ('mae_m','p90_m','coverage','accurate_10cm_coverage','accurate_20cm_coverage')} if joint else {}
        suites[name]=dict(held=ids,scored_pairs=len(joint),old=methods[0],new=methods[1])
        print(name,len(ids),len(joint),[a['median'] for a in methods],flush=True)
    out.write_text(json.dumps(dict(source=meta['capture'],suites=suites,unit='m',
        scope='留出机位及前后250毫秒不参与深度融合；机位来自同源观测，不是独立尺量'),ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('data','model','checks','out'):p.add_argument(s,type=Path)
    a=p.parse_args();run(a.data,a.model,a.checks,a.out)

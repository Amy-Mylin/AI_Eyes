"""复用已录原始点核对固定单人受阻回波的时间重复性。"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from depth_repeatability import DepthRepeatability


def analyze(capture, label, spec, frames, depth_root, scale, intrinsics, raw_results):
    tracker=DepthRepeatability()
    matrix=np.asarray(spec['camera_to_world']['matrix'],float)
    scope=spec['scope']
    yy,xx=np.indices((480,640))
    rows=[]
    identity=dict(boot=spec.get('boot_id','offline-unrecorded'),capture=capture,label=label,
                  camera='D435i-045322072127',scope=scope,pose=matrix.tolist(),
                  body=spec['body'],intrinsics=intrinsics)
    for frame,raw_result in zip(frames,raw_results):
        raw=np.asarray(Image.open(depth_root/frame['file']))
        depth=raw.astype(float)*scale
        valid=(raw!=65535)&(depth>.1)&(depth<8)
        points=matrix[:3,:3]@np.stack(((xx[valid]-intrinsics['cx'])*depth[valid]/intrinsics['fx'],
            (yy[valid]-intrinsics['cy'])*depth[valid]/intrinsics['fy'],depth[valid]))+matrix[:3,3:4]
        x,y,z=points
        # 原判定采用相交的整格，故49.7+10厘米需要检查左右各30厘米。
        required=spec['body']['width_m']+2*spec['body']['clearance_m']
        half=np.ceil(required/2/scope['cell_m'])*scope['cell_m']
        hit=(x>=-half)&(x<half)&(y>=min(.06,scope['cell_m']))&(y<=spec['body']['height_m'])&(z>=scope['near_m'])&(z<scope['far_m'])
        pts=points[:,hit].T
        rc=np.stack((np.floor((z[hit]-scope['near_m'])/scope['cell_m']),
                     np.floor((x[hit]-scope['left_m'])/scope['cell_m'])),axis=1).astype(int)
        result=tracker.update(identity=identity,frame_seq=frame['frame_number'],host_ns=frame['host_monotonic_ns'],
            evaluation_host_ns=frame['host_monotonic_ns'],sdk_ms=frame['sdk_timestamp_ms'],
            sdk_domain=frame.get('sdk_timestamp_domain','unrecorded'),blocked_xyz_m=pts,voxel_rc=rc,
            raw_verdict=raw_result['verdict'])
        rows.append(dict(sdkFrame=frame['frame_number'],rawVerdict=raw_result['verdict'],
                         rawPointCount=len(pts),repeatability=result))
    return rows


def main(root, person_path=None):
    root=root.resolve()
    capture=root/'results/wall_floor_20261113_105907'
    person=json.loads((person_path or root/'fixed_person_trial.json').read_text('utf8'))['body']
    results=json.loads((capture/'fixed_person_controls.json').read_text('utf8'))
    out={}
    for label in ('empty','wide'):
        meta=json.loads((capture/label/'manifest.json').read_text('utf8'))
        spec=json.loads((capture/(label+'_orientation_input.json')).read_text('utf8'))
        spec['body']=person
        stage=meta['stages'][0]
        out[label]=analyze(meta['session_id'],label,spec,stage['frames'],capture/label/('00_'+stage['label']),
            meta['depth']['scale_m'],meta['depth']['intrinsics'],results[label])
    colored=root/'results/depth_quality_20261113T040510256095Z'
    meta=json.loads((colored/'result.json').read_text('utf8'))
    inputs=json.loads((colored/'review/corridor_input.json').read_text('utf8'))
    inputs['body']=person
    outputs=json.loads((colored/'review/fixed_person.json').read_text('utf8'))
    frames=[dict(file=f['file'],frame_number=f['sdkFrame'],host_monotonic_ns=f['observedNs'],
                 sdk_timestamp_ms=f['sdkDepthMs'],sdk_timestamp_domain='offline-unrecorded')
            for f in meta['phases'][0]['frames']]
    out['colored']=analyze(colored.name,'colored',inputs,frames,colored,meta['scale_m'],
                           meta['intrinsics'],outputs['frames'])
    (capture/'depth_repeatability.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),'utf8')
    from collections import Counter
    for label,rows in out.items():
        print(label,dict(Counter(row['repeatability']['depth_status'] for row in rows)),
              'raw stop',sum(row['repeatability']['raw_stop_required'] for row in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module-root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--person',type=Path)
    args=parser.parse_args()
    main(args.module_root,args.person)

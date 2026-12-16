"""存档佩戴椅子：本轮深度复算、同图候选、显式历史标定投影到文件音频。"""
import json
from pathlib import Path
import time

import cv2
import numpy as np

from replay import ROOT, FrontSurface, NoticePolicy, consume_audio, sha


def main():
    here=Path(__file__).resolve().parent
    out=here/'results/wearable_full_replay'
    out.mkdir(exist_ok=False)
    recording=ROOT/'Main_Control/integration/results/wearable_first_20261115/classroom_live_20261115T064209Z_62d5'
    events=[json.loads(line) for line in (recording/'events.jsonl').read_text(encoding='utf8').splitlines()]
    source=next(row for row in events if row.get('kind')=='source')
    observations={row['seq']:row for row in events if row.get('kind')=='observation'}
    frames=ROOT/'Main_Control/integration/results/classroom_guidance_10h_20261115/wearable_stop_native'
    calibration_path=ROOT/'Scene_Capture/evidence/scan_upgrade_20261113/pose_graph/calibration.json'
    calibration=json.loads(calibration_path.read_text(encoding='utf8'))
    for kind,original in [('depth','depthIntrinsics'),('color','colorIntrinsics')]:
        for field in ('fx','fy'):
            if calibration[kind][field]!=source[original][field]:
                raise ValueError('历史标定的内参与当前素材不符')
    candidates=json.loads((here/'detector_probe.json').read_text(encoding='utf8'))
    detected=next(row for row in candidates['rows'] if row['input']=='wearable-chair-3439')
    monitor,policy=FrontSurface(),NoticePolicy()
    output=[]
    for seq in range(3430,3456):
        row=observations[seq]
        raw=cv2.imread(str(frames/f'{seq:06}.png'),-1)
        stamp=row['observedNs']
        fact=monitor.observe(raw,source['depthScaleM'],session=row['session'],
            epoch=row['sourceEpoch'],seq=seq,sdk_frame=row['original']['depthFrame'],
            observed_ns=stamp,now_ns=stamp)
        name=None
        associations=[]
        if fact['status']=='blocked' and seq==3439:
            rgb_path=frames/f'{seq:06}.jpg'
            if sha(rgb_path)!=detected['rgb_sha256']:
                raise ValueError('候选与原始RGB内容不符')
            x0,y0,x1,y1=fact['bbox']
            yy,xx=np.mgrid[y0:y1,x0:x1]
            z=raw[y0:y1,x0:x1]*source['depthScaleM']
            valid=(z>=.3)&(z<=FrontSurface.DISTANCE_M)
            dep,col=source['depthIntrinsics'],source['colorIntrinsics']
            xyz=np.column_stack(((xx[valid]-dep['cx'])*z[valid]/dep['fx'],
                                 (yy[valid]-dep['cy'])*z[valid]/dep['fy'],z[valid]))
            extr=calibration['depth_to_color']
            xyz=xyz@np.array(extr['rotation']).reshape(3,3,order='F').T+extr['translation']
            xy=xyz[:,:2]/xyz[:,2,None]*[col['fx'],col['fy']]+[col['cx'],col['cy']]
            for obj in detected['objects']:
                left,top,right,bottom=obj['xyxy']
                fraction=float(np.mean((xy[:,0]>=left)&(xy[:,0]<=right)&(xy[:,1]>=top)&(xy[:,1]<=bottom)))
                associations.append(dict(candidate=obj,depth_support_fraction=fraction))
                # 本轮小样开发门。类别分数不是经标定的真实正确率。
                if obj['score']>=.6 and fraction>=.8:
                    name=dict(object_id='chair-segment',sourceRef=fact['sourceRef'],
                        associated=True,reliable=True,label=obj['label'],deadlineNs=fact['deadlineNs'])
        decision=policy.update(fact,object_id='chair-segment',now_ns=stamp,name=name)
        item=dict(seq=seq,source_observed_ns=stamp,fact=fact,decision=decision,
                  associations=associations,depth_sha256=sha(frames/f'{seq:06}.png'))
        if decision['text']:
            item['receipt']=consume_audio(decision['text'],here/'assets',out,f'wearable-{seq}')
            policy.delivered(decision['delivery_key'])
        output.append(item)
    report=dict(mode='historical_wearable_RGBD_PC_replay',rows=output,
        calibration=dict(file=str(calibration_path.relative_to(ROOT)),sha256=sha(calibration_path),
            limitation='借用历史同内参外参；本轮无SDK重读或独立标定精度核验'),
        name_gate='开发选值 score>=0.6、投影支持点在候选框内比例>=0.8；非通用准确率保证',
        real_audio=False, realtime_performance_verified=False)
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()

"""盒端真实模型、历史彩深与文件音频出口的有界对照，均不启现场设备。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np

from object_naming import ObjectNamer, Target, load_client
from policy import NoticePolicy


def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(args.module_root))
    from front_surface import FrontSurface
    from replay import consume_audio
    meta=[json.loads(x) for x in (args.data/'events.jsonl').read_text().splitlines()]
    source=next(x for x in meta if x.get('kind')=='source')
    rows={x['seq']:x for x in meta if x.get('kind')=='observation'}
    calibration=json.loads((args.data/'calibration.json').read_text())
    inputs=[]
    with ZipFile(args.data/'depth.zip') as dep, ZipFile(args.data/'rgb.zip') as rgb:
        for seq in range(3155,3230):
            inputs.append((rows[seq],cv2.imdecode(np.frombuffer(dep.read(f'{seq:06}.png'),np.uint8),-1),
                           cv2.cvtColor(cv2.imdecode(np.frombuffer(rgb.read(f'{seq:06}.jpg'),np.uint8),1),cv2.COLOR_BGR2RGB)))
    trials=[]
    for enabled in (False,True):
        client,prefix=load_client(args.nuo_root,args.endpoint)
        namer=ObjectNamer(client,prefix,timeout_s=5.0,max_age_s=5.0)
        monitor,policy=FrontSurface(),NoticePolicy()
        target=Target(source['session'],source['sourceEpoch'],'controlled-static-boxes',1)
        started=time.monotonic_ns()
        first_stamp=inputs[0][0]['observedNs']
        decisions=[]; receipts=[]; query=None
        try:
            for row,raw,rgb in inputs:
                due=started+row['observedNs']-first_stamp
                delay=due-time.monotonic_ns()
                if delay>0:time.sleep(delay/1e9)
                now=time.monotonic_ns()
                fact=monitor.observe(raw,source['depthScaleM'],session=row['session'],epoch=row['sourceEpoch'],
                    seq=row['seq'],sdk_frame=row['original']['depthFrame'],observed_ns=due,now_ns=now)
                namer.observe(target if fact['status']=='blocked' else None)
                name=namer.poll() if enabled else None
                decision=policy.update(fact,object_id=target.object_id,now_ns=now)
                # 通用首句直接派发，后台模型的结果只留给明确追问。
                if decision['text']:
                    receipt=consume_audio(decision['text'],args.assets,args.out,f'{enabled}-{row["seq"]}')
                    receipt['request_after_observation_ms']=(time.monotonic_ns()-due)/1e6
                    receipt['seq']=row['seq']
                    receipts.append(receipt)
                    policy.delivered(decision['delivery_key'])
                if enabled and fact['status']=='blocked':
                    roi=project_roi(raw,fact,source,calibration)
                    if row['seq']==3157:
                        x0,y0,x1,y1=roi
                        cv2.imwrite(str(args.out/'requested_crop.png'),cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2BGR))
                    namer.submit(target,rgb,roi,fact['sourceRef'])
                    if name and name.get('name') and query is None:
                        query=dict(kind='software_query_no_human_speech',seq=row['seq'],
                            text=namer.query(target,observation_fresh=now<fact['deadlineNs']))
                decisions.append(dict(seq=row['seq'],source_observed_ns=row['observedNs'],
                    replay_observed_ns=due,state=fact['status'],text=decision['text']))
        finally:
            namer.close()
            client.close()
        trial=dict(vlm_enabled=enabled,decisions=decisions,receipts=receipts,
                   naming_log=namer.log,query=query,states=dict(Counter(x['state'] for x in decisions)))
        write_json(args.out/f'vlm_{enabled}.json',trial)
        trials.append(trial)
    cases=[]
    case_path=args.data/'cases.json'
    if case_path.exists():
        client,prefix=load_client(args.nuo_root,args.endpoint)
        try:
            from object_naming import PROMPT,parse_name
            for case in json.loads(case_path.read_text()):
                image=cv2.cvtColor(cv2.imread(str(args.data/case['file'])),cv2.COLOR_BGR2RGB)
                start=time.monotonic()
                try:
                    raw=client.complete(prefix+PROMPT,images=[image],max_tokens=48,timeout_s=5.0,temperature=0.0)
                    predicted=parse_name(raw)
                    cases.append(dict(**case,raw=raw,candidate=predicted,elapsed_ms=(time.monotonic()-start)*1000))
                except Exception as exc:
                    cases.append(dict(**case,candidate=None,error=str(exc),elapsed_ms=(time.monotonic()-start)*1000))
        finally:client.close()
    result=dict(mode='NX_historical_RGBD_replay_real_Qwen_file_PCM',trials=trials,cases=cases,
        identity_source='受控静态单障碍片段显式身份，不含自动换物识别',
        freshness='原始单调间隔映射本轮单调时钟，逐帧新消费，不给重复帧续期',
        real_sound=False,live_camera=False,
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.data.iterdir() if p.is_file()})
    write_json(args.out/'summary.json',result)
    print(json.dumps(dict(out=str(args.out),trials=[dict(enabled=t['vlm_enabled'],receipts=t['receipts'],
          naming_log=t['naming_log'],query=t['query']) for t in trials]),ensure_ascii=False))


def project_roi(raw,fact,source,calibration,*,context=True):
    """沿用已经核过的同内参历史外参，从受阻深度框投影至RGB。"""
    for field in ('fx','fy'):
        if source['depthIntrinsics'][field]!=calibration['depth'][field]:
            raise ValueError('历史标定模式不符')
        if source['colorIntrinsics'][field]!=calibration['color'][field]:
            raise ValueError('彩色模式不符')
    x0,y0,x1,y1=fact['bbox']
    yy,xx=np.mgrid[y0:y1,x0:x1];z=raw[y0:y1,x0:x1]*source['depthScaleM']
    low_depth,high_depth=fact.get('depthBandM',(.3,1.2))
    valid=(z>=low_depth)&(z<=high_depth)
    d,c=source['depthIntrinsics'],source['colorIntrinsics']
    pts=np.column_stack(((xx[valid]-d['cx'])*z[valid]/d['fx'],
                         (yy[valid]-d['cy'])*z[valid]/d['fy'],z[valid]))
    e=calibration['depth_to_color'];pts=pts@np.array(e['rotation']).reshape(3,3,order='F').T+e['translation']
    xy=pts[:,:2]/pts[:,2,None]*[c['fx'],c['fy']]+[c['cx'],c['cy']]
    low=xy.min(axis=0);high=xy.max(axis=0)
    # 深度近表面可能只覆盖箱面文字，保留周围外形再辨认实体。
    padding=np.maximum((high-low)*.9,96) if context else 0
    lo=np.floor(low-padding).astype(int);hi=np.ceil(high+padding).astype(int)
    # 地面分割的边缘小片尚不足以确认独立实体；扩大裁剪不能补出目标本身。
    visible_low=np.maximum(low,[0,0]);visible_high=np.minimum(high,[640,480])
    if (fact.get('method') in ('floor_obstacle','current_visible_rgbd_support') and
            np.min(visible_high-visible_low)<24):
        return None
    return [max(0,int(lo[0])),max(0,int(lo[1])),min(640,int(hi[0])),min(480,int(hi[1]))]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','module-root','assets','nuo-root','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--endpoint',default='http://127.0.0.1:8086')
    run(p.parse_args())

"""指定两张开发帧、任务控制和纯合成边界。只向标准输出写复核证据。"""
import sys,json,math,hashlib
from pathlib import Path
from copy import deepcopy
import numpy as np
import cv2
root=Path.cwd()
a=root/'A_Eyes_Online'
sys.path[:0]=[str(a/'Main_Control'),str(root/'Main_Control/route_navigation'),str(root/'Main_Control/integration')]
from wearable_session.run import Session,ROUTE,CAPTURE
from navigation import load_route,load_capture_frame
from short_route import ShortRoute
from short_route.checked import check_receipts
from corridor.route_evidence import build_receipts,demo_observation
from replay_route_rejoin import synthetic_route,synthetic_location

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def brief(r):
    q=r.get('task',r)
    return {k:q.get(k) for k in ('status','phase','reason','destination','valid_until_ms','actionable','live_actionable','revoke_previous')}
def offer(q):
    return {k:q.get(k) for k in ('body_forward_route','body_evidence','spatial')}

def real():
    store=a/'联网链路测试'
    b2=read(store/'整机联调/本机回放结果.json')
    b3=read(store/'短路线导航/20261215_本机回放_v2.json')
    v4=read(store/'短路线导航/第二轮/验证输出_v4.json')
    sample=read(CAPTURE/'capture.json')['samples']
    frames=[load_capture_frame(CAPTURE,i) for i in (69,70,71,72)]
    two=[r for r in b2['real_capture']['trace'] if r['type']=='route_frame' and r.get('route_status')]
    rt=ShortRoute(load_route(ROUTE),task_id='independent',destination='开发路线终点')
    rows=[]
    for j,frame in enumerate(frames[:2]):
        i=69+j
        src=sample[i]
        detail={}
        for k,array in [('rgb',frame.rgb),('depth',frame.depth)]:
            p=CAPTURE/k/(src['id']+'.png')
            assert np.array_equal(cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),-1),array)
            assert sha(p)==b3['source_sha256'][f'{k}_{i}']==v4['source_sha256'][f'{k}_{i}']
            detail[k]=sha(p)
            assert getattr(frame,k+'_frame_id')==src[k+'_frame']==two[j][k+'_frame_id']
        stamp=max(frame.rgb_timestamp_ms,frame.depth_timestamp_ms)
        evidence=[]
        def provider(found,req):
            loc=found['route_location']
            assert demo_observation(loc) is None
            built=build_receipts(loc,req)
            checked=check_receipts(loc,req,built,now_ms=stamp)
            assert all(v is None for v in offer(checked).values())
            evidence.append(checked['diagnostics'])
            return offer(checked)
        r=rt.process_frame(frame,receipt_provider=provider,now_ms=stamp)
        loc=r['route_location']
        n=r['navigation']
        archived=b3['recorded']['rows'][i]
        assert frame.frame_id==src['id']==two[j]['frame_id']==archived['frame_id']==v4['real_recorded'][j]['frame_id']
        assert loc['source_capture']==two[j]['source_capture']==archived['source_capture']==CAPTURE.name
        assert loc['route_revision']==archived['route_revision'] and frame.clock==frame.depth_clock==archived['clock']
        assert loc['route_status']==two[j]['route_status']==archived['route_status']=='localized'
        assert n['reason']==two[j]['navigation_reason']==archived['navigation_reason']=='body_direction_unverified'
        assert not r['task']['actionable'] and not r['task']['live_actionable']
        patch=frame.depth[225:256,305:336]*frame.calibration['depth_scale_m']
        z=float(np.median(patch[(patch>.1)&(patch<8)]))
        upstream=evidence[0]['upstream']
        if 'local_depth' in upstream:
            assert upstream['local_depth']['depth_sha256']==detail['depth'] and upstream['local_depth']['center_median_depth_m']==z
        rows.append(dict(sample=src,sha=detail,skew_ms=frame.depth_timestamp_ms-frame.rgb_timestamp_ms,checked_at=stamp,
            median=z,task=brief(r),location=loc['route_status'],epoch=loc['reference_epoch'],revision=loc['route_revision'],
            local_tracking=r['local_pose']['tracking'],goal=n.get('task_forward_route'),camera=n.get('camera_forward_route'),
            body=n.get('body_forward_route'),provider=evidence))
    # B③ 的暂停分支单独重跑，只用 f00069–72。到达时间按彩深中较晚者。
    control=ShortRoute(load_route(ROUTE),task_id='ctrl',destination='保持目的地')
    moment=lambda f:max(f.rgb_timestamp_ms,f.depth_timestamp_ms)
    def process(f):return brief(control.process_frame(f,now_ms=moment(f)))
    log=[process(frames[0]),brief(control.control('pause',now_ms=moment(frames[0])+1)),process(frames[1]),
         brief(control.control('resume',now_ms=moment(frames[1])+1)),process(frames[1]),process(frames[2]),
         brief(control.control('end',now_ms=moment(frames[2])+1)),process(frames[3])]
    assert log[4]['reason']=='stale_or_pre_resume_frame' and log[5]['reason']=='body_direction_unverified' and log[-1]['reason']=='user_ended'
    assert all(not x['actionable'] and not x['live_actionable'] and x['destination']=='保持目的地' for x in log)
    return dict(real=rows,controls=log,archived_b2_queues=len(b2['real_capture']['queue']))
def synthetic():
    # 独立合成任务。区分改动发生在 B① 构建之前还是 B③ 接收时，绝不传给实录。
    results={}
    for kind in ['齐全','错帧','已过期','缺身体','缺空间','输入停步否决','检查前停步否决','检查前缺停步','方向证据冲突','恢复前旧帧']:
        task=ShortRoute(synthetic_route(),task_id='synthetic',destination='合成终点')
        loc=synthetic_location(task,0,z=.02)
        obs=demo_observation(loc)
        if kind=='输入停步否决':obs['spatial']['stop_space_valid']=False
        c=build_receipts(loc,observation=obs)
        if kind=='缺身体':c['body_forward_route']=c['body_evidence']=None
        if kind=='缺空间':c['spatial']=None
        if kind=='错帧':c['spatial']['frame_id']='control-1'
        if kind=='检查前停步否决':c['spatial']['stop_space_valid']=False
        if kind=='检查前缺停步':c['spatial'].pop('stop_space_valid',None)
        if kind=='方向证据冲突':c['body_evidence']['vector_route']=[0.,0.,-1.]
        now=loc['rgb_timestamp_ms']+(80 if kind=='已过期' else 0)
        if kind=='恢复前旧帧':
            task.control('pause',now_ms=now)
            task.control('resume',now_ms=now+1)
            now+=2
        receipts=check_receipts(loc,None,c,now_ms=now,synthetic=True)
        r=task.consume_location(loc,now_ms=now,**offer(receipts))
        results[kind]=dict(label='synthetic_only',task=brief(r),body=receipts['diagnostics']['body'],
            spatial=receipts['diagnostics']['spatial'],body_vector=c['body_forward_route'],
            bound_vector=(c['body_evidence'] or {}).get('vector_route'),stop=(c['spatial'] or {}).get('stop_space_valid'),
            connected=(c['spatial'] or {}).get('connected_passage_valid'))
        assert not r['task']['live_actionable']
    assert results['齐全']['task']['actionable']
    assert all(not results[k]['task']['actionable'] for k in ('错帧','已过期','缺身体','缺空间','输入停步否决','恢复前旧帧'))
    return results
if __name__=='__main__':
    print(json.dumps(dict(real_control=real(),synthetic=synthetic()),ensure_ascii=False,indent=2,allow_nan=False))

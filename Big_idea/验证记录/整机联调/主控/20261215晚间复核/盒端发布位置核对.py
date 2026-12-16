"""从工程根目录执行。只读已有开发记录与代码，不连接设备。"""
from pathlib import Path
import json,hashlib,sys
root = Path.cwd()
mc = root / 'A_Eyes_Online/Main_Control'
lab = mc.parent / '联网链路测试'
jr = root / 'Big_idea/验证记录/整机联调'
cross = lab / '短路线导航/跨趟复认'
u,z = mc / 'wearable_session',mc / 'short_route'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

# 先固定盒端发布摘要。用侧拍时标查“提示机会出现那一刻”的脚位，不提供在线决策输入。
import runpy, numpy as np
folder=lab/'短路线导航/逐帧入口'
base=folder/'box_B2_summary.json'
cache=folder/'B2_cached.summary.json'
before,after=read(base),read(cache)
assert before['route_revision']==after['route_revision'] and before['source_clock']==after['source_clock']=='Global Time'
for k in ('catalog','package','request','capture_index','capture_manifest'):
    assert before['input_sha256'][k]==after['input_sha256'][k]
helper=jr/'主控/跨趟复认/实录位置评分.py'
mod=runpy.run_path(str(helper))
raw=mod['RAW']
assert sha(raw/'B_7be29ec9/raw_sha256.json')==before['input_sha256']['capture_manifest']
sys.path.insert(0,str(raw))
import side_review
ref=read(mod['LABEL'])
assert not ref['independent_holdout'] and ref['capture_id']==after['capture']==before['capture']
method=runpy.run_path(str(mod['METHOD']))
t,feet,good=method['side_reference'](mod['SIDE'],ref,side_review)
step=np.median(np.diff(t))
origin=ref['sensor_ns_at_side_zero']
annot=ref['intervals']
legs=[('mark_c->mark_b','B'),('mark_b->mark_a','A'),('mark_a->mark_b','B')]
transitions=[(item,nxt) for item,nxt in zip(annot,annot[1:])
             if item['kind'] in ('walk','walk_head_turn') and nxt['kind'] not in ('walk','walk_head_turn')]
assert len(transitions)==len(legs)
def position(stamp,name):
    tt=(stamp-origin)/1e9
    k=int(np.argmin(abs(t-tt)))
    if not t[0]<=tt<=t[-1] or abs(t[k]-tt)>step or not good[k] or not np.isfinite(feet[k]).all():
        return None
    if not any(r['start_ns']<=stamp<r['end_ns'] and r['kind']!='lost' for r in annot):
        return None
    return dict(clock_s=round(tt,4),nearest_reference_s=round(float(t[k]),4),
                foot_xy_m=np.round(feet[k],3).tolist(),
                to_marker_m=round(float(np.linalg.norm(feet[k]-np.asarray(method['MARKERS'][name]))),3))
def calc(doc):
    assert not (doc['movement_permission'] or doc['arrival_confirmed'] or doc['live_actionable'])
    assert doc['raw_pairs_fed']==doc['sample_submitted']+doc['sample_skipped']==858
    assert doc['processed_results']+doc['queue_dropped']==doc['sample_submitted']
    assert sum(doc['status_counts'].values())==doc['processed_results']
    events=doc['events']
    assert all(r['sensor_ns']<=r['published_equivalent_sensor_ns'] for r in events)
    items=[]
    confirmations=[r for r in events if r['event']=='next_checkpoint_confirmed']
    for i,((edge,label),(move,end)) in enumerate(zip(legs,transitions)):
        boundary=end['start_ns']
        candidate=next((r for r in events if r['edge']==edge and r.get('event') is None),None)
        found=confirmations[i] if i<len(confirmations) else None
        z={'leg':edge,'next_phase':end['kind'],'next_phase_s':(boundary-origin)/1e9}
        if candidate:
            when=candidate['published_equivalent_sensor_ns']
            z.update(near_frame=candidate['frame_id'],
                preview_lead_to_phase_s=round((boundary-when)/1e9,4),
                before_processing=position(candidate['sensor_ns'],label),at_release=position(when,label))
        if found:
            assert found['landmark']==edge.split('->')[1]
            when=found['published_equivalent_sensor_ns']
            z.update(confirmation_frame=found['frame_id'],confirmation_lag_s=round((when-boundary)/1e9,4),
                     at_confirmation=position(when,label))
        items.append(z)
    return dict(observations=doc['status_counts'],dropped=doc['queue_dropped'],
                submit_to_result_ms=doc['latency_ms'],legs=items)
result=dict(scope='archived_stereo_orin_posthoc_only',inputs={str(p.relative_to(root)):sha(p) for p in
        (base,cache,helper,mod['SIDE'],mod['LABEL'],mod['METHOD'],raw/'side_review.py')},
        annotation_interval_s=round(float(step),4),anchors={k:list(v) for k,v in method['MARKERS'].items()},
        baseline=calc(before),cached=calc(after),includes_voice=False,movement_permission=False)
print(json.dumps(result,ensure_ascii=False,indent=2))

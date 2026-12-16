"""在独立 Python 进程为联合入口更换合成输入，不写回其文件。只取 control-0.5 的一项证据。"""
from pathlib import Path
import sys,json
from unittest.mock import patch
from collections import Counter
from copy import deepcopy
root=Path.cwd()
sys.path.insert(0,str(root/'A_Eyes_Online/Main_Control'))
from wearable_session import joint
import corridor.route_evidence as provider
demo=provider.demo_observation
build=provider.build_receipts
def test(kind):
    def inputs(loc,req=None):
        q=demo(loc,req)
        if q and loc['frame_id']=='control-0.5':
            if kind=='原观测换帧':q['spatial']['frame_id']='control-0'
            if kind=='原观测停步否决':q['spatial']['stop_space_valid']=False
        return q
    def receipts(loc,req=None,*,observation=None):
        q=build(loc,req,observation=observation)
        if loc['source_capture']=='synthetic' and loc['frame_id']=='control-0.5':
            if kind=='回执换帧':q['spatial']['frame_id']='control-0'
            if kind=='回执过期':q['spatial']['valid_until_ms']=loc['rgb_timestamp_ms']
            if kind=='回执停步否决':q['spatial']['stop_space_valid']=False
            if kind=='回执方向矛盾':q['body_evidence']['vector_route']=[0.,0.,-1.]
        return q
    with patch.object(provider,'demo_observation',inputs),patch.object(provider,'build_receipts',receipts):
        r=joint.run_joint()
    assert not r['movement_permission'] and not r['live_actionable']
    assert all(x['task_reason']=='body_direction_unverified' and not x['actionable'] for x in r['real_capture'])
    one,two=r['synthetic'][:2]
    assert one['actionable'] and not one['live_actionable'] and one['valid_until_ms']==1080
    events=[]
    for e in r['queue']:
        d=e.get('data',{})
        if e['type']=='guidance.event':
            assert d['live_actionable'] is False and d['movement_permission'] is False
        if e['type']=='playback.status':
            assert d['state'] not in ('started','completed') or e.get('actual_device_audio') is False and e.get('user_heard') is None
        events.append(dict(type=e['type'],time=e.get('timestamp_mono_ms',d.get('occurred_mono_ms')),
            state=d.get('state'),reason=e.get('reason'),frame=d.get('state_id'),text=d.get('text'),
            id=d.get('event_id') or d.get('target_event_id') or d.get('source_event_id')))
    assert any(x['reason']=='user_ended' for x in events)
    return dict(mode='synthetic_receipt_injection' if kind!='基准' else 'unchanged',aggregate=r['status'],
        baseline=[one['frame_id'],one['task_reason'],one['valid_until_ms']],second=two,events=events)
if __name__=='__main__':
    keys=('基准','原观测换帧','回执换帧','回执过期','原观测停步否决','回执停步否决','回执方向矛盾')
    print(json.dumps({k:test(k) for k in keys},ensure_ascii=False,indent=2))

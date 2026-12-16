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

# 每个提示逐块核对提交给静音接收器的字节，完整回执必须早于截止。
def check_audio():
    folder = lab/'整机联调/短提示静音验证/candidates'
    manifest = read(folder/'manifest.json')
    clips = {}
    for row in manifest['candidates']:
        p = folder/row['file']
        assert sha(p)==row['sha256']
        clips[row['name']] = p.read_bytes()
        assert len(clips[row['name']])==row['bytes']
    assert (root/manifest['source_longan']).read_bytes()==clips['longan_original']
    summary = {}
    for f in sorted((jr/'B②/短提示静音验证/盒端证据').glob('*.json')):
        result = read(f)
        assert result['input_manifest_sha256']==sha(folder/'manifest.json')
        for key, expected in result['module_sha256'].items():
            assert sha(mc/'a_eyes_online'/(key+'.py'))==expected
        assert not any(result[k] for k in ('audio_device_opened','microphone_started','camera_started',
            'network_connected','live_actionable','movement_permission'))
        cases = []
        for c in result['cases']:
            b = clips[c['name']]
            assert hashlib.sha256(b).hexdigest()==c['clip_sha256']
            assert c['deadline_mono_ms']==c['issued_mono_ms']+c['budget_ms']
            assert c['user_heard'] is None and c['output_kind']=='GStreamer fakesink'
            assert not c['late_old_ordinary'] and c['after_clear_handoffs']==0
            start, deadline = c['issued_mono_ms'], c['deadline_mono_ms']
            n = 0
            for k in c['handoffs']:
                if k['phase']=='ordinary':
                    assert n==0
                    continue
                assert k['phase']=='stop'
                assert start <= k['mono_ms'] <= c['clear_mono_ms']
                assert hashlib.sha256(b[n:n+k['bytes']]).hexdigest()==k['sha256']
                n+=k['bytes']
            assert n==c['consumed_stop_bytes'] and n<=len(b)
            assert hashlib.sha256(b[:n]).hexdigest()==c['consumed_prefix_sha256']
            ack = c['full_poll_receipt']
            when = c['full_poll_mono_ms']
            done = (when is not None and when<deadline and ack is not None and
                    ack['rendered_bytes']==n==len(b) and ack['sha256']==c['clip_sha256'] and
                    ack['sink']=='timed_null' and when>=c['last_stop_handoff_ms'])
            assert done==c['completed_before_deadline']
            cases.append({'name':c['name'],'bytes':n,'total':len(b),'complete':done,
                          'full_receipt_after_ms':None if when is None else when-start,
                          'remaining_ms':None if when is None else deadline-when,
                          'clear_after_ms':c['clear_mono_ms']-start,
                          'last_handoff_minus_deadline_ms':c['last_stop_handoff_ms']-deadline,
                          'bytes_handed_off_at_or_after_deadline':sum(q['bytes'] for q in c['handoffs']
                                 if q['phase']=='stop' and q['mono_ms']>=deadline)})
        summary[f.stem]={'cases':len(cases),'complete':sum(c['complete'] for c in cases),
                         'at_or_after_deadline':sum(c['bytes_handed_off_at_or_after_deadline']>0 for c in cases),
                         'digest':sha(f),'details':cases}
    assert len(summary)==7
    return summary

# 不把旧控制器已起播时沿用上一段 ID 的行为计入有效观测时间。
def check_risk():
    d = jr/'C①/持续风险复核'
    info = read(d/'指纹.json')
    for k,v in info['inputs_sha256'].items():
        assert sha(root/k)==v, k
    for k,v in info['outputs_sha256'].items():
        assert sha(d/k)==v, k
    assert sha(d/'复核.py')==info['review_sha256']
    t = read(d/'逐帧实算.json')
    q,s = t['queued'],t['started']
    assert len(q)==len(s)==26
    for i,row in q.items():
        assert row['seq']==int(i)==row['depthFrame']+1
        assert row['validUntilNs']-row['observedNs']==500_000_000
        assert row['status']==row['recordedStatus']==s[i]['status']
        assert row['png_sha256']==s[i]['png_sha256']
    assert q['3448']['status']=='unknown' and q['3448']['outputs'][0]['type']=='output.cancel'
    assert s['3448']['tailOnly'] and not s['3448']['outputs']
    def at(rec,seq):
        return rec[str(seq)]['outputs'][0]['data']['event_id']
    assert at(q,3441)!=at(q,3451) and at(s,3441)==at(s,3451)
    events=read(d/'B②_同风险事件样例.json')['events']
    assert [r['seq'] for r in events]==list(range(3441,3449))+list(range(3451,3456))+[None]
    for r in events[:-1]:
        assert r['event']==q[str(r['seq'])]['outputs'][0]
    budgets=[]
    for group in (events[:8],events[8:]):
        beginning=group[0]['event']['timestamp_mono_ms']
        first=group[0]['event']['data']['valid_until_mono_ms']
        latest=first
        for r in group[:-1]:
            e=r['event']
            assert e['timestamp_mono_ms']<latest
            assert e['data']['issued_mono_ms']==beginning
            assert e['data']['event_id']==group[0]['event']['data']['event_id']
            latest=e['data']['valid_until_mono_ms']
            assert latest==r['observedNs']//1_000_000+500
        cancel=group[-1]['event']
        assert cancel['type']=='output.cancel'
        end=min(cancel['timestamp_mono_ms'],latest)
        budgets.append([group[0]['seq'],len(group)-2,first-beginning,latest-beginning,
                        end-beginning,cancel['data']['reason']])
    return {'archive_rows':len(q),'fingerprint_inputs':len(info['inputs_sha256']),'first_missing_seq':3448,
            'old_id_reused_when_started':True,
            'fields':['first_seq','subsequent_updates','initial_ms','last_deadline_ms','usable_ms','end_reason'],
            'groups':budgets}
if __name__=='__main__':
    print(json.dumps({'real_depth_fixture_control':check_risk(),'independent_synthetic_orin':check_audio(),
         'not_one_session':True, 'audio_device_proven':False,'user_heard':None,'movement_permission':False},
         ensure_ascii=False,indent=2))

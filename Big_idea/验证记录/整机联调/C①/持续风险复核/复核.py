"""C①本机离线复核。只读取开发帧与既存记录，不连接输出，不生成通行许可。"""
from pathlib import Path
import hashlib
import json
import sys
from types import SimpleNamespace
from copy import deepcopy
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'Main_Control/guidance_control/control.py').is_file())
MC = ROOT / 'Main_Control'
GC = MC / 'guidance_control'
CAND = MC / 'spatial_check/contract_candidate'
ONLINE = ROOT / 'A_Eyes_Online/Main_Control'
SESSION = 'classroom_live_20261115T064209Z_62d5'
ARCHIVE = MC / 'integration/results/wearable_first_20261115' / SESSION / 'events.jsonl'
DEPTH = MC / 'integration/results/classroom_guidance_10h_20261115/wearable_stop_native'
BASE = ROOT / 'Big_idea/验证记录/受控走廊摆障/S1'
HISTORY = GC / 'results/unified_delivery_20261114/check_20261114T132528Z_752d7c/pipeline.json'
ORIN = ROOT / 'Big_idea/验证记录/整机联调/B②/Orin静音联验/盒端证据/consumption_third.json'
CONTRACT = ROOT / 'Big_idea/语音交互任务下达/02-主控与交互接口合同.md'
CLOCK = 'c1-archive-62d5-monotonic'
NS = 1_000_000
RANGE = range(3430, 3456)
FILES = [CAND / f for f in ('wearable_stop_runtime.py','producer.py','front_surface.py')]
FILES += [GC / f for f in ('control.py','policy.py','README.md','nuo_receiver_candidate/README.md')]
FILES += [ONLINE / 'wearable_session' / f for f in ('orin_consumption.py','stationary_stop_adapter.py','portable_stationary.py')]
FILES += [ONLINE / 'spatial_check/contract_candidate/front_surface.py', CONTRACT, ARCHIVE, HISTORY,
          BASE / 'depth.jsonl', BASE / 'summary.json', ORIN]
SHORT = ROOT / 'Big_idea/验证记录/整机联调/B②/短提示静音验证/盒端证据'
REPEATS = [SHORT / f'repeat_{name}_500.json' for name in ('longan','xiaoxiao')]
FILES += REPEATS + [GC/'nuo_client.py',GC/'results/unified_delivery_20261114/交付结果.md']
FILES += [DEPTH / f'{i:06d}.png' for i in RANGE]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprints():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in FILES}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            yield json.loads(line)


def dump(name, obj):
    s = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    dst = HERE / name
    if dst.exists():
        assert dst.read_bytes() == s.encode(), f'复跑与锁定版不一致，保留原文件 {name}'
    else:
        dst.write_bytes(s.encode())


LOCK = fingerprints()
sys.path[:0] = [str(CAND),str(GC)]
import control
import policy
import producer
import wearable_stop_runtime as wr
import front_surface
for module in (control, policy, producer, wr, front_surface):
    assert Path(module.__file__).resolve() in FILES
assert sha(CAND/'front_surface.py') == sha(ONLINE/'spatial_check/contract_candidate/front_surface.py')
assert sha(ARCHIVE) == read(BASE/'summary.json')['depth']['events_sha']
idx = {r['seq']:r for r in rows(BASE/'depth.jsonl') if r['seq'] in RANGE}
original, raw, sources = {}, {}, []
for r in rows(ARCHIVE):
    if r['kind'] == 'source' and r.get('sourceEpoch') == 1 and r['session'] == SESSION:
        sources.append(r)
    if r['kind'] == 'observation' and r.get('seq') in RANGE:
        assert r['seq'] not in original
        original[r['seq']] = r
assert len(sources) == 1
scale = sources[0]['depthScaleM']
for i in RANGE:
    r, rec, png = original[i], idx[i], DEPTH / f'{i:06d}.png'
    assert r['mode']=='live' and rec['evidence']=='recorded_Z16'
    assert rec['session']==r['session']==SESSION and r['sourceEpoch']==rec['epoch']==1
    assert r['original']==rec['original'] and r['observedNs']==rec['observed_ns']
    assert r['emittedNs']==rec['evaluated_at_archive_ns'] < r['validUntilNs']
    assert r['validUntilNs']==rec['expires_ns']==r['observedNs']+500*NS
    assert sha(png)==rec['png_sha']
    raw[i] = cv2.imdecode(np.frombuffer(png.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
    assert raw[i].shape==(480,640) and raw[i].dtype==np.uint16
    if i>RANGE.start:
        prev = original[i-1]
        assert all(prev[k]<r[k] for k in ('observedNs','emittedNs'))
        assert all(prev['original'][k]<r['original'][k] for k in ('depthFrame','depthTimestampMs'))


def message(kind, ms, data, output=False):
    return dict(type=kind, schema_version='interaction.v0.1', timestamp_mono_ms=ms, clock_id=CLOCK,
                status='ok', session_id=SESSION, evidence_mode='synthetic', data=data,
                producer=dict(role='interaction',instance_id='c1-null') if output else
                         dict(role='test_fixture',instance_id='c1-source'))


def intent(action, ms):
    text = {'start':'开始引导','pause':'暂停引导','end':'结束引导'}[action]
    msg = message('control.intent', ms, dict(action=action+'_guidance', utterance_id=action,
                  source_kind='synthetic_fixture',final_transcript=text,user_confirmed=True,asr_stage='final'))
    return dict(msg, message_id='msg-'+action,request_id='req-'+action,deadline_mono_ms=ms+100)


def new_control(main=True, sink=True):
    gc = control.GuidanceControl(instance_id='c1-offline', fixture_mode=True)
    ms = original[RANGE.start]['observedNs']//NS - 10
    gc.handle(message('capabilities.result',ms,dict(scene_state=True,guidance_refresh=main)))
    gc.handle(message('capabilities.result',ms+1,dict(playback=True,guidance_refresh=sink,
                                                     guidance_single_segment=True),True))
    out = gc.handle(intent('start',ms+2))
    assert gc.mode=='active_local' and gc.local_observing, out
    return gc


class Log:
    def __init__(self):
        self.items = []

    async def publish(self, items):
        self.items.extend(deepcopy(x) for x in items if x['type'] in ('guidance.event','output.cancel'))


def sync(coro):
    # 只执行同步完成的协程，绝不建立网络连接或启用设备。
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    raise RuntimeError('意外出现等待，本次中止')


def ack(event_id, ms, state):
    return message('playback.status',ms,dict(source_event_id=event_id,utterance_id='sim-1',
            priority='emergency',segment_index=0,occurred_mono_ms=ms,state=state,start_basis='estimated'),True)


def replay(started):
    now = [original[RANGE.start]['observedNs']]
    source = producer.ObstacleContractPlayer(session=SESSION,producer_id='c1-source',
                    clock_id=CLOCK,evidence_mode='synthetic',clock=lambda:now[0])
    rt = wr.make_wearable_runtime(source=source,scale=scale,session=SESSION,epoch=1)
    gc, sink = new_control(), Log()
    co = producer.CandidateCoordinator(source,gc,sink,clock=lambda:now[0],runtime=rt)
    trace, scenes = {}, {}
    with patch.object(wr,'time',SimpleNamespace(monotonic_ns=lambda:now[0])):
        for i in RANGE:
            r = original[i]
            now[0] = r['emittedNs']
            n = len(sink.items)
            result = rt.observe(raw[i],None,{},seq=i,observed_ns=r['observedNs'],
                                sdk_frame=r['original']['depthFrame'])
            fact = result['frontSurface']
            assert result['movementPermission'] is False and not result['footSpaceConfirmed']
            assert fact['deadlineNs']==r['validUntilNs']
            recorded = r['observationRecovery']['frontSurface']
            if source.queue.qsize():
                scenes[i] = deepcopy(source.queue.queue[0])
            sync(co.pump())
            if i==3441:
                event_id = gc.current_event_id
                assert event_id, list(co.outputs)[-1]
                for k, state in enumerate(['queued','started'] if started else ['queued'],1):
                    sync(co.handle(ack(event_id,now[0]//NS+k,state)))
                    assert gc.playback[event_id+':sim-1:0']['state']==state
            trace[i] = dict(seq=i,depthFrame=r['original']['depthFrame'],
                depthTimestampMs=r['original']['depthTimestampMs'],depthClock=r['original']['depthClock'],
                observedNs=r['observedNs'],emittedNs=r['emittedNs'],validUntilNs=r['validUntilNs'],
                png_sha256=idx[i]['png_sha'],status=fact['status'],recordedStatus=recorded['status'],
                geometry=fact['geometry'],area=fact['areaPixels'],axisM=fact['axialDistanceM'],bbox=fact['bbox'],reason=fact['reason'],
                blockedRun=fact['dispatchObservations'],dispatch=fact['dispatchReady'],tailOnly=source.tail_only,
                scene=scenes.get(i),outputs=sink.items[n:])
    assert not co.delivery_errors and not source.dropped
    # 仅在开发片段末端停止喂帧。到点主动传 tick，不推断片段外真实状况。
    checks = []
    if not started:
        first = trace[3451]['outputs'][0]['data']
        final_ms = trace[3455]['outputs'][0]['data']['valid_until_mono_ms']
        for ms in (first['valid_until_mono_ms'],final_ms-1,final_ms):
            now[0] = ms*NS
            n = len(sink.items)
            sync(co.tick())
            checks.append(dict(ms=ms,active=gc.current_event_id,outputs=sink.items[n:]))
    return trace, scenes, checks


queued, scenes, end_ticks = replay(False)
started, _, _ = replay(True)

def effects(output):
    return [x for x in output if x['type'] in ('guidance.event','output.cancel')]


def probe_scene(case):
    # 用真实派生消息的副本做隔离变体，不回写实录。故意换源、改字段和延迟都只属反例。
    gc = new_control(main=case!='no_main',sink=case!='no_sink')
    first = effects(gc.handle(deepcopy(scenes[3441])))[0]['data']
    msg = deepcopy(scenes[3442])
    deadline = first['valid_until_mono_ms']
    timestamp = msg['timestamp_mono_ms']
    pre = []
    if case=='other_id':
        msg['data'].update(risk_segment_id='other',state_id='other')
    elif case=='other_session_same_keys':
        msg['session_id'] = 'isolated-other-session'
    elif case=='other_epoch':
        msg['data']['source_epoch'] += 1
    elif case=='no_frame':
        msg = dict(type='guidance.tick',timestamp_mono_ms=deadline-1)
    elif case=='duplicate':
        msg = deepcopy(scenes[3441])
    elif case=='late_equal':
        msg['timestamp_mono_ms'] = deadline
    elif case=='late_after':
        msg['timestamp_mono_ms'] = deadline+1
    elif case=='beyond_origin':
        msg['data']['valid_until_mono_ms'] += 1
    elif case in ('end','pause'):
        pre = effects(gc.handle(intent(case,timestamp-1)))
    elif case=='completed':
        for k,state in enumerate(['queued','started','completed'],1):
            pre.extend(effects(gc.handle(ack(first['event_id'],first['issued_mono_ms']+k,state))))
    elif case=='disconnect':
        pre = effects(gc.handle(message('guidance.output_connection',timestamp-1,dict(connected=False))))
    elif case=='rollback':
        msg['data']['sequence']=3440
    result = effects(gc.handle(msg))
    tick = effects(gc.handle(dict(type='guidance.tick',timestamp_mono_ms=deadline))) if case in (
        'no_main','no_sink','no_frame','duplicate','other_epoch','beyond_origin','same') else []
    return dict(pre=pre,at_input=result,tick_at_first_deadline=tick)


def probe_policy(case):
    # 以下纯模拟策略声明，只用于验证分支，不对真实深度帧补写运动、姿态或碰撞标签。
    gc = new_control()
    out = []
    for seq,ts in enumerate((100_000_000,100_000_066),1):
        ref = 'fixture-frame-'+str(seq)
        fact = dict(schema='guidance-policy.v1',clock_id=CLOCK,session_id='policy-fixture',
                    source_epoch=1,sequence=seq,observed_mono_ms=ts,valid_until_mono_ms=ts+500,
                    source_ref=ref)
        if case=='safety_stop':
            fact['motion'] = dict(source_ref=ref,valid_until_mono_ms=ts+500,state='moving',
                        approaching_unknown=True,distance_to_unknown_m=.5,stop_budget_m=.6)
        else:
            h = dict(kind='imminent_collision',risk_id='risk-B' if case=='changed' and seq==2 else 'risk-A',
                     source_ref=ref,valid_until_mono_ms=ts+500)
            if case=='no_risk_id':
                del h['risk_id']
            if case=='no_refs':
                del h['source_ref'],fact['source_ref']
            fact['hazard'] = h
        msg = message('guidance.policy_evidence',ts+1,dict(fact=fact))
        msg['session_id'] = fact['session_id']
        out.append(dict(fact=fact,outputs=effects(gc.handle(msg))))
    return out


scene_tests = {k:probe_scene(k) for k in ('same','no_main','no_sink','no_frame','duplicate',
    'late_equal','late_after','beyond_origin','other_id','other_epoch','other_session_same_keys',
    'end','pause','completed','disconnect','rollback')}
policy_tests = {k:probe_policy(k) for k in ('same','changed','safety_stop','no_risk_id','no_refs')}


def adapter_probe():
    # 本机只用不可播放的单字节标记与计数器，绝不打开设备、加载音频或启动监听器。
    sys.path.insert(0,str(ONLINE/'wearable_session'))
    from stationary_stop_adapter import StationaryStopAdapter

    class Counter:
        pushes = clears = 0

        def push(self, rid, marker):
            assert marker == b'x'
            self.rid = rid
            self.pushes += 1

        def finish(self, rid):
            assert rid==self.rid

        def clear(self):
            self.clears += 1

    class Sim:
        generation = 0
        audio_source = 'box_headset'
        prompts = {'guidance_stop':b'x'}
        player = Counter()

        async def interrupt(self, **kwargs):
            self.generation += 1

    sim = Sim()
    adapter = StationaryStopAdapter(sim,fixture=True,clock_ms=lambda:ms)
    observations = []
    for i in (3441,3442):
        event = queued[i]['outputs'][0]
        ms = event['timestamp_mono_ms']
        d = event['data']
        observations.append(sync(adapter.inject_fixture(d['event_id'],d['valid_until_mono_ms'],d['text'])))
    ms = queued[3441]['outputs'][0]['data']['valid_until_mono_ms']
    adapter.tick()
    return dict(simulated=True,results=observations,pushes=sim.player.pushes,clears=sim.player.clears,
                tick_ms=ms,trace=adapter.trace,active_at_original_deadline=bool(adapter.active))


adapter = adapter_probe()

def no_refresh_end():
    gc = new_control(sink=False)
    timeline = []
    for i in range(3451,3456):
        timeline.append(dict(seq=i,outputs=effects(gc.handle(deepcopy(scenes[i])))))
    ms = scenes[3451]['data']['valid_until_mono_ms']
    timeline.append(dict(ms=ms,outputs=effects(gc.handle(dict(type='guidance.tick',timestamp_mono_ms=ms)))))
    return timeline


def check_segment(lo,hi):
    first = queued[lo]['outputs'][0]['data']
    seen_msg, prev_seq, prev_until, prev_seq_time = set(), -1, -1, -1
    common = ('event_id','state_id','text','priority','interrupt_policy','supersedes_event_id','issued_mono_ms')
    for i in range(lo,hi+1):
        row = queued[i]
        assert row['status']=='blocked' and row['dispatch'] and len(row['outputs'])==1
        item = row['outputs'][0]
        assert item['type']=='guidance.event' and item['evidence_mode']=='synthetic'
        assert item['message_id'] not in seen_msg and item['timestamp_mono_ms']==row['emittedNs']//NS
        seen_msg.add(item['message_id'])
        d = item['data']
        assert d['priority']=='emergency' and d['text']=='停下。'
        assert all(d[k]==first[k] for k in common)
        assert (d.get('refresh') is True if i!=lo else 'refresh' not in d)
        assert d['sequence']>prev_seq and row['observedNs']>prev_seq_time
        assert d['state_id']==scenes[i]['data']['risk_segment_id']
        assert d['valid_until_mono_ms']==row['validUntilNs']//NS==row['observedNs']//NS+500
        assert d['valid_until_mono_ms']>max(item['timestamp_mono_ms'],prev_until)
        if i!=lo:
            assert item['timestamp_mono_ms']<prev_until
        prev_seq,prev_until,prev_seq_time = d['sequence'],d['valid_until_mono_ms'],row['observedNs']
    return dict(first_id=first['event_id'],start_ms=first['issued_mono_ms'],first_until_ms=first['valid_until_mono_ms'],
                last_until_ms=prev_until,first_budget_ms=first['valid_until_mono_ms']-first['issued_mono_ms'],
                last_budget_ms=prev_until-first['issued_mono_ms'],refresh_count=hi-lo)


def is_cancel(e, target=None):
    return e['type']=='output.cancel' and (target is None or e['data']['target_event_id']==target)


def is_refresh(e):
    return e['type']=='guidance.event' and e['data'].get('refresh') is True


a,b = check_segment(3441,3447),check_segment(3451,3455)
assert a['first_id']!=b['first_id']
assert all(queued[i]['status']==queued[i]['recordedStatus'] for i in RANGE)
assert all(queued[i]['outputs']==started[i]['outputs'] for i in range(3430,3448))
assert [i for i in RANGE if queued[i]['outputs']]==list(range(3441,3449))+list(range(3451,3456))
loss = queued[3448]
assert loss['status']=='unknown' and is_cancel(loss['outputs'][0],a['first_id'])
a['withdraw_ms'] = loss['outputs'][0]['timestamp_mono_ms']
a['strict_window_ms'] = a['withdraw_ms']-a['start_ms']
assert a['strict_window_ms']==446
assert all(started[i]['tailOnly'] and not started[i]['outputs'] for i in range(3448,3451))
for i in range(3451,3456):
    e = started[i]['outputs'][0]
    assert is_refresh(e) and e['data']['event_id']==a['first_id']
assert [t['active'] for t in end_ticks]==[b['first_id'],b['first_id'],None]
assert is_cancel(end_ticks[-1]['outputs'][0],b['first_id'])
without = no_refresh_end()
assert all(not t['outputs'] for t in without[1:-1]) and is_cancel(without[-1]['outputs'][0])
assert is_refresh(scene_tests['same']['at_input'][0])
for k in ('no_main','no_sink','no_frame','duplicate','other_epoch','beyond_origin'):
    t = scene_tests[k]
    assert t['at_input']==[] and is_cancel(t['tick_at_first_deadline'][0],a['first_id'])
for k in ('late_equal','late_after'):
    assert is_cancel(scene_tests[k]['at_input'][0],a['first_id'])
for k in ('pause','end','disconnect'):
    assert is_cancel(scene_tests[k]['pre'][0],a['first_id']) and not scene_tests[k]['at_input']
assert not scene_tests['completed']['at_input']
replaced = scene_tests['other_id']['at_input']
assert is_cancel(replaced[0],a['first_id']) and replaced[1]['data']['event_id']!=a['first_id']
assert is_refresh(scene_tests['other_session_same_keys']['at_input'][0])
assert not scene_tests['rollback']['at_input']
assert is_refresh(policy_tests['same'][1]['outputs'][0])
assert is_cancel(policy_tests['changed'][1]['outputs'][0])
assert is_cancel(policy_tests['safety_stop'][1]['outputs'][0])
assert all(is_refresh(policy_tests[k][1]['outputs'][0]) for k in ('no_risk_id','no_refs'))
assert adapter['results'][1]['reason']=='duplicate_or_expired' and adapter['pushes']==adapter['clears']==1
assert not adapter['active_at_original_deadline']

old = read(HISTORY)
historical = {k:old[k] for k in ('schema','evidence_mode','actualAudioPlayed','captureSession','frameRange',
            'attemptedFrames','skippedFrames','firstRisk','initialRiskEvents','refreshEvents','riskPlaybackReceiptStates')}
assert historical['refreshEvents']==24 and not historical['actualAudioPlayed']
orin = read(ORIN)
assert orin['source']=='synthetic_test_fixture' and not orin['real_event_received']
pcm = []
for t in orin['trials']:
    chunks = [c for c in t['fakesink_handoffs'] if c['phase']=='stop']
    n = sum(c['bytes'] for c in chunks)
    assert n==t['stop_consumed_bytes']<t['stop_total_bytes'] and not t['stop_complete_in_fakesink']
    assert max(c['monotonic_ms'] for c in chunks)<t['deadline_mono_ms']==t['issued_mono_ms']+500
    pcm.append(dict(mode=t['mode'],consumed=n,total=t['stop_total_bytes'],cleared_after=t['cleared_mono_ms']-
                   t['issued_mono_ms'],handoffs_ms=[c['monotonic_ms']-t['issued_mono_ms'] for c in chunks]))
short = []
for p in REPEATS:
    dataset = read(p)
    assert dataset['source']=='synthetic_test_fixture' and not dataset['audio_device_opened']
    cases = dataset['cases']
    assert len(cases)==5
    latencies = []
    for c in cases:
        rec = c['full_poll_receipt']
        assert c['completed_before_deadline'] and rec['sink']=='timed_null'
        assert c['clip_bytes']==rec['rendered_bytes']==c['consumed_stop_bytes']
        assert c['clip_sha256']==rec['sha256']==c['consumed_prefix_sha256']
        latencies.append(c['full_poll_mono_ms']-c['issued_mono_ms'])
    short.append(dict(name=c['name'],text=c['text'],poll_delays_ms=latencies,
                      arithmetic_only_remaining_ms=[a['strict_window_ms']-v for v in latencies]))

# 原始发出时刻、原始帧截止与事件时钟分开。最后一个撤销由模拟停喂后的 tick 触发，不伪造第3456帧。
samples = []
for i,row in queued.items():
    for event in row['outputs']:
        samples.append({**{k:row[k] for k in ('seq','depthFrame','depthTimestampMs','depthClock','observedNs',
                       'emittedNs','validUntilNs','png_sha256')},'verified_risk':row['dispatch'],'event':event})
samples.append(dict(seq=None,depthFrame=None,tick_ms=end_ticks[-1]['ms'],verified_risk=False,
                    event=end_ticks[-1]['outputs'][0]))
sample = dict(schema='c1.62d5.events.v1',archive_id=SESSION,source_epoch=1,clock_id=CLOCK,
              recorded_Z16=True,control_fixture=True,receipt_fixture='queued_only_first_event',
              guidance_refresh_fixture=True,live_actionable=False,movement_permission=False,events=samples)
assert len(samples)==14 and len({s['event']['message_id'] for s in samples})==len(samples)
result = dict(recorded_session=SESSION,scale_m=scale,frames=len(raw),match_archive_status=26,
              time_basis='observedNs / emittedNs / validUntilNs, floor(ns / 1000000)',
              control_fixture=True,live_actionable=False,movement_permission=False,
              first=a,second=b,end_ticks=end_ticks,no_sink_second=without,
              simulated_started_cross_gap=dict(same_id=started[3451]['outputs'][0]['data']['event_id'],
              until_ms=started[3455]['outputs'][0]['data']['valid_until_mono_ms']),
              scene_tests=scene_tests,policy_tests=policy_tests,adapter_fixture=adapter,
              history=historical,orin_silent=pcm,short_silent_arithmetic_only=short)

assert LOCK==fingerprints(), '输入变化，停止导出'
dump('B②_同风险事件样例.json',sample)
dump('逐帧实算.json',dict(queued=queued,started=started))
dump('核验结果.json',result)
dump('指纹.json',dict(inputs_sha256=LOCK,review_sha256=sha(Path(__file__)),
     environment=dict(python=sys.version,cv2=cv2.__version__,numpy=np.__version__),
     outputs_sha256={f:sha(HERE/f) for f in ('逐帧实算.json','核验结果.json','B②_同风险事件样例.json')}))
print(a,b)
print('已核对原始帧、控制输出和反例。未接设备。')


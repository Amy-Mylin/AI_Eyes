"""在开发机复查三个盲用行走问题，只读既有资料，结果输出到标准输出。"""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
SPATIAL = PROJECT / 'Main_Control/spatial_check'
sys.path.insert(0, str(SPATIAL / 'contract_candidate'))
sys.path.insert(0, str(PROJECT / 'A_Eyes_Online/Main_Control/motion'))
from front_surface import FrontSurface
from score import published_directions
from control import GuidanceControl
from test_policy import fact


def read(path):
    return json.loads(path.read_bytes())


def chair_narrows():
    folder = SPATIAL / 'results/continuous_chairs_20261111T121347Z_d126'
    record = read(folder / 'result.json')
    onset = read(folder / '计时核对.json')['motion_start_index']
    frames = record['frames']
    limit = record['baseline_gap_px'] * .65
    streak = 0
    for row in frames[record['baseline_index'] + 1:]:
        pair = row['pair']
        streak = streak + 1 if pair and pair['gap_px'] <= limit else 0
        if streak == 3:
            break
    warning = record['warning']
    assert streak == 3 and row['index'] == warning['frame_index']
    first = frames[row['index'] - 2]
    return dict(source=record['session'], mode=record['mode'], first_visible_motion=onset,
                first_narrow_frame=first['index'], warning_frame=row['index'],
                since_visible_motion_ms=round((warning['issued_ns'] - frames[onset]['received_ns']) / 1e6, 3),
                since_threshold_ms=round((warning['issued_ns'] - first['received_ns']) / 1e6, 3),
                message=warning['text'], actual_audio_onset_ns=record['audio_onset_ns'])


def standing_turn():
    folder = PROJECT / '联网链路测试/数据/20261201_交叉归档核对/dev_tracks/hin_frozen_D'
    trace = folder / 'travel.jsonl'
    run = read(folder / 'run.json')
    assert hashlib.sha256(trace.read_bytes()).hexdigest() == run['travel_sha256']
    rows = list(map(json.loads, trace.read_text(encoding='utf-8').splitlines()))
    with (folder / 'poses.csv').open(encoding='utf-8', newline='') as source:
        first = int(next(csv.DictReader(source))['sensor_ns'])
    ref = read(PROJECT / 'A_Eyes_Online/联网链路测试/盒端复验/20261201_补采归档/D阶段核对.json')
    offset = ref['side_to_sensor_seconds_approx']
    windows = published_directions(rows)
    phases = {}
    for label in ('pivot_at_A', 'towards_A'):
        marker = ref['source_deployment']['markers'][label]
        lo, hi = [first + round((sec + offset) * 1e9) for sec in marker['side_s']]
        samples = [r for r in rows if lo <= r['sensor_ns'] < hi]
        assert samples
        phases[label] = dict(side_video_s=marker['side_s'], samples=len(samples),
                             tracked=sum(r['pose_status'] == 'tracked' for r in samples),
                             reported=sum(r['direction_xy'] is not None for r in samples),
                             published_in_window=any(start < hi and end > lo for start, end in windows),
                             within_window_path_delta_m=round(samples[-1]['observed_path_m'] -
                                                               samples[0]['observed_path_m'], 6))
    assert not phases['pivot_at_A']['published_in_window'] and phases['towards_A']['published_in_window']
    return dict(source=str(trace.relative_to(PROJECT)), sha256=run['travel_sha256'],
                phase_alignment='沿用原 D 侧拍的约 14 秒对时，仅用于长片段核对', phases=phases)


def covered_camera():
    folder = PROJECT / 'Main_Control/integration/results/classroom_live_20261111/classroom_occluded_20261111T084529Z_36fb'
    meta = read(folder / 'manifest.json')
    stage = next(s for s in meta['stages'] if s['label'] == '缺测')
    counts = Counter()
    monitor = FrontSurface()
    for seq, frame in enumerate(stage['frames'], start=1):
        pixels = np.fromfile(folder / '05_缺测' / frame['file'], dtype=np.uint8)
        raw = cv2.imdecode(pixels, cv2.IMREAD_UNCHANGED)
        assert raw is not None and raw.shape == (480, 640) and raw.dtype == np.uint16
        observed = frame['host_monotonic_ns']
        result = monitor.observe(raw, meta['depth']['scale_m'], session=meta['session_id'],
                                 epoch=1, seq=seq, sdk_frame=frame['frame_number'],
                                 observed_ns=observed, now_ns=observed + 1_000_000)
        counts[result['status']] += 1
        assert result['movementPermission'] is False and not result.get('clearConfirmed')
    assert counts == {'unknown': len(stage['frames'])} and stage['frames']
    return dict(source=str(folder.relative_to(PROJECT)), native_depth_status=dict(counts),
                movement_permission_frames=0, clock='逐帧使用记录时刻加 1 毫秒作为离线求值时刻')


def controller_transition(change):
    """分别从已提交的导航提示复查三种过渡。使用合成时钟和内存输出。"""
    control = GuidanceControl(instance_id='blind-walk-review', fixture_mode=True)
    for role, name, caps in [('test_fixture', 'input', {'scene_state': True, 'guidance_refresh': True}),
                             ('interaction', 'output', {'playback': True, 'guidance_refresh': True})]:
        control.handle(dict(schema_version='interaction.v0.1', type='capabilities.result', status='ok',
                            timestamp_mono_ms=1000, clock_id='clock-one', evidence_mode='synthetic',
                            producer=dict(role=role, instance_id=name), data=caps))
    control.mode, control.task_kind, control.task_id = 'active_local', 'local', 'review'

    def send(item):
        return control.handle(dict(schema_version='interaction.v0.1', type='guidance.policy_evidence',
                                   timestamp_mono_ms=item['observed_mono_ms'], clock_id='clock-one',
                                   evidence_mode='synthetic', producer=dict(role='test_fixture', instance_id='input'),
                                   data=dict(fact=item)))

    initial = next(m['data'] for m in send(fact()) if m['type'] == 'guidance.event')
    changed = fact(2, now=1060)
    changed['authorization']['approved'] = False
    if change == 'localization_lost':
        changed['setup'] = {'status': 'relocalization_pending'}
    elif change == 'incoming_obstacle':
        changed['hazard'] = dict(kind='imminent_collision', risk_id='incoming',
                                 source_ref=changed['source_ref'], valid_until_mono_ms=1460)
    outputs = send(changed)
    cancels = [m for m in outputs if m['type'] == 'output.cancel']
    events = [m['data'] for m in outputs if m['type'] == 'guidance.event']
    assert initial['priority'] == 'navigation'
    assert [m['data']['target_event_id'] for m in cancels] == [initial['event_id']]
    assert all(e['priority'] != 'navigation' for e in events)
    if change == 'basis_withdrawn':
        assert not events
    elif change == 'localization_lost':
        assert [e['text'] for e in events] == ['请先停步，我还没确认你的位置。']
    else:
        assert [(e['priority'], e['text']) for e in events] == [('emergency', '停下。')]
    event_order = [m['type'] for m in outputs if m['type'] in ('output.cancel','guidance.event')]
    assert event_order == ['output.cancel'] + ['guidance.event'] * len(events)
    return dict(previous=initial['text'], input_ms=1060, cancel_issued_ms=cancels[0]['timestamp_mono_ms'],
                ordered_outputs=event_order, new_messages=[e['text'] for e in events],
                device_cancel_ack_received=False, physical_output_confirmed=False)


if __name__ == '__main__':
    print(json.dumps(dict(
        scope='桌面离线核对，真实片段分别来自不同场次。主控过渡为独立合成用例，无现场音频。',
        recorded_head_turn=standing_turn(), recorded_fixed_chair=chair_narrows(),
        recorded_occlusion=covered_camera(),
        synthetic_control={s: controller_transition(s) for s in
                           ('basis_withdrawn', 'localization_lost', 'incoming_obstacle')},
        verified_wearer_walk=False
    ), ensure_ascii=False, indent=2))

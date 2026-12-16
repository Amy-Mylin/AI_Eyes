"""同原Z16两帧独立合成成人尺寸CPU诊断；每帧只做一次正常update。"""

import copy
import hashlib
import json
from pathlib import Path
import time

from engine import SpatialEngine


def run(events_file):
    events_file = Path(events_file)
    rows = [json.loads(line) for line in events_file.read_text(encoding='utf-8').splitlines() if line]
    if len(rows) != 7:
        raise ValueError('需要冻结七帧原事件')
    output = []
    for index in (0, 6):
        event = copy.deepcopy(rows[index])
        spec = event['spatial_input']
        spec['body'].update(width_m=.5, height_m=1.8, depth_m=.3,
                            source='synthetic adult-scale diagnostic',
                            width_source='synthetic provisional',
                            height_source='synthetic provisional',
                            depth_source='synthetic provisional')
        spec['body_profile_version'] = 'synthetic-adult-scale-diagnostic-v1'
        path = events_file.parent / spec['depth']['png']
        original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        started = time.perf_counter_ns()
        result = SpatialEngine().update(spec, events_file.parent, event['pose'], event['task'])
        update_ms = (time.perf_counter_ns() - started) / 1e6
        started = time.perf_counter_ns()
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        serialization_ms = (time.perf_counter_ns() - started) / 1e6
        output.append({'source_frame_id': spec['source_frame_id'],
                       'original_z16_sha256': original_hash,
                       'body_profile_version': spec['body_profile_version'],
                       'body': spec['body'], 'normal_update_ms': round(update_ms, 3),
                       'normal_json_ms': round(serialization_ms, 3),
                       'action_candidate': result['action_candidate'],
                       'verdict': result['verdict'],
                       'movement_permission': result['movement_permission'],
                       'reason': result['reason']})
    if (output[0]['action_candidate'] != 'STRAIGHT'
            or output[1]['action_candidate'] != 'OBSERVE'
            or any(item['movement_permission'] is not False for item in output)):
        raise AssertionError('合成成人两帧边界与原源码声明不符')
    return {'schema': 'integration-adult-synthetic-once.v1',
            'evidence': 'synthetic_adult_scale_same_original_z16',
            'source_events_sha256': hashlib.sha256(events_file.read_bytes()).hexdigest(),
            'cases': output,
            'limits': 'f1/f7各新建引擎独立正常调用一次；f7无历史格，未知不代表完整绕行失败或真人尺寸'}

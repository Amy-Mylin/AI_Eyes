"""改变定位丢失的时刻，保留同一测试脚本中的阶段标签和原位置序列。"""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

sys.path.insert(0, str(Path.cwd() / 'A_Eyes_Online/Main_Control'))
from wearable_session import joint


def run_case(lost):
    source = joint.synthetic_location

    def location(task, index, **kw):
        kw['lost'] = index in lost
        return source(task, index, **kw)

    with patch.object(joint, 'synthetic_location', location):
        out = joint.run_joint()
    assert not out['movement_permission'] and not out['live_actionable']
    rows = [v for v in out['synthetic'] if 'rgb_timestamp_ms' in v]
    failures = [v['rgb_timestamp_ms'] for v in rows if v['task_reason'] == 'synthetic_localization_lost']
    events = [dict(time_ms=e['timestamp_mono_ms'], type=e['type'],
                   reason=e.get('reason'), priority=e['data'].get('priority'), text=e['data'].get('text'))
              for e in out['queue'] if e['type'] in ('guidance.event', 'output.cancel')]
    return dict(lost_ms=failures, emergency_ms=[e['time_ms'] for e in events if e['priority']=='emergency'],
                events=events, original_check=out['status'])


if __name__ == '__main__':
    cases = {'原时刻': {1}, '提前一帧': {.5}, '延后一帧': {1.5}, '连续三帧': {.5, 1, 1.5}}
    print(json.dumps(dict(joint_sha256=hashlib.sha256(Path(joint.__file__).read_bytes()).hexdigest(),
                          cases={k:run_case(v) for k,v in cases.items()}), ensure_ascii=False, indent=2))

"""核冻结源码下的真实回放：同帧、失效、路线非行动、EOF 与哈希。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def verify(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    frames = data['frames']
    if data.get('schema') != 'integration-real-replay.v1' or len(frames) != 112:
        raise AssertionError('真实记录帧数或合同版本不符')
    for name, digest in data['source_sha256'].items():
        if name == 'route_package':
            source = Path(__file__).resolve().parents[2] / 'Main_Control/route_navigation/evidence/development_route.json'
        elif name == 'capture_manifest':
            source = Path(data['source_capture']) / 'capture.json'
        elif name == 'integration':
            source = Path(__file__).with_name('replay_real.py')
        elif name == 'replay_clock':
            source = Path(__file__).with_name('replay_clock.py')
        else:
            source = Path(__file__).resolve().parents[2] / f'Main_Control/{name}/' / {
                'sensor_input': 'input.py', 'route_navigation': 'navigation.py',
                'spatial_check': 'check.py', 'guidance_control': 'control.py'}[name]
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise AssertionError(f'{name} 源码或数据已变化，结果不是当前版本')
    for index, row in enumerate(frames):
        pose = row['pose_result']
        if (row['sequence'] != index or row['sample_id'] != pose['frame_id']
                or row['session_id'] != pose['session_id']
                or row['capture_timestamp_ms'] != pose['depth_timestamp_ms']
                or row['capture_time_domain'] != pose['depth_clock']):
            raise AssertionError(f'{index} 帧或时间域归属不一致')
        if pose['tracking'] != 'tracking' and row['pose_evidence_valid_after_frame']:
            raise AssertionError(f'{index} lost/initializing 仍保留旧位姿')
        if row['body_forward_anchor'] is not None or row['task_forward_anchor'] is not None:
            raise AssertionError('未核身体/任务方向被填入')
        navigation = row['saved_route_navigation']
        if navigation is not None and navigation.get('actionable'):
            raise AssertionError('缺身体方向和空间证据却生成可行动路线')
    if (frames[33]['pose_tracking'] != 'tracking' or frames[34]['pose_tracking'] != 'lost'
            or frames[34]['pose_evidence_valid_after_frame']):
        raise AssertionError('f00034 位姿丢失未当帧撤销')
    if (len(data['events']) != 1 or data['events'][0]['type'] != 'source.eof'
            or data['events'][0]['pose_evidence_valid'] or data['events'][0]['route_state'] != 'revoked'
            or data['events'][0]['space_state'] != 'revoked'):
        raise AssertionError('EOF 未撤销旧状态')
    probe = data['guidance_probe']
    if probe['guidance_status']['last_reason'] != 'DEPENDENCY_UNAVAILABLE' or probe['guidance_event_count'] != 0:
        raise AssertionError('真实缺空间依据却发出引导事件')
    routes = [row for row in frames if row['saved_route_location'] is not None]
    if len(routes) != 36:
        raise AssertionError('保存路线查询帧数不符')
    return {'pose': dict(Counter(row['pose_tracking'] for row in frames)),
            'route_location': dict(Counter(row['saved_route_location']['route_status'] for row in routes)),
            'route_reason': dict(Counter(row['saved_route_navigation']['reason'] for row in routes)),
            'eof_revoked': True, 'guidance': 'DEPENDENCY_UNAVAILABLE'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.result), ensure_ascii=False))


if __name__ == '__main__':
    main()

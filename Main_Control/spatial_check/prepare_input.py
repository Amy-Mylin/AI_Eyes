"""把本脚本采集的单帧与实际标定、范围组合为离线空间检查输入。"""

import argparse
import json
import os
from pathlib import Path


def build_input(manifest, stage_label, stage, frame, depth_path, pose, scope,
                output_parent, max_age_s, age_s=0.0):
    """同一份采集帧到空间输入的字段合同，供单帧和整轮离线整理复用。"""
    frame_time = frame['host_monotonic_ns'] / 1e9
    return {
        'schema': 'spatial-check-input.v1',
        'depth': {'png': os.path.relpath(depth_path, output_parent),
                  'scale_m': manifest['depth']['scale_m'],
                  'source': f'采集 session {manifest["session_id"]} 阶段 {stage_label} 帧 {frame["frame_number"]}'},
        'intrinsics': manifest['depth']['intrinsics'], 'camera_to_world': pose,
        'scope': scope, 'body': manifest['setup']['body'],
        'boot_id': manifest['boot_id'], 'session_id': manifest['session_id'],
        'evaluation_mode': 'offline_replay', 'age_origin': 'offline_injected',
        'stage_label': stage_label, 'frame_number': frame['frame_number'],
        'reference_ruler': {'clearance_m': stage.get('ruler_clearance_m'),
                            'source': stage.get('ruler_source'),
                            'operator_note': stage.get('operator_note')},
        'sdk_timestamp_ms': frame['sdk_timestamp_ms'],
        'sdk_timestamp_domain': frame['sdk_timestamp_domain'],
        'frame_monotonic_s': frame_time,
        'evaluation_monotonic_s': frame_time + age_s,
        'max_age_s': max_age_s,
        'max_age_source': 'offline_replay 开发注入值，非正式验收阈值',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--stage', required=True, help='空地、宽、窄、放回、后方阻挡、缺测、恢复')
    parser.add_argument('--frame-index', type=int, default=0)
    parser.add_argument('--pose', type=Path, required=True, help='calibrate_floor 输出或已核验的刚体姿态')
    parser.add_argument('--scope', type=Path, required=True, help='检查范围 JSON，须带 source')
    parser.add_argument('--max-age-s', type=float, default=0.5)
    parser.add_argument('--age-s', type=float, default=0.0, help='离线注入帧龄，超过 max-age-s 测过期')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'),
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'非法数字 {value}')))
    if manifest.get('schema') != 'spatial-capture.v1' or not manifest.get('boot_id'):
        raise ValueError('需要本脚本的盒端采集 manifest 和 boot_id')
    candidates = [(index, item) for index, item in enumerate(manifest['stages'])
                  if item.get('label') == args.stage and item.get('frames')]
    if len(candidates) != 1:
        raise ValueError('指定阶段须恰有一个已采集记录')
    stage_index, stage = candidates[0]
    if not 0 <= args.frame_index < len(stage['frames']):
        raise ValueError('帧序号超出本段')
    frame = stage['frames'][args.frame_index]
    depth_path = args.manifest.parent / f'{stage_index:02d}_{args.stage}' / frame['file']
    if not depth_path.is_file():
        raise ValueError('原始深度 PNG 缺失')
    pose = json.loads(args.pose.read_text(encoding='utf-8'))
    scope = json.loads(args.scope.read_text(encoding='utf-8'))
    spec = build_input(manifest, args.stage, stage, frame, depth_path, pose, scope,
                       args.out.parent, args.max_age_s, args.age_s)
    args.out.write_text(json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(args.out)


if __name__ == '__main__':
    main()

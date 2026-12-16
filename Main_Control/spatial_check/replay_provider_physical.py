"""已存物理合成原Z16经正常Provider.process、自动组件和离线合同记录；不连接设备。"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'contract_candidate'))
sys.path.insert(0, str(HERE.parent / 'route_navigation'))
from classroom_guidance_provider import ClassroomGuidanceProvider, load_candidate_config
from offline_policy_recorder import record_provider_results
from connected_bypass_candidate import intrinsics_fingerprint
from navigation import Frame


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def profile_intrinsics(value):
    return {'width': value['width'], 'height': value['height'],
            'fx': value['fx'], 'fy': value['fy'],
            'cx': value['ppx'], 'cy': value['ppy'],
            'ppx': value['ppx'], 'ppy': value['ppy'],
            'distortion_model': value['model'], 'model': value['model'],
            'coefficients': value['coeffs'], 'coeffs': value['coeffs'],
            'source': '实际D435i profile数值用于物理合成Z16'}


def make_config(first, profile, source_dir, *, normal_scope=False):
    config = load_candidate_config(HERE / 'contract_candidate/classroom-guidance-candidate.json')
    config['mode'] = 'synthetic_fixture'
    config['recording_context_id'] = sha(source_dir / 'frames.jsonl') + ':' + first['spec']['session_id']
    spec = first['spec']
    pose = first['pose']
    t_anchor_rgb = np.asarray(pose['T_anchor_camera'], dtype=float)
    t_rgb_depth = np.asarray(spec['rgb_from_depth']['matrix'], dtype=float)
    t_ground_depth = np.asarray(spec['camera_to_world']['matrix'], dtype=float)
    t_anchor_ground = t_anchor_rgb @ t_rgb_depth @ np.linalg.inv(t_ground_depth)
    session = spec['session_id']
    serial = profile['serial']
    depth = profile_intrinsics(profile['depth'])
    color = profile_intrinsics(profile['color'])
    depth_hash, color_hash = intrinsics_fingerprint(depth), intrinsics_fingerprint(color)
    local_scope = ({'left_m': -1.625, 'right_m': 1.625,
                    'near_m': .1, 'far_m': 4.35, 'cell_m': .125}
                   if normal_scope else
                   {'left_m': -2., 'right_m': 2.,
                    'near_m': .1, 'far_m': 5.1, 'cell_m': .1})
    ground_validity = {'source': '合成世界当前镜头局部硬地面可见范围；仅供软件回放',
                       'x_min_m': local_scope['left_m'],
                       'x_max_m': local_scope['right_m'],
                       'z_near_m': local_scope['near_m'],
                       'z_far_m': local_scope['far_m']}
    source = {'session_id': session, 'source_epoch': 1,
              'reference_epoch': 1, 'boot_id': spec['boot_id'],
              'device_serial': serial,
              'depth_intrinsics_sha256': depth_hash,
              'color_intrinsics_sha256': color_hash}
    config['floor_reference'] = {
        **source, 'status': 'verified', 'source': '物理合成世界已知地面，仅软件fixture',
        'version': 'physical-synthetic-ground-v1',
        'camera_to_world': {'source_kind': 'synthetic_fixture',
                            'source': '物理合成世界深度光心→固定地面锚',
                            'version': 'physical-synthetic-ground-v1',
                            'matrix': t_ground_depth.tolist(),
                            'synthetic_mount_identity': 'simulation-rigid-glasses-mount-v1',
                            'ground_validity': ground_validity},
        'T_anchor_ground': t_anchor_ground.tolist(),
        'ground_validity': ground_validity,
        'depth_sha256': first['png_sha256'],
        'verification_method': 'simulator_ground_truth_not_human_measurement',
        'static_floor_ttl_s': 20.,
        'static_floor_ttl_source': '合成静态场景独立期限，不代表真实场地'}
    config['center_bound'] = {
        **source, 'status': 'verified', 'source_kind': 'synthetic_fixture',
        'version': 'physical-synthetic-body-bound-v1',
        'source': '合成体心包络假设',
        'max_offset_m': .05, 'geometry_error_m': .02,
        'valid_until_s': 100., 'valid_scope': 'synthetic room only'}
    config['task_axis'] = {
        **source, 'status': 'confirmed_startup_alignment',
        'confirmation_source': '合成世界起步前向+z',
        'task_forward_anchor': [0., 0., 1.],
        'synthetic_task_origin_anchor_m': [0., 1.6, 0.],
        'synthetic_map_scope': {'x_min_m': -2., 'x_max_m': 2.,
                                'z_min_m': -3., 'z_max_m': 3.5,
                                'cell_m': local_scope['cell_m'],
                                'source': '物理合成房间有界任务图',
                                'cell_source': 'synthetic trial grid'},
        'synthetic_static_floor_bounds_xz_m': [-2., 2., -3., 3.5],
        'synthetic_reference_source': '合成世界已知任务原点/有限域，未注入free格'}
    config['scope'] = {**local_scope,
                       'source': ('正常34×26/.125m来源窗口合成复核' if normal_scope else
                                  '合成每帧深度光心局部地面窗，原格投到任务图'),
                       'cell_source': 'synthetic trial grid'}
    config['forward_continuation'] = {'distance_m': .5,
                                      'source': '合成前向半米检验，非现场步速门'}
    config['scene_control'] = {
        **source, 'status': 'verified', 'schema': 'controlled-single-chair.v1',
        'source_kind': 'verified_controlled_static_single_chair',
        'id': 'physical-synthetic-single-chair',
        'source': '渲染房间仅单椅/静态墙/无人',
        'obstacle_id': None,
        'single_obstacle_binding': 'first_verified_complete_extent',
        'no_other_movers_verified': True, 'chair_stationary_verified': True,
        'bounds_xz_m': [-2., 2., -3., 3.5],
        'bounds_coordinate_frame': 'synthetic_W_task_xz_m',
        'declared_at_s': 10., 'valid_until_s': 100.}
    config['scene_static_limits'] = {
        'status': 'verified', 'static_free_ttl_s': 20.,
        'static_free_ttl_source': '合成静态场景独立期限',
        'static_structure_ttl_s': 20.,
        'static_structure_ttl_source': '合成椅不移动独立期限'}
    return config, depth, color


def fixed_ground_config(config):
    """仅夹具：原W/T物理范围经首帧真实合成锚变换到固定G。"""
    anchor = np.asarray(config['floor_reference']['T_anchor_ground'], dtype=float)
    origin = np.asarray(config['task_axis']['synthetic_task_origin_anchor_m'], dtype=float)
    up = anchor[:3, 1]
    forward = np.asarray(config['task_axis']['task_forward_anchor'], dtype=float)
    forward -= up * np.dot(up, forward)
    forward /= np.linalg.norm(forward)
    lateral = np.cross(up, forward)
    old = config['scene_control']['bounds_xz_m']
    points = [origin + lateral*x + forward*z for x in (old[0], old[1])
              for z in (old[2], old[3])]
    in_ground = (np.linalg.inv(anchor) @
        np.c_[points, np.ones(4)].T).T[:, [0, 2]]
    config['scene_control']['bounds_xz_m'] = [float(in_ground[:,0].min()),
        float(in_ground[:,0].max()), float(in_ground[:,1].min()),
        float(in_ground[:,1].max())]
    config['scene_control']['bounds_coordinate_frame'] = 'fixed_ground_G_xz_m'
    config['scene_control']['source'] += '；原合成W/T物理范围经首帧锁定锚变换到G'
    for field in ('synthetic_task_origin_anchor_m', 'synthetic_map_scope',
                  'synthetic_static_floor_bounds_xz_m'):
        config['task_axis'].pop(field, None)
    return config


def run(source_dir, output, *, max_frames=None, normal_scope=False,
        profile_calibration=None, fixed_ground_query=False):
    records = [json.loads(line) for line in (source_dir / 'frames.jsonl').open(encoding='utf-8')]
    if max_frames is not None:
        records = records[:max_frames]
    if not records:
        raise ValueError('原合成Z16回放为空')
    profile_path = (Path(profile_calibration) if profile_calibration else
        HERE.parent.parent / 'Scene_Capture/evidence/online4h_20261115/measured/shared-real/source-calibration.json')
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    config, depth_intr, color_intr = make_config(records[0], profile, source_dir,
                                                 normal_scope=normal_scope)
    if fixed_ground_query:
        fixed_ground_config(config)
    calibration = {'session_id': records[0]['spec']['session_id'],
        'device_serial': profile['serial'],
        'depth': depth_intr, 'color': color_intr,
        'depth_to_color_matrix': records[0]['spec']['rgb_from_depth']['matrix'],
        'depth_scale_m': profile['depth_scale_m'],
        'depth_intrinsics_sha256': intrinsics_fingerprint(depth_intr),
        'color_intrinsics_sha256': intrinsics_fingerprint(color_intr)}
    provider = ClassroomGuidanceProvider(config)
    anchor_ground = np.asarray(config['floor_reference']['T_anchor_ground'],
                               dtype=float)
    outputs = []
    processing_ms = []
    for record in records:
        spec, pose = record['spec'], record['pose']
        depth_path = source_dir / record['png']
        if sha(depth_path) != record['png_sha256']:
            raise ValueError('保存原Z16 SHA不匹配')
        raw = np.asarray(Image.open(depth_path), dtype=np.uint16)
        current_ground = (np.linalg.inv(anchor_ground) @
            np.asarray(pose['T_anchor_camera'], dtype=float) @
            np.asarray(spec['rgb_from_depth']['matrix'], dtype=float))
        frame = Frame(source_capture=spec['source_capture'], run_id='physical-synthetic-run',
                      session_id=spec['session_id'], stream_id=spec['stream_id'],
                      frame_id=spec['source_frame_id'], rgb_frame_id=pose['rgb_frame_id'],
                      depth_frame_id=pose['depth_frame_id'],
                      rgb_timestamp_ms=pose['rgb_timestamp_ms'],
                      depth_timestamp_ms=spec['sdk_timestamp_ms'],
                      clock=spec['sdk_timestamp_domain'],
                      depth_clock=spec['sdk_timestamp_domain'],
                      rgb=np.zeros((480, 640, 3), dtype=np.uint8), depth=raw,
                      calibration={**calibration,
                                   'synthetic_current_ground_matrix': (
                                       current_ground.tolist() if fixed_ground_query else
                                       spec['camera_to_world']['matrix']),
                                   'synthetic_fixed_ground_query': fixed_ground_query})
        observed_ns = round(spec['frame_monotonic_s'] * 1e9)
        started = time.perf_counter_ns()
        result = provider.process(frame, depth_path, observed_ns=observed_ns,
            now_ns=observed_ns + 5_000_000, boot_id=spec['boot_id'], source_epoch=1,
            bridge={}, clock_id='recorded-fixture-clock',
            fixture=True, pose_override=pose)
        processing_ms.append(round((time.perf_counter_ns() - started) / 1e6, 3))
        outputs.append(result)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'provider_results.jsonl').write_text('\n'.join(
        json.dumps(row, ensure_ascii=False) for row in outputs) + '\n', encoding='utf-8')
    recorder = asyncio.run(record_provider_results(outputs,
        session_id=records[0]['spec']['session_id']))
    (output / 'policy_records.jsonl').write_text('\n'.join(
        json.dumps(row, ensure_ascii=False) for row in recorder.records) + '\n', encoding='utf-8')
    (output / 'envelopes.jsonl').write_text('\n'.join(
        json.dumps(row, ensure_ascii=False) for row in recorder.output.messages) + '\n',
        encoding='utf-8')
    summary = {'schema': 'physical-synthetic-provider-replay.v1',
        'source_frames_sha256': sha(source_dir / 'frames.jsonl'),
        'provider_source_sha256': sha(HERE / 'contract_candidate/classroom_guidance_provider.py'),
        'candidate_source_sha256': sha(HERE / 'connected_bypass_candidate.py'),
        'frames': len(outputs),
        'normal_source_scope': normal_scope,
        'fixed_ground_query': fixed_ground_query,
        'processing_wall_ms': processing_ms,
        'provider_positive': [i + 1 for i, result in enumerate(outputs)
                              if result['bypass']['status'] in ('candidate', 'advice_candidate')],
        'approved': [i + 1 for i, result in enumerate(outputs)
                     if result['policy_fact']['authorization']['approved']],
        'envelope_types': [row['type'] for row in recorder.output.messages],
        'missing_by_frame': {str(i + 1): result['missing'][:3] for i, result in enumerate(outputs)
                             if result['missing']},
        'limit': '保存原物理合成Z16与明示pose_override/合成场地配置；离线逻辑时间记录，不是当前mono/TCP/实际设备通过'}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding='utf-8')
    print(json.dumps({key: summary[key] for key in
                      ('frames', 'provider_positive', 'approved', 'envelope_types')},
                     ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--normal-scope', action='store_true')
    parser.add_argument('--fixed-ground-query', action='store_true')
    parser.add_argument('--profile-calibration', type=Path)
    args = parser.parse_args()
    run(args.source, args.output, max_frames=args.max_frames,
        normal_scope=args.normal_scope,
        profile_calibration=args.profile_calibration,
        fixed_ground_query=args.fixed_ground_query)


if __name__ == '__main__':
    main()

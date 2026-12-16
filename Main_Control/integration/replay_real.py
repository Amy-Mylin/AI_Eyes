"""同批移动记录：统一输入→顺序局部位姿→空间入参核验；不生成行走许可。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from replay_clock import ReplayClock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Main_Control' / 'sensor_input'))
sys.path.insert(0, str(ROOT / 'Main_Control' / 'route_navigation'))
sys.path.insert(0, str(ROOT / 'Main_Control' / 'spatial_check'))
sys.path.insert(0, str(ROOT / 'Main_Control' / 'guidance_control'))
from input import SceneCaptureReplay  # noqa: E402
from navigation import Frame, LocalTracker, RouteNavigator, load_route  # noqa: E402
from check import validate_intrinsics  # noqa: E402
from control import GuidanceControl  # noqa: E402


def replay(folder, limit=None, route_package=None):
    source = SceneCaptureReplay(folder)
    if source.kind != 'capture':
        raise ValueError('本入口要求移动采集原始 RGB-D 批次')
    source_files = {
        'sensor_input': ROOT / 'Main_Control/sensor_input/input.py',
        'route_navigation': ROOT / 'Main_Control/route_navigation/navigation.py',
        'spatial_check': ROOT / 'Main_Control/spatial_check/check.py',
        'guidance_control': ROOT / 'Main_Control/guidance_control/control.py',
        'integration': Path(__file__),
        'replay_clock': Path(__file__).with_name('replay_clock.py'),
        'capture_manifest': source.folder / 'capture.json',
    }
    if route_package is not None:
        source_files['route_package'] = Path(route_package).resolve()
    source_sha256 = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for name, path in source_files.items()}
    tracker = LocalTracker()
    route = RouteNavigator(load_route(route_package)) if route_package is not None else None
    clock = None
    rows = []
    for packet in source:
        meta = packet.meta
        timestamps = meta['timestamps']
        frame_id = meta['source']['sample_id']
        intr = meta['calibration']['intrinsics']['depth']
        spatial_intr = {'width': intr['size_hw'][1], 'height': intr['size_hw'][0],
                        'fx': intr['fx'], 'fy': intr['fy'], 'cx': intr['cx'], 'cy': intr['cy'],
                        'distortion_model': intr['model'], 'coefficients': intr['coeffs'],
                        'source': f'{source.session_id} 当轮深度流'}
        validate_intrinsics(spatial_intr, packet.depth_z16.shape[1], packet.depth_z16.shape[0])
        if clock is None:
            clock = ReplayClock(source.session_id, timestamps['depth_clock'])
        if timestamps['depth_clock'] != clock.time_domain:
            raise ValueError('回放中途时间域变化')
        clock.advance(timestamps['depth_ms'])
        nav_frame = Frame(source_capture=source.folder.name, run_id=source.run_id,
                          session_id=source.session_id, stream_id='d435i-rgbd', frame_id=frame_id,
                          rgb_frame_id=source.manifest['samples'][meta['sequence']]['rgb_frame'],
                          depth_frame_id=source.manifest['samples'][meta['sequence']]['depth_frame'],
                          rgb_timestamp_ms=timestamps['rgb_ms'], depth_timestamp_ms=timestamps['depth_ms'],
                          clock=timestamps['rgb_clock'], depth_clock=timestamps['depth_clock'],
                          rgb=packet.rgb_bgr, depth=packet.depth_z16, calibration=source.manifest)
        pose = tracker.update(nav_frame) if packet.spatial_ready() else {
            'tracking': 'lost', 'reason': ','.join(meta['validity']['reasons']),
            'reference_epoch': tracker.epoch, 'T_anchor_camera': None, 'valid_until_ms': None}
        clock.set_epoch(str(pose['reference_epoch']))
        position = None
        if pose['tracking'] == 'tracking' and pose['T_anchor_camera'] is not None:
            matrix = np.asarray(pose['T_anchor_camera'])
            position = [round(float(v), 4) for v in matrix[:3, 3]]
            max_age = pose['valid_until_ms'] - timestamps['depth_ms']
            if max_age > 0:
                clock.publish('pose', frame_id, meta['sequence'], timestamps['depth_ms'],
                              max_age, str(pose['reference_epoch']))
        else:
            clock.revoke('pose')
        route_location = route_state = None
        if route is not None and meta['sequence'] >= 76:
            route_location = route.localize(nav_frame)
            route_state = route.step(route_location)
        rows.append({
            'run_id': meta['run_id'], 'session_id': meta['session_id'], 'stream_id': 'd435i-rgbd',
            'sample_id': frame_id, 'sequence': meta['sequence'],
            'rgb_frame_number': nav_frame.rgb_frame_id, 'depth_frame_number': nav_frame.depth_frame_id,
            'capture_timestamp_ms': timestamps['depth_ms'], 'capture_time_domain': timestamps['depth_clock'],
            'sensor_validity': meta['validity'], 'calibration_version': meta['calibration']['version'],
            'pose_reference_epoch': pose['reference_epoch'], 'pose_tracking': pose['tracking'],
            'pose_reason': pose['reason'], 'camera_position_anchor_m': position,
            'pose_valid_until_capture_ms': pose['valid_until_ms'],
            'pose_evidence_valid_after_frame': clock.valid('pose'),
            'pose_result': pose,
            'space_transform_required': 'T_ground_depth = T_ground_anchor × T_anchor_rgb × T_rgb_depth；三者须有同批次且经核验的来源',
            'body_forward_anchor': None, 'task_forward_anchor': None,
            'saved_route_location': route_location,
            'saved_route_navigation': route_state,
            'space_status': 'unknown',
            'space_reason': '空间源码已核当轮内参；无已核地面安装变换与人体档案，不能调用完整通行判定',
            'guidance_action': None,
        })
        if limit and len(rows) >= limit:
            break
    guidance_probe = None
    if rows:
        # 测试指令显式标为合成；真实批次缺空间结果，核实控制器拒绝缺依赖。
        last = rows[-1]
        now = int(last['capture_timestamp_ms'])
        controller = GuidanceControl(instance_id='integration-replay', fixture_mode=True)
        responses = controller.handle({'type': 'guidance.connection', 'timestamp_mono_ms': now,
                                       'data': {'connected': False}})
        guidance_probe = {'control_source': None, 'space_source': None,
                          'source_capture_context': source.session_id,
                          'space_result': None,
                          'missing_dependencies': ['verified_camera_to_ground', 'body_profile', 'body_heading'],
                          'guidance_status': next(x['data'] for x in responses if x['type'] == 'guidance.status'),
                          'guidance_event_count': sum(x['type'] == 'guidance.event' for x in responses)}
    events = []
    if clock:
        clock.disconnect()
        tracker.reset()
        events.append({'type': 'source.eof', 'capture_timestamp_ms': rows[-1]['capture_timestamp_ms'],
                       'capture_time_domain': clock.time_domain, 'source_session': source.session_id,
                       'pose_tracking': 'lost', 'pose_reason': 'stream_eof',
                       'reference_epoch': tracker.epoch, 'pose_evidence_valid': clock.valid('pose'),
                       'route_state': 'revoked', 'space_state': 'revoked',
                       'guidance_state': 'no_active_event', 'output_cancel_count': 0})
    if source_sha256 != {name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for name, path in source_files.items()}:
        raise RuntimeError('回放期间源码或采集 manifest 变化，请重跑')
    return {'schema': 'integration-real-replay.v1', 'evidence': 'real_recorded_rgbd',
            'source_capture': str(Path(folder).resolve()), 'source_session': source.session_id,
            'frame_count': len(rows), 'display_playback_status': 'not_connected',
            'guidance_probe': guidance_probe,
            'events': events,
            'source_sha256': source_sha256,
            'frames': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--route-package', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.capture, args.limit, args.route_package)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    counts = {}
    for row in result['frames']:
        counts[row['pose_tracking']] = counts.get(row['pose_tracking'], 0) + 1
    print(f"真实回放 {result['frame_count']} 帧；顺序位姿 {counts}；空间保持未知")


if __name__ == '__main__':
    main()

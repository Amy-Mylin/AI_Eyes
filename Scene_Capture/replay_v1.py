"""只读真实记录回放与导出；不会打开采集设备。"""
import argparse
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import cv2
import numpy as np
from surface_v1 import SurfaceV1

BASE = Path(__file__).resolve().parent
DYNAMIC = BASE / 'captures/20261109_213545_dynamic'
MOVING = BASE / 'captures/20261109_165408'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return {'path': str(path.relative_to(BASE)).replace('\\', '/'), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def cdr_string(blob):
    if len(blob) < 9 or blob[:4] != b'\x00\x01\x00\x00':
        raise ValueError('DB3 字符串 CDR 封装异常')
    length = struct.unpack_from('<I', blob, 4)[0]
    if 8 + length != len(blob) or blob[-1:] != b'\x00':
        raise ValueError('DB3 字符串长度或终止符异常')
    return blob[8:-1].decode('utf8')


def properties(value):
    return dict(part.split('=', 1) for part in value.split(';') if '=' in part)


def db3_camera_info(path):
    """只读解析录包内字符串标定，不解帧、不访问相机。"""
    conn = sqlite3.connect('file:' + path.as_posix() + '?mode=ro', uri=True)
    try:
        found = {}
        for tid, topic in conn.execute("select id,name from topics where name like '%/camera_info'"):
            if not topic.endswith(('Depth_0/camera_info', 'Color_0/camera_info')):
                continue
            row = conn.execute('select data from messages where topic_id=? order by id limit 1', (tid,)).fetchone()
            if row is None:
                continue
            values = properties(cdr_string(row[0]))
            found['depth' if 'Depth_0' in topic else 'color'] = {
                'topic': topic, 'message_type': 'std_msgs/msg/String', 'source_db3': str(path.relative_to(BASE)).replace('\\', '/'),
                'value': {'width': int(values['width']), 'height': int(values['height']),
                          'fx': float(values['fx']), 'fy': float(values['fy']),
                          'ppx': float(values['ppx']), 'ppy': float(values['ppy']),
                          'model': values['model'], 'coeffs': [float(v) for v in values['coeffs'].split(',')]}}
        return found
    finally:
        conn.close()


def db3_stream_metadata(path):
    """只读时间与 ref_0 文本；保留 topic 原方向，不推断变换矩阵顺序。"""
    conn = sqlite3.connect('file:' + path.as_posix() + '?mode=ro', uri=True)
    try:
        topics = {name: tid for tid, name in conn.execute('select id,name from topics')}
        result = {'tf_ref_0': {}, 'frame_metadata': {}}
        for stream, prefix in {'depth': '/device_0/sensor_0/Depth_0',
                               'color': '/device_0/sensor_1/Color_0'}.items():
            tf_topic = prefix + '/tf/ref_0'
            blob = conn.execute('select data from messages where topic_id=? order by id limit 1',
                                (topics[tf_topic],)).fetchone()[0]
            vals = properties(cdr_string(blob))
            result['tf_ref_0'][stream] = {
                'topic': tf_topic, 'source_db3': str(path.relative_to(BASE)).replace('\\', '/'),
                'rotation_flat': [float(x) for x in vals['rotation'].split(',')],
                'translation': [float(x) for x in vals['translation'].split(',')],
                'direction_note': 'stream/ref_0 topic; matrix order and depth-to-color direction not asserted'}
            metadata_topic = prefix + '/image/metadata'
            result['frame_metadata'][stream] = []
            for (blob,) in conn.execute('select data from messages where topic_id=? order by id',
                                        (topics[metadata_topic],)):
                vals = properties(cdr_string(blob))
                result['frame_metadata'][stream].append({
                    'frame_id': int(vals['Frame number']), 'timestamp_ms': float(vals['timestamp']),
                    'timestamp_domain': vals['timestamp_domain'],
                    'system_time_ms': float(vals['system_time']), 'topic': metadata_topic})
        return result
    finally:
        conn.close()


def match_timestamp(entries, timestamp_ms, frame_id=None):
    candidates = (e for e in entries if frame_id is None or e['frame_id'] == frame_id)
    chosen = min(candidates, key=lambda e: abs(e['timestamp_ms'] - timestamp_ms), default=None)
    return chosen if chosen and abs(chosen['timestamp_ms'] - timestamp_ms) < .02 else None


def moving_check(out):
    meta = json.loads((MOVING / 'capture.json').read_text(encoding='utf8'))
    cameras = json.loads((MOVING / 'reconstruction/cameras.json').read_text(encoding='utf8'))
    f = SurfaceV1((480, 640))
    orb = cv2.ORB_create(nfeatures=1500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    reference = None
    motion_checks = []
    valid_input = 0
    for s in meta['samples']:
        depth = cv2.imread(str(MOVING / 'depth' / (s['id'] + '.png')), cv2.IMREAD_UNCHANGED)
        color = cv2.imread(str(MOVING / 'rgb' / (s['id'] + '.png')))
        if depth is None or color is None:
            raise FileNotFoundError('165408 原始抽样 RGB-D 缺失：' + s['id'])
        valid_input += int(((depth > 150) & (depth < 6000)).sum())
        kp, des = orb.detectAndCompute(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), None)
        if reference is None:
            reference = (kp, des)
            motion_px, inliers, good_count = 0.0, 0, 0
        else:
            motion_px, inliers, good_count = None, 0, 0
            if des is not None and reference[1] is not None:
                pairs = matcher.knnMatch(reference[1], des, k=2)
                good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .7 * b.distance]
                good_count = len(good)
                if good_count >= 4:
                    src = np.float32([reference[0][m.queryIdx].pt for m in good])
                    dst = np.float32([kp[m.trainIdx].pt for m in good])
                    affine, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2)
                    if affine is not None:
                        inliers = int(mask.sum())
                        corners = np.float32([[0,0],[640,0],[0,480],[640,480],[320,240]])
                        motion_px = float(np.max(np.linalg.norm(corners @ affine[:, :2].T + affine[:, 2] - corners, axis=1)))
        motion_checks.append({'sample': s['id'], 'reference': meta['samples'][0]['id'],
                              'motion_px': motion_px, 'inliers': inliers, 'good_matches': good_count,
                              'fixed_reference_pass': motion_px is not None and inliers >= 30 and motion_px < 2})
        rejected = f.update(depth.astype(np.float32) * meta['depth_scale_m'], color,
                            frame_id=s['depth_frame'], timestamp_s=s['depth_timestamp_ms'] / 1000,
                            pose_valid=False, reason='COLMAP_offline_pose_unverified_scale_no_fixed_reference')
        assert not rejected.current.any() and not f.surface.any()
    record = {
        'capture_id': '20261109_165408', 'source_capture': 'captures/20261109_165408/capture.json',
        'raw_db3': 'captures/20261109_165408/source.db3',
        'raw_db3_bytes': (MOVING / 'source.db3').stat().st_size,
        'source_hashes': [digest(MOVING / 'capture.json'), digest(MOVING / 'source.db3')],
        'rgbd_sample_count': len(meta['samples']), 'duration_s': meta['elapsed_s'],
        'raw_depth_intrinsics': meta['depth'], 'color_intrinsics': meta['color'],
        'depth_to_color': meta['depth_to_color'], 'depth_scale_m': meta['depth_scale_m'],
        'db3_camera_info': db3_camera_info(MOVING / 'source.db3'),
        'db3_tf_ref_0': db3_stream_metadata(MOVING / 'source.db3')['tf_ref_0'],
        'samples': [dict(s, capture_id='20261109_165408',
                         frame_id=s['depth_frame'], color_frame_id=s['rgb_frame'],
                         original_depth_timestamp_ms=s['depth_timestamp_ms'],
                         original_rgb_timestamp_ms=s['rgb_timestamp_ms'],
                         rgb_path=f"captures/20261109_165408/rgb/{s['id']}.png",
                         depth_path=f"captures/20261109_165408/depth/{s['id']}.png",
                         depth_coordinate_frame='raw_depth_optical', metric_pose_available=False,
                         live_ttl_s=None,
                         raw_timestamp_domain={'depth': s.get('depth_clock'), 'rgb': s.get('rgb_clock')},
                         calibration_provenance='capture.json', epoch=None, state='FROZEN',
                         reason='camera_moving_no_verified_metric_pose', evidence_type='no_accepted_surface',
                         expiry='historical_offline_capture_only') for s in meta['samples']],
        'colmap': {'source': 'captures/20261109_165408/reconstruction/cameras.json',
                   'registered_views': len(cameras['views']), 'pose_origin': 'offline_COLMAP',
                   'metric_scale_verified': False, 'realtime_pose': False},
        'fixed_reference_check': {'status': 'FROZEN', 'reason': rejected.reason,
                                  'rejected_real_samples': len(meta['samples']),
                                  'valid_input_depth_pixels': valid_input,
                                  'accepted_current_surfaces': int(rejected.current.sum())},
        'orb_fixed_reference_checks': motion_checks,
        'orb_scope': '2D fixed first-frame affine check only; cannot establish metric 3D pose or recover moving camera trajectory',
        'db3_index_policy': 'original read-only; this export does not decode DB3',
    }
    write_json(out / 'moving_165408.json', record)
    return record


def save_view(out, key, image, depth, before, after, model, newly_cleared):
    # 三态各自颜色；清空证据独立显示，不以淡化历史点表示清空。
    h, w = model.shape
    before_rgb = np.zeros((h, w, 3), np.uint8)
    before_rgb[before['current']] = (70, 200, 70)
    before_rgb[before['unknown']] = (50, 160, 255)
    after_rgb = np.zeros((h, w, 3), np.uint8)
    after_rgb[after['current']] = (70, 200, 70)
    after_rgb[after['unknown']] = (50, 160, 255)
    current_layer = np.zeros((h, w, 4), np.uint8)
    current_layer[after['current']] = (70, 200, 70, 255)
    unknown_layer = np.zeros((h, w, 4), np.uint8)
    unknown_layer[after['unknown']] = (50, 160, 255, 255)
    cleared_rgb = np.zeros((h, w, 3), np.uint8)
    cleared_rgb[newly_cleared] = (0, 0, 255)
    z = np.clip(depth / 4 * 255, 0, 255).astype(np.uint8)
    depth_rgb = cv2.applyColorMap(z, cv2.COLORMAP_TURBO)
    depth_rgb[depth <= 0] = 0
    cv2.imwrite(str(out / f'{key}_rgb.jpg'), image)
    for suffix, array in [('depth', depth_rgb), ('before', before_rgb), ('after', after_rgb), ('cleared', cleared_rgb)]:
        cv2.imwrite(str(out / f'{key}_{suffix}.png'), cv2.resize(array, (640, 480), interpolation=cv2.INTER_NEAREST))
    for suffix, array in [('current', current_layer), ('unknown', unknown_layer)]:
        cv2.imwrite(str(out / f'{key}_{suffix}.png'), cv2.resize(array, (640, 480), interpolation=cv2.INTER_NEAREST))
    np.savez_compressed(out / f'{key}.npz', surface_depth_m=model.surface,
                        current=after['current'], historical_unknown=after['unknown'],
                        cleared_interval=model.cleared, newly_cleared_interval=newly_cleared,
                        current_clear_start_m=model.current_clear_start_m,
                        current_clear_end_m=model.current_clear_end_m,
                        clear_old_depth_m=model.old_depth,
                        clear_new_depth_m=model.new_depth, color_bgr=model.color)


def replay(out):
    result = json.loads((DYNAMIC / 'result.json').read_text(encoding='utf8'))
    db3_metadata = db3_stream_metadata(DYNAMIC / 'source.db3')
    rows = {r['version']: r for r in result['frames']}
    sample_paths = sorted((DYNAMIC / 'samples').glob('*.npz'))
    if len(sample_paths) < 3 or not (DYNAMIC / 'source.db3').exists():
        raise FileNotFoundError('缺少 213545 原始 samples 或 source.db3；请保留源记录原路径')
    events = sorted((e for e in result['display'] if e.get('event') in
                    ('user_reset_reference', 'user_started_movement_steps')),
                    key=lambda e: e['server_received'])
    event_index = 0
    model = SurfaceV1((240, 320))
    epoch_phase = 'PREVIEW'
    old_gap = None
    frames = []
    clear_events = []
    view_candidates = []
    for path in sample_paths:
        version = int(path.stem[1:])
        row = rows[version]
        depth_meta = match_timestamp(db3_metadata['frame_metadata']['depth'], row['depth_timestamp_ms'], row['frame'])
        color_meta = match_timestamp(db3_metadata['frame_metadata']['color'], row['rgb_timestamp_ms'])
        if depth_meta is None or color_meta is None:
            raise ValueError(f'{path.name} 未匹配到 DB3 原帧元数据')
        reset_here = False
        while event_index < len(events) and events[event_index]['server_received'] <= row['capture_epoch']:
            event = events[event_index]
            if event['event'] == 'user_reset_reference':
                model.reset()
                epoch_phase = 'PREVIEW'
                reset_here = True
            else:
                model.reset()
                epoch_phase = 'LIVE'
                reset_here = True
            event_index += 1
        data = np.load(path)
        depth = data['depth'][::2, ::2].astype(np.float32) * result['depth_scale']
        image_path = path.with_suffix('.jpg')
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        color = image[::2, ::2]
        before_current = data['current'].astype(bool)
        before_map = data['map_depth']
        before = {'current': before_current, 'unknown': (before_map > 0) & ~before_current}
        status = row['status']
        if status == 'LIVE' and epoch_phase == 'LIVE':
            if old_gap in ('PREVIEW', 'WARMUP', None):
                model.reset(advance_epoch=False)
            update = model.update(depth, color, frame_id=row['frame'], timestamp_s=row['capture_epoch'],
                                  raw_timestamp_ms=row['depth_timestamp_ms'],
                                  source=f'captures/20261109_213545_dynamic/samples/{path.name}')
        elif status == 'FROZEN':
            update = model.freeze('fixed_reference_motion_or_inliers_failed')
        else:
            # 预览按原采集规则仅看当前帧，不能把摆位阶段累计为地图。
            model.reset(advance_epoch=False)
            update = model.update(depth, color, frame_id=row['frame'], timestamp_s=row['capture_epoch'],
                                  raw_timestamp_ms=row['depth_timestamp_ms'],
                                  reason='preview_single_frame') if status == 'PREVIEW' else model.freeze('warmup_no_reference')
        after = {'current': update.current, 'unknown': update.historical_unknown}
        for event in update.clear_events:
            event.update(capture_id='20261109_213545_dynamic', sample=path.name,
                         original_depth_timestamp_ms=row['depth_timestamp_ms'],
                         original_rgb_timestamp_ms=row['rgb_timestamp_ms'],
                         original_timestamp_domain=depth_meta['timestamp_domain'])
        clear_events.extend(update.clear_events)
        rec = {'capture_id': '20261109_213545_dynamic', 'sample': path.name,
               'rgb_path': f'captures/20261109_213545_dynamic/samples/{path.stem}.jpg',
               'depth_path': f'captures/20261109_213545_dynamic/samples/{path.name}',
               'depth_array_key': 'depth',
               'depth_coordinate_frame': 'color_aligned_depth_not_raw_depth_optical',
               'metric_pose_available': False, 'live_ttl_s': None,
               'frame_id': row['frame'], 'version': version,
               'color_frame_id': color_meta['frame_id'],
               'original_depth_timestamp_ms': row['depth_timestamp_ms'],
               'original_rgb_timestamp_ms': row['rgb_timestamp_ms'],
               'original_timestamp_domain': {'depth': depth_meta['timestamp_domain'],
                                             'rgb': color_meta['timestamp_domain']},
               'db3_metadata_provenance': {'depth': depth_meta['topic'], 'rgb': color_meta['topic']},
               'wall_timestamp_s': row['capture_epoch'],
               'calibration_provenance': 'result.json color intrinsics/depth_scale; DB3 camera_info; depth aligned to color',
               'epoch': model.epoch, 'state': status, 'reason': update.reason,
               'evidence_type': 'repeated_farther_valid_depth' if update.clear_events else
                                ('valid_depth_fixed_reference' if update.current.any() else 'none'),
               'expiry': 'historical_offline_replay_not_live',
               'before_current': int(before_current.sum()), 'before_unknown': int(before['unknown'].sum()),
               'after_current': int(update.current.sum()), 'after_unknown': int(update.historical_unknown.sum()),
               'newly_cleared': len(update.clear_events), 'cleared_cumulative': int(model.cleared.sum()),
               'pose_motion_px': row['motion_px'], 'pose_inliers': row['inliers'],
               'reset_boundary': reset_here}
        frames.append(rec)
        if (status == 'FROZEN' and old_gap != 'FROZEN') or reset_here or len(update.clear_events) > 20:
            view_candidates.append(rec)
        old_gap = status
    with (out / 'frames.jsonl').open('w', encoding='utf8') as f:
        for r in frames:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    # 稀疏数组保留每个像素的旧/新深度与原帧时间；JSONL按帧索引避免重复字段膨胀。
    np.savez_compressed(out / 'clear_events.npz',
        x=np.array([e['x'] for e in clear_events], np.uint16),
        y=np.array([e['y'] for e in clear_events], np.uint16),
        old_depth_m=np.array([e['old_depth_m'] for e in clear_events], np.float32),
        new_depth_m=np.array([e['new_depth_m'] for e in clear_events], np.float32),
        cleared_z_start_m=np.array([e['cleared_z_start_m'] for e in clear_events], np.float32),
        cleared_z_end_m=np.array([e['cleared_z_end_m'] for e in clear_events], np.float32),
        old_frame_id=np.array([e['old_frame_id'] or -1 for e in clear_events], np.int32),
        old_wall_timestamp_s=np.array([e['old_wall_timestamp_s'] for e in clear_events], np.float64),
        old_raw_depth_timestamp_ms=np.array([e['old_raw_depth_timestamp_ms'] for e in clear_events], np.float64),
        confirm_frame_id=np.array([e['confirm_frame_id'] for e in clear_events], np.int32),
        confirm_timestamp_s=np.array([e['confirm_timestamp_s'] for e in clear_events], np.float64),
        confirm_raw_depth_timestamp_ms=np.array([e['confirm_raw_depth_timestamp_ms'] for e in clear_events], np.float64),
        proof_frame_ids=np.array([e['proof_frame_ids'] for e in clear_events], np.int32),
        proof_raw_depth_timestamps_ms=np.array([e['proof_raw_depth_timestamps_ms'] for e in clear_events], np.float64),
        proof_raw_depth_m=np.array([e['proof_raw_depth_m'] for e in clear_events], np.float32),
        epoch=np.array([e['epoch'] for e in clear_events], np.uint16))
    pos = 0
    with (out / 'clear_events.jsonl').open('w', encoding='utf8') as f:
        for r in frames:
            n = r['newly_cleared']
            if n:
                f.write(json.dumps({'capture_id': r['capture_id'], 'sample': r['sample'],
                    'epoch': r['epoch'], 'state': r['state'], 'evidence_type': 'repeated_farther_valid_depth',
                    'array': 'clear_events.npz', 'offset': pos, 'count': n,
                    'original_timestamp_domain': r['original_timestamp_domain'],
                    'expiry': 'historical_offline_replay_not_live'}, ensure_ascii=False) + '\n')
            pos += n
    # 候选按不同事件选图，展示数据来自同一回放，不额外复制原始大包。
    picks = []
    for state in ('PREVIEW', 'LIVE', 'FROZEN'):
        item = next((v for v in view_candidates if v['state'] == state), None)
        if item is not None:
            picks.append(item)
    picks += sorted((v for v in view_candidates if v['newly_cleared'] > 20),
                    key=lambda v: v['newly_cleared'], reverse=True)[:3]
    picks += [v for v in view_candidates if v['reset_boundary']][:2]
    unique = {v['sample']: v for v in picks}
    views = []
    # 重放选中帧所对应的快照，避免将末帧模型错配早期原图。
    selected = set(unique)
    model = SurfaceV1((240, 320)); event_index = 0; epoch_phase = 'PREVIEW'; previous_status = None
    for path in sample_paths:
        version = int(path.stem[1:]); row = rows[version]
        while event_index < len(events) and events[event_index]['server_received'] <= row['capture_epoch']:
            if events[event_index]['event'] == 'user_reset_reference':
                model.reset(); epoch_phase = 'PREVIEW'
            else:
                model.reset(); epoch_phase = 'LIVE'
            event_index += 1
        data = np.load(path); depth = data['depth'][::2, ::2].astype(np.float32) * result['depth_scale']
        image = cv2.imread(str(path.with_suffix('.jpg')))
        before = {'current': data['current'].astype(bool), 'unknown': (data['map_depth'] > 0) & ~data['current']}
        status = row['status']
        if status == 'LIVE' and epoch_phase == 'LIVE':
            if previous_status in ('PREVIEW', 'WARMUP', None):
                model.reset(advance_epoch=False)
            update = model.update(depth, image[::2, ::2], frame_id=row['frame'], timestamp_s=row['capture_epoch'],
                                  raw_timestamp_ms=row['depth_timestamp_ms'])
        elif status == 'FROZEN': update = model.freeze()
        else:
            model.reset(advance_epoch=False)
            update = model.update(depth, image[::2, ::2], frame_id=row['frame'], timestamp_s=row['capture_epoch'],
                                  raw_timestamp_ms=row['depth_timestamp_ms']) if status == 'PREVIEW' else model.freeze()
        if path.name in selected:
            key = path.stem
            newmask = np.zeros(model.shape, bool)
            for e in update.clear_events:
                newmask[e['y'], e['x']] = True
            save_view(out, key, image, depth, before,
                      {'current': update.current, 'unknown': update.historical_unknown}, model, newmask)
            views.append(next(r for r in frames if r['sample'] == path.name))
        previous_status = status
    manifest = {'schema_version': 1, 'implementation_version': 'scene-surface-v1.0',
                'implementation_files': [digest(BASE / name) for name in
                    ('surface_v1.py','replay_v1.py','interface_v1.py','bootstrap-v1.ps1','requirements-v1.txt')],
                'dependencies_locked': (BASE / 'requirements-v1.txt').read_text(encoding='utf8').splitlines(),
                'capture_id': '20261109_213545_dynamic',
                'depth_coordinate_frame': 'color_aligned_depth_not_raw_depth_optical',
                'array_shape_yx': [240, 320], 'pixel_stride_xy': [2, 2], 'sampling_origin_xy': [0, 0],
                'sample_to_original_pixel': 'original_x=2*x; original_y=2*y',
                'optical_axes': 'x right, y down, z forward',
                'effective_intrinsics': {k: result['intrinsics'][k] / 2 for k in ('fx','fy','ppx','ppy')},
                'clear_interval_semantics': 'axial z meters on sampled color ray, [old+margin,new-margin]; excludes both surfaces, not Euclidean clearance or navigable free space',
                'clear_margin_m': '0.04 + 0.01 * old_depth_m^2 on both sides',
                'current_clear_policy': 'start=old+margin; end=min(current raw depth,current filtered depth,confirmed new depth)-margin; zero/invalid depth or frozen clears current interval but not event ledger',
                'raw_timestamp_policy': 'provided raw timestamp must be finite and strictly increasing; missing raw timestamps may show current depth but cannot cast farther-clearance votes',
                'color_intrinsics': result['intrinsics'], 'depth_scale_m': result['depth_scale'],
                'db3_camera_info': db3_camera_info(DYNAMIC / 'source.db3'),
                'db3_tf_ref_0': db3_metadata['tf_ref_0'],
                'metadata_match': 'depth by frame id and <0.02ms timestamp; color by <0.02ms timestamp',
                'unverified_calibration': ['tf_ref_0_matrix_order_and_depth_to_color_direction'],
                'raw_db3': 'captures/20261109_213545_dynamic/source.db3',
                'raw_db3_bytes': (DYNAMIC / 'source.db3').stat().st_size,
                'source_files': [digest(DYNAMIC / 'result.json'), digest(DYNAMIC / 'source.db3')] +
                                [digest(DYNAMIC / 'samples' / s) for s in selected] +
                                [digest((DYNAMIC / 'samples' / s).with_suffix('.jpg')) for s in selected],
                'sample_count': len(sample_paths), 'export_frames': len(frames),
                'clear_events': len(clear_events), 'views': views,
                'db3_index_policy': 'original read-only; this export does not decode DB3',
                'scope': 'fixed-reference historical replay only; no online Gaussian or navigation clearance'}
    write_json(out / 'manifest.json', manifest)
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>局部表面回放 v1</title>
<style>body{background:#121b25;color:#e9f1f8;font:16px system-ui;margin:24px;max-width:1320px}a{color:#92d9ff}select,button{font:inherit} .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.card{background:#203041;padding:12px;border-radius:8px}.card img{width:100%;display:block;image-rendering:pixelated}.stack{position:relative;background:#111}.stack img+img{position:absolute;inset:0} .note{color:#b9cada}code{color:#b9e9a8}</style>
<h1>可追溯局部场景更新 v1</h1><p>固定参考真实记录离线回放。绿色：当前有效深度表面；橙色：历史但本帧未知；红色：旧深度至新有效更远表面的确认清空区间。红色不代表整条射线可走。预览不累计，冻结不接受新表面，重置后进入新 epoch。</p>
<p><label>样本 <select id="pick"></select></label> <label><input type="checkbox" id="unknown" checked>显示历史未知</label></p><p id="info"></p>
<div class="grid"><div class="card">原始彩色帧<img id="rgb"></div><div class="card">对齐彩色的深度<img id="depth"></div><div class="card">修复前（原程序记录）<img id="before"></div><div class="card">修复后（绿当前、橙历史未知）<div class="stack"><img id="current"><img id="unknownimg"></div></div><div class="card">本帧新增的确认清空证据（红）<img id="cleared"></div></div>
<p class="note">单个采样约0.3秒，确认次数按采样真实时间算。深度空洞、遮挡及位姿失效均不能确认清空；这里仍可能有深度噪声和局部错位，不能据此判断可通行。原始内参、ref_0 变换文本和 System Time 时间域已从 DB3 元数据恢复；变换矩阵顺序与 depth 到 color 方向尚未独立核对。</p>
<p><a href="../../captures/20261109_165408/comparison/查看结果.html">已有点云/高斯模型对照</a> · <a href="../../captures/20261109_165408/gpu_check/结果说明.md">已有 GPU 显示性能记录</a> · <a href="manifest.json">来源与标定</a> · <a href="frames.jsonl">逐帧接口</a> · <a href="clear_events.jsonl">清空索引</a> · <a href="moving_165408.json">移动相机拒绝证据</a></p>
<p>高斯是采集后离线训练的外观模型，未支持在线场景更新。当前回放和模型展示均不属于盒端运行或导航通行验收。</p>
<script>const views=__VIEWS__;let s=document.getElementById('pick');for(const v of views){let o=document.createElement('option');o.value=v.sample.slice(0,-4);o.textContent=`${v.sample} · ${v.state} · epoch ${v.epoch} · 清空 ${v.newly_cleared}`;s.append(o)}function draw(){let v=views.find(x=>x.sample===s.value+'.npz');if(!v)return;for(let id of ['rgb','depth','before','current','unknownimg','cleared'])document.getElementById(id).src=s.value+'_'+(id==='unknownimg'?'unknown':id)+(id==='rgb'?'.jpg':'.png');document.getElementById('unknownimg').style.display=document.getElementById('unknown').checked?'':'none';document.getElementById('info').textContent=`状态 ${v.state}；epoch ${v.epoch}；原深度帧 ${v.frame_id}；彩色帧 ${v.color_frame_id}；本轮新增清空 ${v.newly_cleared} 像素；当前 ${v.after_current}，未知 ${v.after_unknown}；原始时间戳 ${v.original_depth_timestamp_ms} ms（${v.original_timestamp_domain.depth}）`;}s.onchange=draw;document.getElementById('unknown').onchange=draw;draw();</script></html>'''
    (out / '查看结果.html').write_text(html.replace('__VIEWS__', json.dumps(views, ensure_ascii=False)), encoding='utf8')
    return manifest, frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=BASE / 'evidence/surface_v1')
    a = p.parse_args()
    required = [DYNAMIC / 'result.json', DYNAMIC / 'source.db3', MOVING / 'capture.json',
                MOVING / 'source.db3', MOVING / 'reconstruction/cameras.json']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('离线重放需要原始大包；演示包只提供预导出查看。缺少：' + ', '.join(missing))
    a.out.mkdir(parents=True, exist_ok=True)
    moving = moving_check(a.out)
    manifest, frames = replay(a.out)
    write_json(a.out / 'summary.json', {'dynamic_samples': len(frames),
        'state_counts': {s: sum(r['state'] == s for r in frames) for s in ('WARMUP','PREVIEW','LIVE','FROZEN')},
        'reset_boundaries': sum(r['reset_boundary'] for r in frames),
        'clear_events': manifest['clear_events'],
        'frames_with_current': sum(r['after_current'] > 0 for r in frames),
        'frames_with_unknown': sum(r['after_unknown'] > 0 for r in frames),
        'frozen_no_current': all(r['after_current'] == 0 for r in frames if r['state'] == 'FROZEN'),
        'moving_rejected': moving['fixed_reference_check']})
    print(json.dumps(json.loads((a.out / 'summary.json').read_text(encoding='utf8')), ensure_ascii=False))


if __name__ == '__main__': main()

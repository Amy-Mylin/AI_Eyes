"""当前新位姿进入旧有效地图的未知前缘：只产停步事实，不给通行许可。"""

import math

import numpy as np

from engine import SpatialEngine


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _current_foot(snapshot, frame, pose):
    rgb = np.asarray(pose['T_anchor_camera'], dtype=float)
    extrinsic = np.asarray(frame.calibration['depth_to_color_matrix'], dtype=float)
    origin = np.asarray(snapshot['origin_anchor_m'], dtype=float)
    up = np.asarray(snapshot['ground_up_anchor'], dtype=float)
    forward = np.asarray(snapshot['task_forward_anchor'], dtype=float)
    left = np.cross(up, forward)
    depth = rgb @ extrinsic
    position = depth[:3, 3]
    foot = position - up * float(np.dot(position-origin, up))
    offset = foot-origin
    return (float(np.dot(offset, left)), float(np.dot(offset, forward))), (
        np.stack((left, up, forward)) @ depth[:3, :3],
        np.stack((left, up, forward)) @ (position-origin))


def check(snapshot, frame, pose, *, epoch, boot_id, capture_seq, observed_ns, now_ns,
          pose_valid_until_ns, history):
    """同锚旧格守原截止，本帧原像素查强弱/低地；事实不复写旧格时间。"""
    if (not isinstance(snapshot, dict) or pose.get('tracking') != 'tracking' or
            snapshot.get('session_id') != frame.session_id or
            snapshot.get('source_epoch') != epoch or
            snapshot.get('reference_epoch') != pose.get('reference_epoch') or
            snapshot.get('boot_id') != boot_id or
            snapshot.get('device_serial') != frame.calibration.get('device_serial') or
            snapshot.get('depth_intrinsics_sha256') !=
                frame.calibration.get('depth_intrinsics_sha256') or
            snapshot.get('color_intrinsics_sha256') !=
                frame.calibration.get('color_intrinsics_sha256') or
            snapshot.get('depth_scale_m') != frame.calibration.get('depth_scale_m') or
            snapshot.get('depth_to_color_matrix') !=
                frame.calibration.get('depth_to_color_matrix') or
            snapshot.get('observed_ns', observed_ns+1) > observed_ns or
            type(capture_seq) is not int or capture_seq < 0 or
            frame.frame_id != f'{frame.session_id}:epoch{epoch}:{capture_seq}' or
            pose.get('frame_id') != frame.frame_id or
            pose.get('session_id') != frame.session_id or
            pose.get('stream_id') != frame.stream_id or
            pose.get('source_epoch') != epoch or
            pose.get('depth_frame_id') != frame.depth_frame_id or
            pose.get('rgb_frame_id') != frame.rgb_frame_id or
            pose.get('clock') != frame.clock or
            not observed_ns <= now_ns < observed_ns + 500_000_000 or
            not now_ns < pose_valid_until_ns or
            now_ns / 1e9 >= snapshot.get('scene_valid_until_s', 0) or
            not _finite(snapshot.get('body_radius_m')) or
            not _finite(snapshot.get('body_center_uncertainty_m')) or
            not _finite(snapshot.get('ground_contradiction_bound_m'))):
        return None
    try:
        start, transform = _current_foot(snapshot, frame, pose)
        grid = snapshot['map_scope']
        engine = SpatialEngine()
        rows, cols = engine.grid_shape({'map_scope': grid})
        geometry = np.full((rows, cols), '已观测', dtype='<U3')
        states = np.full((rows, cols), '未知', dtype='<U3')
        source_expiry = np.full((rows, cols), math.inf)
        for row, col, state, expiry, source in snapshot['cells']:
            if (0 <= row < rows and 0 <= col < cols and
                    state in ('已观测', '受阻') and _finite(expiry) and
                    now_ns / 1e9 < expiry and source):
                states[row, col] = state
                source_expiry[row, col] = expiry
        radius = snapshot['body_radius_m']
        current = set()
        current_status, _ = engine.sweep(start, start, geometry, grid,
                                         radius, radius, current)
        if current_status != '已观测':
            return None
        budget = .5
        unknown = None
        swept = None
        for distance in np.arange(grid['cell_m'], budget + grid['cell_m']*.5,
                                  grid['cell_m']):
            target = (start[0], start[1] + float(distance))
            visited = set()
            status, _ = engine.sweep(start, target, geometry, grid,
                                     radius, radius, visited)
            if status != '已观测':
                unknown, swept = float(distance-grid['cell_m']), visited or current
                break
            entering = visited-current
            if any(states[key] == '未知' for key in entering):
                unknown, swept = float(distance-grid['cell_m']), visited
                break
            swept = visited
        if swept is None:
            return None
        uncertainty = snapshot['body_center_uncertainty_m']
        forward = np.asarray(snapshot['task_forward_anchor'], dtype=float)
        current_depth = (np.asarray(pose['T_anchor_camera'], dtype=float) @
            np.asarray(frame.calibration['depth_to_color_matrix'], dtype=float))[:3, 3]
        recent = [(stamp, point) for stamp, point in history
                  if 0 <= observed_ns-stamp <= 1_500_000_000]
        if (len(recent) < 3 or observed_ns-recent[0][0] < 300_000_000 or
                float(np.dot(current_depth-recent[0][1], forward)) <=
                    2*uncertainty+.08 or
                sum(float(np.dot(b[1]-a[1], forward)) > .02
                    for a,b in zip(recent,recent[1:])) < 2):
            return None
        raw = np.asarray(frame.depth)
        intr = frame.calibration['depth']
        scale = frame.calibration['depth_scale_m']
        valid = (raw > 0) & (raw < 65535)
        yy, xx = np.nonzero(valid)
        z = raw[valid].astype(float)*scale
        good = (z > .1) & (z < 8.)
        if int(np.count_nonzero(good)) < 1000:
            return None  # 当前零深或几乎无原回波既不续停，也不能解除旧风险。
        xx, yy, z = xx[good], yy[good], z[good]
        camera = np.stack(((xx-intr['cx'])*z/intr['fx'],
                           (yy-intr['cy'])*z/intr['fy'], z), axis=1)
        rotation, translation = transform
        points = camera @ rotation.T + translation
        row = np.floor((points[:, 2]-grid['z_min_m'])/grid['cell_m']).astype(int)
        col = np.floor((points[:, 0]-grid['x_min_m'])/grid['cell_m']).astype(int)
        new_cells = swept-current
        new_mask = np.zeros((rows, cols), dtype=bool)
        for key in new_cells:
            new_mask[key] = True
        in_grid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        hit = np.zeros(len(row), dtype=bool)
        hit[in_grid] = new_mask[row[in_grid], col[in_grid]]
        obstacle = hit & (points[:, 1] >= .06) & (points[:, 1] <= 1.9)
        low_points = points[:, 1] < -snapshot['ground_contradiction_bound_m']
        low = hit & low_points
        if np.any(low_points):
            camera_y = translation[1]
            if camera_y <= snapshot['ground_contradiction_bound_m']:
                return None
            factor = camera_y/(camera_y-points[low_points, 1])
            plane_x = translation[0] + factor*(points[low_points, 0]-translation[0])
            plane_z = translation[2] + factor*(points[low_points, 2]-translation[2])
            plane_row = np.floor((plane_z-grid['z_min_m'])/grid['cell_m']).astype(int)
            plane_col = np.floor((plane_x-grid['x_min_m'])/grid['cell_m']).astype(int)
            inside = ((plane_row >= 0) & (plane_row < rows) &
                      (plane_col >= 0) & (plane_col < cols))
            if np.any(new_mask[plane_row[inside], plane_col[inside]]):
                low = np.ones(1, dtype=bool)
        if unknown is None:
            if (np.any(obstacle) or np.any(low) or
                    any(states[key] != '已观测' for key in new_cells)):
                return {'status': 'current_conflict',
                        'observed_ns': observed_ns,
                        'source_frame_id': frame.frame_id}
            return {'status': 'frontier_clear',
                    'clear_basis': 'retained_map_and_current_pose',
                    'movementPermission': False,
                    'observed_ns': observed_ns,
                    'source_frame_id': frame.frame_id,
                    'map_source_frame_id': snapshot['source_frame_id']}
        # 当前强弱占用与低地仍是停步，绝不转作空闲或续旧地图。
        earliest = min((source_expiry[key] for key in swept
                        if states[key] == '已观测'), default=math.inf)
        deadline_ns = min(observed_ns+500_000_000, pose_valid_until_ns,
                          int(snapshot['scene_valid_until_s']*1e9),
                          int(earliest*1e9) if math.isfinite(earliest) else
                          observed_ns+500_000_000)
        if deadline_ns <= now_ns:
            return None
        return {'schema': 'unknown-frontier-fast.v1',
            'status': 'approaching_unknown', 'risk_kind': 'unknown_frontier',
            'session': frame.session_id, 'sourceEpoch': epoch,
            'sourceRef': f'{frame.session_id}:epoch{epoch}:{capture_seq}',
            'sourceFrameId': frame.frame_id, 'seq': capture_seq,
            'sdkDepthFrameNumber': frame.depth_frame_id,
            'observedNs': observed_ns, 'deadlineNs': deadline_ns,
            'positionSourceFrameId': pose['frame_id'],
            'mapSourceFrameId': snapshot['source_frame_id'],
            'distanceToNewUnknownM': unknown,
            'currentObstaclePixels': int(obstacle.sum()),
            'currentLowPixels': int(low.sum()),
            'movementPermission': False}
    except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError):
        return None

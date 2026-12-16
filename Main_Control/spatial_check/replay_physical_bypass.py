"""物理首回波合成Z16→原空间通道→自动障碍组件→左右四段候选，静音且不碰设备。"""

import argparse
import cProfile
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import pstats
import time

import numpy as np
from PIL import Image

from connected_bypass_candidate import ConnectedBypassCandidate
from test_connected_bypass_candidate import candidate_inputs, controlled_scene


HERE = Path(__file__).resolve().parent
OBSTACLE_FILE = (HERE / 'contract_candidate/observed_obstacle.py'
                 if (HERE / 'contract_candidate/observed_obstacle.py').is_file()
                 else HERE / 'observed_obstacle.py')
obstacle_spec = importlib.util.spec_from_file_location('candidate_observed_obstacle', OBSTACLE_FILE)
obstacle_module = importlib.util.module_from_spec(obstacle_spec)
obstacle_spec.loader.exec_module(obstacle_module)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(x, z, yaw=0., tilt=20., *, chair_x=0., exit_block=None,
           intr=None, scale=.001):
    """相机射线先撞地面、静止椅盒或远墙；输出原生光轴Z16。"""
    pitch, heading = np.deg2rad((tilt, yaw))
    c, s = math.cos(pitch), math.sin(pitch)
    level = np.array(((-1., 0., 0.), (0., -c, -s), (0., -s, c)))
    ch, sh = math.cos(heading), math.sin(heading)
    turn = np.array(((ch, 0., sh), (0., 1., 0.), (-sh, 0., ch)))
    rotation = turn @ level
    pixel_y, pixel_x = np.indices((480, 640))
    intr = intr or {'fx': 300., 'fy': 300., 'cx': 320., 'cy': 240.}
    rays = np.stack(((pixel_x - intr['cx']) / intr['fx'],
                     (pixel_y - intr['cy']) / intr['fy'],
                     np.ones((480, 640))), axis=2) @ rotation.T
    origin = np.array((x, 1.6, z))
    with np.errstate(divide='ignore', invalid='ignore'):
        floor_hit = np.where(rays[:, :, 1] < -1e-9, -origin[1] / rays[:, :, 1], np.inf)
        wall_hit = np.where(rays[:, :, 2] > 1e-9, (4.6 - z) / rays[:, :, 2], np.inf)
        first = np.minimum(floor_hit, wall_hit)
        boxes = [((chair_x - .26, 0., 1.35), (chair_x + .26, 1.05, 1.82))]
        if exit_block == 'left':
            boxes.append(((chair_x + .58, 0., 2.15), (chair_x + 1.4, 1.6, 2.5)))
        elif exit_block == 'right':
            boxes.append(((chair_x - 1.4, 0., 2.15), (chair_x - .58, 1.6, 2.5)))
        elif exit_block == 'both':
            boxes += [((chair_x + .58, 0., 2.15), (chair_x + 1.4, 1.6, 2.5)),
                      ((chair_x - 1.4, 0., 2.15), (chair_x - .58, 1.6, 2.5))]
        for lower, upper in boxes:
            enter_each = np.minimum((np.asarray(lower) - origin) / rays,
                                    (np.asarray(upper) - origin) / rays)
            exit_each = np.maximum((np.asarray(lower) - origin) / rays,
                                   (np.asarray(upper) - origin) / rays)
            entry = enter_each.max(axis=2)
            leave = exit_each.min(axis=2)
            first = np.minimum(first, np.where((leave >= entry) & (entry > 0), entry, np.inf))
    raw = np.where(np.isfinite(first) & (first >= .2) & (first < 8.),
                   np.round(first / scale), 0).astype(np.uint16)
    pose = np.eye(4)
    pose[:3, :3] = np.diag((-1., -1., 1.)) @ rotation
    pose[:3, 3] = (-x, 0., z)
    ground = np.eye(4)
    ground[:3, :3] = rotation
    ground[1, 3] = 1.6
    return raw, pose, ground


def viewpoints(pattern):
    path = [(0., float(z), 0., 20.) for z in np.linspace(-2.6, -1.0, 9)]
    if pattern in ('left_long_hold', 'right_long_hold'):
        sign = 1. if pattern == 'left_long_hold' else -1.
        path = viewpoints('left_scout_return' if sign > 0 else 'right_scout_return')[:17]
        path += [(sign * .8, .6 + .01 * index,
                  sign * (2. if index % 3 == 0 else -2. if index % 3 == 1 else 0.),
                  25. + (1. if index % 2 else -1.))
                 for index in range(1, 25)]
        return path
    if pattern in ('left_scout_recenter_hold', 'right_scout_recenter_hold'):
        sign = 1. if pattern == 'left_scout_recenter_hold' else -1.
        path = viewpoints('left_scout_return' if sign > 0 else 'right_scout_return')[:12]
        path += [(sign * .6, -.4, sign * 10., 25.),
                 (sign * .4, -.6, sign * 5., 25.),
                 (sign * .2, -.8, 0., 25.), (0., -.8, 0., 25.)]
        path += [(0., -.8 + .005 * index,
                  (1. if index % 3 == 0 else -1. if index % 3 == 1 else 0.),
                  25. + (.5 if index % 2 else -.5)) for index in range(1, 25)]
        return path
    if pattern == 'straight':
        return path + [(0., float(z), 0., 20.) for z in np.linspace(-.8, .8, 9)]
    if pattern == 'head_sweep':
        path += [(0., -1.0, yaw, tilt) for yaw, tilt in
                 ((20, 15), (35, 15), (20, 25), (0, 30),
                  (-20, 25), (-35, 15), (-20, 15), (0, 20))]
        path += [(0., float(z), yaw, tilt) for z, yaw, tilt in
                 ((-.8, 15, 22), (-.6, -15, 22), (-.4, 0, 25),
                  (-.2, 0, 25), (0., 0, 25), (.2, 0, 25))]
        return path
    if pattern in ('side_preview_return', 'left_final_lookaway', 'right_final_lookaway'):
        path = [(0., float(z), 0., 20.) for z in np.linspace(-2.6, -1.4, 7)]
        path += [(x, -1.4, yaw, tilt) for x, yaw, tilt in
                 ((.2, 15, 20), (.4, 25, 20), (.6, 35, 20),
                  (.6, 40, 30), (.6, 25, 35), (.4, 15, 25), (.2, 0, 20), (0., 0, 20),
                  (-.2, -15, 20), (-.4, -25, 20), (-.6, -35, 20),
                  (-.6, -40, 30), (-.6, -25, 35), (-.4, -15, 25), (-.2, 0, 20), (0., 0, 20))]
        path += [(0., float(z), 0., 25.) for z in np.linspace(-1.2, .2, 8)]
        if pattern == 'left_final_lookaway':
            path += [(0., -.2, -20., 25.), (0., -.2, -40., 25.),
                     (0., -.2, -55., 25.)]
        elif pattern == 'right_final_lookaway':
            path += [(0., -.2, 20., 25.), (0., -.2, 40., 25.)]
        return path
    if pattern in ('left_scout_return', 'right_scout_return'):
        sign = 1. if pattern == 'left_scout_return' else -1.
        path = [(0., float(z), 0., 20.) for z in np.linspace(-2.6, -1.4, 7)]
        path += [(sign * x, z, sign * yaw, tilt) for x, z, yaw, tilt in
                 ((.2, -1.2, 10, 20), (.4, -1.0, 20, 20),
                  (.6, -.8, 25, 20), (.8, -.6, 15, 20),
                  (.8, -.4, 0, 22), (.8, -.2, 0, 22),
                  (.8, 0., 0, 25), (.8, .2, 0, 25),
                  (.8, .4, 0, 25), (.8, .6, 0, 25),
                  (.8, .8, 0, 25), (.8, 1.0, 0, 25),
                  (.8, 1.0, 15, 20), (.8, 1.0, -15, 20),
                  (.8, .8, 0, 25), (.8, .6, 0, 25),
                  (.8, .4, 0, 25), (.8, .2, 0, 25),
                  (.8, 0., 0, 25), (.8, -.2, 0, 25),
                  (.6, -.4, -10, 25), (.4, -.6, -20, 25),
                  (.2, -.8, -20, 25), (0., -.8, 0, 25),
                  (0., -.6, -20, 25), (0., -.4, -35, 25))]
        return path
    raise ValueError('未知预看轨迹')


def run(out, *, pattern, chair_x=0., exit_block=None, block_after_seq=None,
        profile='wide_debug', goal_lateral=0., profile_calibration=None,
        max_frames=None, profile_seq=None):
    out.mkdir(parents=True, exist_ok=False)
    spec, pose, task, expected_obstacle, center = candidate_inputs()
    calibration_path = None
    t_rgb_depth = np.eye(4)
    if profile == 'd435i':
        calibration_path = (Path(profile_calibration) if profile_calibration else
            HERE.parents[1] / 'Scene_Capture/evidence/online4h_20261115/measured/shared-real/source-calibration.json')
        calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
        depth = calibration['depth']
        spec['intrinsics'] = {'width': depth['width'], 'height': depth['height'],
            'fx': depth['fx'], 'fy': depth['fy'], 'cx': depth['ppx'], 'cy': depth['ppy'],
            'distortion_model': depth['model'], 'coefficients': depth['coeffs'],
            'source': '原D435i当前SDK profile数值用于合成射线'}
        spec['depth']['scale_m'] = calibration['depth_scale_m']
        spec['depth']['serial'] = calibration['serial']
        ext = calibration['depth_to_color']
        t_rgb_depth[:3, :3] = np.asarray(ext['rotation']).reshape(3, 3, order='F')
        t_rgb_depth[:3, 3] = ext['translation']
        spec['rgb_from_depth']['matrix'] = t_rgb_depth.tolist()
    spec['camera_to_world']['synthetic_mount_identity'] = 'simulation-rigid-glasses-mount-v1'
    spec['scope'].update(left_m=-2., right_m=2., near_m=.1, far_m=5.1)
    task['map_scope'].update(x_min_m=-2., x_max_m=2., z_min_m=-3., z_max_m=3.5)
    task['origin_anchor_m'] = [0., 1.6, 0.]
    task['goal_center_xz_m'] = [goal_lateral, 2.9]
    spec_bounds = [-2., 2., -3., 3.5]
    task.update(static_floor_ttl_s=20., static_floor_bounds_xz_m=[-2., 2., -3., 3.5],
                static_free_ttl_s=20., static_free_bounds_xz_m=[-2., 2., -3., 3.5],
                static_structure_ttl_s=20., forward_continuation_m=.5,
                forward_continuation_source='合成测试前向半米，不代表实测阈值')
    control = controlled_scene(spec, expected_obstacle, task)
    control.update(bounds_xz_m=[-2., 2., -3., 3.5], valid_until_s=100.)
    # helper只给synthetic来源，本文另将独立TTL显式设为足够覆盖这段合成轨迹。
    task.update(static_floor_ttl_s=20., static_free_ttl_s=20.,
                static_structure_ttl_s=20.,
                static_free_bounds_xz_m=spec_bounds)
    center['valid_until_s'] = 100.
    candidate = ConnectedBypassCandidate()
    detector = obstacle_module.ObservedObstacle(min_cells=3, stable_iou=.25)
    records = []
    selected_viewpoints = viewpoints(pattern)
    if max_frames is not None:
        selected_viewpoints = selected_viewpoints[:max_frames]
    for seq, (x, z, yaw, tilt) in enumerate(selected_viewpoints, 1):
        active_exit_block = (exit_block if block_after_seq is None or
                             seq >= block_after_seq else None)
        raw, camera_depth, ground = render(x, z, yaw, tilt, chair_x=chair_x,
                                           exit_block=active_exit_block,
                                           intr=spec['intrinsics'],
                                           scale=spec['depth']['scale_m'])
        camera = camera_depth @ np.linalg.inv(t_rgb_depth)
        png = out / f'{seq:04d}.png'
        Image.fromarray(raw).save(png)
        observed = 10. + seq * .30
        spec.update(frame_number=seq, source_frame_id=f'f{seq}',
                    frame_monotonic_s=observed,
                    evaluation_monotonic_s=observed + .005,
                    sdk_timestamp_ms=observed * 1000)
        spec['depth']['png'] = png.name
        spec['camera_to_world']['matrix'] = ground.tolist()
        pose.update(frame_id=spec['source_frame_id'], depth_frame_id=seq,
                    rgb_frame_id=seq, rgb_timestamp_ms=observed * 1000,
                    valid_until_ms=observed * 1000 + 700,
                    T_anchor_camera=camera.tolist())
        started_pipeline = time.perf_counter_ns()
        started_check = started_pipeline
        checked = candidate.check(spec, out)
        check_ms = (time.perf_counter_ns() - started_check) / 1e6
        start, mapping, translation = candidate._axes(spec, pose, task)
        radius = math.hypot(.497 / 2 + .05, .245 / 2 + .05) + (
            center['max_offset_m'] + center['geometry_error_m'])
        found = detector.update(checked['result'], spec, reference_epoch=1,
                                to_task=lambda p: mapping @ np.asarray(p) + translation,
                                effective_radius_m=radius,
                                current_center_xz_m=start)
        obstacle = dict(found, source_kind='synthetic_fixture') if found else None
        started_bypass = time.perf_counter_ns()
        profiler = cProfile.Profile() if seq == profile_seq else None
        if profiler is not None:
            profiler.enable()
        if obstacle is None:
            result = candidate.observe_frame(spec, out, pose, task, center,
                                             checked_frame=checked, scene_control=control)
        else:
            result = candidate.update(spec, out, pose, task, obstacle, center,
                                      checked_frame=checked, scene_control=control)
        if profiler is not None:
            profiler.disable()
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).sort_stats('cumulative').print_stats(45)
            (out / f'profile_{seq}.txt').write_text(stream.getvalue(), encoding='utf-8')
        bypass_ms = (time.perf_counter_ns() - started_bypass) / 1e6
        pipeline_ms = (time.perf_counter_ns() - started_pipeline) / 1e6
        scope = task['map_scope']
        rows = round((scope['z_max_m'] - scope['z_min_m']) / scope['cell_m'])
        cols = round((scope['x_max_m'] - scope['x_min_m']) / scope['cell_m'])
        fused = np.full((rows, cols), '未知', dtype='<U3')
        for (row, col), item in candidate.cells.items():
            fused[row, col] = item['state']
        raw_record = {'seq': seq, 'png': png.name, 'png_sha256': sha(png),
                      'camera_xz_m': [x, z], 'yaw_deg': yaw, 'pitch_deg': tilt,
                      'spec': json.loads(json.dumps(spec)),
                      'pose': json.loads(json.dumps(pose)),
                      'task': json.loads(json.dumps(task)),
                      'auto_obstacle': obstacle,
                      'source_obstacle_kind': found['source_kind'] if found else None,
                      'checked_grid': np.asarray(checked['result']['grid']).tolist(),
                      'fused_grid': fused.tolist(),
                      'wall_processing_ms': {'check': round(check_ms, 3),
                                             'bypass': round(bypass_ms, 3),
                                             'combined': round(check_ms + bypass_ms, 3),
                                             'pipeline_without_render_png': round(pipeline_ms, 3)},
                      'bypass': result}
        records.append(raw_record)
    (out / 'frames.jsonl').write_text('\n'.join(json.dumps(row, ensure_ascii=False)
                                                for row in records) + '\n', encoding='utf-8')
    summary = {'schema': 'physical-synthetic-bypass-replay.v1',
               'synthetic': True, 'pattern': pattern, 'chair_x_m': chair_x,
               'exit_block': exit_block,
               'block_after_seq': block_after_seq,
               'profile': profile,
               'goal_lateral_m': goal_lateral,
               'profile_source_sha256': sha(calibration_path) if calibration_path else None,
               'timing_excludes_render_and_png_write': True,
               'candidate_sha256': sha(HERE / 'connected_bypass_candidate.py'),
               'observed_obstacle_sha256': sha(OBSTACLE_FILE),
               'frames': len(records), 'first_advice_seq': next((r['seq'] for r in records
                   if r['bypass']['status'] in ('candidate', 'advice_candidate')), None),
               'status_counts': {name: sum(r['bypass']['status'] == name for r in records)
                                 for name in ('observed_only', 'unknown', 'candidate', 'advice_candidate')},
               'frame_summaries': [{'seq': row['seq'], 'z_m': row['camera_xz_m'][1],
                                   'yaw_deg': row['yaw_deg'], 'pitch_deg': row['pitch_deg'],
                                   'obstacle_kind': row['source_obstacle_kind'],
                                   'status': row['bypass']['status'],
                                   'start_circle': (row['bypass'].get('start_circle') or {}).get('status'),
                                   'left': row['bypass']['left']['status'],
                                   'right': row['bypass']['right']['status'],
                                   'left_missing': row['bypass']['left']['missing'][:2],
                                   'right_missing': row['bypass']['right']['missing'][:2],
                                   'left_path': row['bypass']['left']['path_center_xz_m'],
                                   'right_path': row['bypass']['right']['path_center_xz_m']}
                                  for row in records],
               'limit': '首回波Z16和姿态由明示模拟房间生成，原check通道与真实候选逐帧计算；非设备或人体实测'}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
    print(json.dumps({'out': str(out), 'frames': len(records),
                      'first_advice_seq': summary['first_advice_seq'],
                      'status_counts': summary['status_counts']}, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pattern', choices=('straight', 'head_sweep',
                                               'side_preview_return',
                                               'left_final_lookaway',
                                               'right_final_lookaway',
                                               'left_scout_return',
                                               'right_scout_return',
                                               'left_long_hold',
                                               'right_long_hold',
                                               'left_scout_recenter_hold',
                                               'right_scout_recenter_hold'), required=True)
    parser.add_argument('--chair-x', type=float, default=0.)
    parser.add_argument('--exit-block', choices=('left', 'right', 'both'))
    parser.add_argument('--block-after-seq', type=int)
    parser.add_argument('--profile', choices=('wide_debug', 'd435i'),
                        default='wide_debug')
    parser.add_argument('--goal-lateral', type=float, default=0.)
    parser.add_argument('--profile-calibration', type=Path)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--profile-seq', type=int)
    args = parser.parse_args()
    run(args.out, pattern=args.pattern, chair_x=args.chair_x,
        exit_block=args.exit_block, block_after_seq=args.block_after_seq,
        profile=args.profile, goal_lateral=args.goal_lateral,
        profile_calibration=args.profile_calibration,
        max_frames=args.max_frames, profile_seq=args.profile_seq)


if __name__ == '__main__':
    main()

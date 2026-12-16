"""同源 RGB/Z16→位姿→一次空间检查→整段绕行事实→主控提示政策。"""

from __future__ import annotations

import json
import hashlib
import math
import copy
from collections import deque
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / 'route_navigation'))

from connected_bypass_candidate import (ConnectedBypassCandidate,
    _target_subcell_layers, _target_occupied_mask)
from bootstrap_floor_candidate import derive_auto_floor_and_axis
from navigation import Frame, LocalTracker, GLOBAL_TIME_DOMAIN, SYSTEM_TIME_DOMAIN
from native_visual import NativeVisualMap
from observed_obstacle import ObservedObstacle
from rear_evidence import RearEvidence

DEFAULT_CONFIG = Path('/home/mylin/Downloads/peizhi/spatial_check/classroom-guidance-candidate.json')
PATH_SEGMENTS = ('approach', 'alongside', 'turn', 'exit')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def certify_bypass(bypass, spec, pose, task, config, *, armed, now_s):
    """主控本地裁定单侧通路；空间事实本身不授予移动许可。"""
    denied = {'approved': False, 'movement_permission': False,
              'obstacle_id': bypass.get('obstacle_id'),
              'source_frame_id': spec.get('source_frame_id')}
    deadline = spec.get('frame_monotonic_s')
    floor = config.get('floor_reference') or {}
    ground = spec.get('camera_to_world') or {}
    bound = config.get('center_bound') or {}
    axis = config.get('task_axis') or {}
    scene = config.get('scene_control') or {}
    controlled = bypass.get('controlled_static_free') or {}
    scene_ok = (scene.get('status') == 'verified' and
        scene.get('schema') == 'controlled-single-chair.v1' and
        scene.get('source_kind') == 'verified_controlled_static_single_chair' and
        scene.get('bounds_coordinate_frame') == 'fixed_ground_G_xz_m' and
        scene.get('session_id') == spec.get('session_id') and
        scene.get('source_epoch') == spec.get('source_epoch') and
        scene.get('boot_id') == spec.get('boot_id') and
        scene.get('no_other_movers_verified') is True and
        scene.get('chair_stationary_verified') is True and
        _number(scene.get('valid_until_s')) and now_s < scene['valid_until_s'] and
        controlled.get('scene_id') == scene.get('id') and
        controlled.get('scene_source') == scene.get('source') and
        _number(controlled.get('scene_valid_until_s')) and
        now_s < controlled['scene_valid_until_s'] <= scene['valid_until_s'])
    relocation = ground.get('relocalization') or {}
    continuity = spec.get('wearing_continuity') or {}
    relocated = (relocation.get('status') == 'verified' and
        relocation.get('method') == 'VisualMap' and
        relocation.get('new_source_epoch') == spec.get('source_epoch') and
        relocation.get('new_reference_epoch') == pose.get('reference_epoch') and
        relocation.get('new_source_frame_id') == spec.get('source_frame_id'))
    floor_epoch_ok = ((floor.get('source_epoch') == spec.get('source_epoch') and
                       floor.get('reference_epoch') == pose.get('reference_epoch')) or
                      (relocated and floor.get('source_epoch') ==
                       relocation.get('old_source_epoch') and
                       floor.get('reference_epoch') ==
                       relocation.get('old_reference_epoch')))
    axis_epoch_ok = ((axis.get('source_epoch') == spec.get('source_epoch') and
                      axis.get('reference_epoch') == pose.get('reference_epoch')) or
                     (relocated and axis.get('source_epoch') ==
                      relocation.get('old_source_epoch') and
                      axis.get('reference_epoch') ==
                      relocation.get('old_reference_epoch')))
    bound_epoch_ok = (bound.get('source_epoch') == spec.get('source_epoch') or
        relocated and continuity.get('status') == 'same_worn_session' and
        continuity.get('source') == 'retained_live_capture' and
        continuity.get('wearing_change_observed') is False and
        continuity.get('session_id') == spec.get('session_id') and
        continuity.get('boot_id') == spec.get('boot_id') and
        continuity.get('device_serial') == (spec.get('depth') or {}).get('serial') and
        continuity.get('to_source_epoch') == spec.get('source_epoch') and
        type(bound.get('source_epoch')) is int and
        bound['source_epoch'] < spec.get('source_epoch'))
    if (not armed or not isinstance(task, dict) or
            spec.get('evaluation_mode') != 'live' or
            bypass.get('schema') != 'local-bypass-evidence.v1' or
            bypass.get('status') not in ('candidate', 'advice_candidate') or
            bypass.get('evidence_type') != 'saved_or_live_depth' or
            bypass.get('revoke_previous') is True or
            bypass.get('movement_permission') is not False or
            bypass.get('boot_id') != spec.get('boot_id') or
            bypass.get('session_id') != spec.get('session_id') or
            bypass.get('source_epoch') != spec.get('source_epoch') or
            bypass.get('source_frame_id') != spec.get('source_frame_id') or
            bypass.get('sequence') != spec.get('frame_number') or
            bypass.get('reference_epoch') != pose.get('reference_epoch') or
            bypass.get('sdk_clock_domain') != spec.get('sdk_timestamp_domain') or
            bypass.get('deadline_clock_domain') != 'host_monotonic_same_boot' or
            bypass.get('coordinate_frame') != 'task_ground_x_left_z_forward' or
            pose.get('tracking') != 'tracking' or
            not _number(deadline) or not deadline <= now_s < deadline + .5 or
            not _number(bypass.get('observed_at_monotonic_s')) or
            abs(bypass['observed_at_monotonic_s'] - deadline) > .001 or
            not _number(bypass.get('source_valid_until_monotonic_s')) or
            not now_s < bypass['source_valid_until_monotonic_s'] <= deadline + .5 or
            not _number(bypass.get('valid_until_monotonic_s')) or
            not now_s < bypass['valid_until_monotonic_s'] <= deadline + .5 or
            not bypass.get('obstacle_id') or
            floor.get('status') != 'verified' or
            (floor.get('camera_to_world') or {}).get('source_kind') != 'wearable_calibrated' or
            ground.get('source_kind') != 'wearable_calibrated' or
            ground.get('verification_status') != 'verified' or
            not isinstance(ground.get('ground_validity'), dict) or
            ground.get('ground_validity') != floor.get('ground_validity') or
            not ground.get('anchor_ground_source') or
            not ground.get('anchor_ground_matrix') or
            bound.get('status') != 'verified' or
            bound.get('source_kind') != 'wearable_measured_bound' or
            axis.get('status') != 'confirmed_startup_alignment' or
            floor.get('session_id') != spec.get('session_id') or
            not floor_epoch_ok or
            floor.get('boot_id') != spec.get('boot_id') or
            floor.get('device_serial') != (spec.get('depth') or {}).get('serial') or
            floor.get('depth_intrinsics_sha256') !=
                ground.get('depth_intrinsics_sha256') or
            floor.get('color_intrinsics_sha256') !=
                ground.get('color_intrinsics_sha256') or
            axis.get('session_id') != spec.get('session_id') or
            not axis_epoch_ok or
            bound.get('session_id') != spec.get('session_id') or
            not bound_epoch_ok or
            bound.get('boot_id') != spec.get('boot_id') or
            bound.get('device_serial') != (spec.get('depth') or {}).get('serial') or
            not task.get('task_axis_locked') or
            not task.get('task_forward_source') or
            not bypass.get('ground_source') or
            not bypass.get('task_forward_source') or
            bypass.get('task_forward_source') != task.get('task_forward_source') or
            bypass.get('ground_source') != ground.get('source') or
            (bypass.get('obstacle_support') or {}).get('mode') not in (
                ('current_depth_extent', 'current_partial_observed_blocking_segment')) or
            (bypass.get('obstacle_support') or {}).get('source_frame_id') !=
                spec.get('source_frame_id')):
        return denied
    envelope = bypass.get('envelope') or {}
    radius = envelope.get('body_radius_m')
    offset = envelope.get('camera_foot_to_body_center_bound_m')
    error = envelope.get('geometry_error_bound_m')
    effective = envelope.get('effective_radius_m')
    if (not all(_number(value) and value >= 0 for value in
                (radius, offset, error, effective)) or
            radius < .344 or abs(radius + offset + error - effective) > .005 or
            abs(offset - bound.get('max_offset_m', -1)) > .001 or
            abs(error - bound.get('geometry_error_m', -1)) > .001 or
            envelope.get('offset_bound_source') != bound.get('source') or
            envelope.get('valid_scope') != bound.get('valid_scope') or
            not _number(bound.get('valid_until_s')) or
            now_s >= bound['valid_until_s']):
        return denied
    # 受控历史空闲格目前没有接入实时场景核验，不能由这条入口批准。
    approved_sides = []
    side_deadlines = []
    for name in ('right', 'left'):
        if name in (bypass.get('revoke_sides') or []):
            continue
        side = bypass.get(name) or {}
        cert = side.get('certificate') or {}
        segments = side.get('segments') or {}
        cells = cert.get('swept_cells')
        if (side.get('status') != 'certified_observed' or side.get('missing') or
                type(cert.get('conditional_on_controlled_static_scene')) is not bool or
                (bypass.get('status') == 'advice_candidate' and
                 cert.get('advice_only') is not True) or
                (bypass.get('status') == 'candidate' and
                 cert.get('advice_only') is True) or
                (cert.get('conditional_on_controlled_static_scene') is True and
                 not scene_ok) or
                cert.get('turn_envelope') !=
                    'axis_aligned_square_enclosing_body_circumcircle' or
                not isinstance(cells, list) or not cells or
                spec['source_frame_id'] not in (cert.get('source_frame_ids') or []) or
                not _number(cert.get('earliest_expiry_s')) or
                not now_s < cert['earliest_expiry_s'] <= deadline + .5 or
                not _number(cert.get('effective_radius_m')) or
                abs(cert['effective_radius_m'] - effective) > .005):
            continue
        passed = [part for part in PATH_SEGMENTS
                  if (segments.get(part) or {}).get('status') == 'passed_not_current']
        if (passed and (cert.get('remaining_only') is not True or
                        not _number(cert.get('progress_along_locked_path_m')) or
                        cert['progress_along_locked_path_m'] <= 0)):
            continue
        if any(not isinstance(segments.get(part), dict) or
               (segments[part].get('status') != 'passed_not_current' and
                (segments[part].get('status') not in ('已观测', 'certified_observed') or
                 not _number(segments[part].get('earliest_expiry_s')) or
                 segments[part]['earliest_expiry_s'] <= now_s or
                 segments[part].get('covered_cells', 0) <= 0 or
                 segments[part].get('missing'))) for part in PATH_SEGMENTS):
            continue
        if any(not isinstance(cell, dict) or
               type(cell.get('row')) is not int or type(cell.get('col')) is not int or
               not cell.get('floor_source_frame_id') or
               (cell.get('support_kind') == 'controlled_static_free_memory' and
                (not scene_ok or not cell.get('static_free_source_frame_id') or
                 not _number(cell.get('static_free_original_dynamic_deadline_s')) or
                 not _number(cell.get('static_free_expires_at_s')) or
                 cell['static_free_expires_at_s'] <= now_s or
                 not cell.get('static_free_capture_pose_frame_id'))) or
               (cell.get('support_kind') != 'controlled_static_free_memory' and
                not cell.get('dynamic_source_frame_id')) or
               not _number(cell.get('expires_at_s')) or
               cell['expires_at_s'] <= now_s for cell in cells):
            continue
        valid_until = min(deadline + .5, bypass['valid_until_monotonic_s'],
                          cert['earliest_expiry_s'], bound['valid_until_s'])
        approved_sides.append(name)
        side_deadlines.append(valid_until)
    if approved_sides:
        return {'approved': True, 'movement_permission': True,
                'side': approved_sides[0], 'sides': approved_sides,
                'obstacle_id': bypass['obstacle_id'],
                'source_frame_id': spec['source_frame_id'],
                'valid_until_mono_ms': math.floor(min(side_deadlines) * 1000)}
    return denied


def certify_fixture_bypass(bypass, spec, pose, *, armed, now_s,
                           scene_control=None):
    """仅离线合成原Z16全链裁定；输出身份始终synthetic。"""
    denied = {'approved': False, 'movement_permission': False,
              'obstacle_id': bypass.get('obstacle_id'),
              'source_frame_id': spec.get('source_frame_id')}
    if (not armed or spec.get('evaluation_mode') != 'offline_replay' or
            spec.get('evidence_type') != 'synthetic_first_hit_z16' or
            bypass.get('evidence_type') != 'synthetic_fixture' or
            bypass.get('status') not in ('candidate', 'advice_candidate') or
            bypass.get('revoke_previous') is True or
            bypass.get('movement_permission') is not False or
            bypass.get('session_id') != spec.get('session_id') or
            bypass.get('source_epoch') != spec.get('source_epoch') or
            bypass.get('source_frame_id') != spec.get('source_frame_id') or
            bypass.get('sequence') != spec.get('frame_number') or
            bypass.get('reference_epoch') != pose.get('reference_epoch') or
            bypass.get('deadline_clock_domain') != 'recorded_monotonic_context' or
            bypass.get('recording_context_id') != spec.get('recording_context_id') or
            not _number(bypass.get('valid_until_monotonic_s')) or
            bypass['valid_until_monotonic_s'] <= now_s or
            not _number(spec.get('frame_monotonic_s')) or
            bypass['valid_until_monotonic_s'] > spec['frame_monotonic_s'] + .5 or
            pose.get('tracking') != 'tracking'):
        return denied
    approved_sides = []
    side_deadlines = []
    for side_name in ('right', 'left'):
        side = bypass.get(side_name) or {}
        cert = side.get('certificate') or {}
        segments = side.get('segments') or {}
        controlled = bypass.get('controlled_static_free') or {}
        scene_ok = (isinstance(scene_control, dict) and
                    scene_control.get('schema') == 'controlled-single-chair.v1' and
                    scene_control.get('session_id') == spec.get('session_id') and
                    scene_control.get('source_epoch') == spec.get('source_epoch') and
                    scene_control.get('no_other_movers_verified') is True and
                    scene_control.get('chair_stationary_verified') is True and
                    controlled.get('scene_id') == scene_control.get('id') and
                    _number(scene_control.get('valid_until_s')) and
                    now_s < scene_control['valid_until_s'])
        if (side.get('status') != 'certified_observed' or side.get('missing') or
                cert.get('advice_only') is not (bypass['status'] == 'advice_candidate') or
                not isinstance(cert.get('swept_cells'), list) or
                not cert['swept_cells'] or
                (cert.get('conditional_on_controlled_static_scene') is True and
                 not scene_ok) or
                spec['source_frame_id'] not in (cert.get('source_frame_ids') or []) or
                not _number(cert.get('earliest_expiry_s')) or
                cert['earliest_expiry_s'] <= now_s or
                any((segments.get(name) or {}).get('status') not in
                    ('已观测', 'certified_observed', 'passed_not_current')
                    for name in PATH_SEGMENTS) or
                (any((segments.get(name) or {}).get('status') == 'passed_not_current'
                     for name in PATH_SEGMENTS) and
                 (cert.get('remaining_only') is not True or
                  not _number(cert.get('progress_along_locked_path_m')) or
                  cert['progress_along_locked_path_m'] <= 0)) or
                any(not isinstance(cell, dict) or
                    not cell.get('floor_source_frame_id') or
                    (cell.get('support_kind') == 'controlled_static_free_memory' and
                     (not scene_ok or not cell.get('static_free_source_frame_id') or
                      not _number(cell.get('static_free_original_dynamic_deadline_s')) or
                      not _number(cell.get('static_free_expires_at_s')) or
                      cell['static_free_expires_at_s'] <= now_s or
                      not cell.get('static_free_capture_pose_frame_id'))) or
                    (cell.get('support_kind') != 'controlled_static_free_memory' and
                     not cell.get('dynamic_source_frame_id')) or
                    not _number(cell.get('expires_at_s')) or
                    cell['expires_at_s'] <= now_s
                    for cell in cert['swept_cells'])):
            continue
        expiry = min(spec['frame_monotonic_s'] + .5,
                     bypass['valid_until_monotonic_s'],
                     cert['earliest_expiry_s'])
        approved_sides.append(side_name)
        side_deadlines.append(expiry)
    if approved_sides:
        return {'approved': True, 'movement_permission': True,
            'side': approved_sides[0], 'sides': approved_sides,
            'obstacle_id': bypass['obstacle_id'],
            'source_frame_id': spec['source_frame_id'],
            'valid_until_mono_ms': math.floor(min(side_deadlines) * 1000)}
    return denied


def wall_mono_now_ms(frame, bridge, *, observed_ns, now_ns, boot_id, session, epoch):
    """SDK global 保留OS墙钟域，只用同boot采集桥映射当前帧龄。"""
    if (frame.clock not in (GLOBAL_TIME_DOMAIN, SYSTEM_TIME_DOMAIN)
            or frame.depth_clock != frame.clock or not isinstance(bridge, dict)
            or bridge.get('boot_id') != boot_id or bridge.get('session_id') != session
            or bridge.get('source_epoch') != epoch
            or bridge.get('source_frame_id') != frame.frame_id
            or bridge.get('rgb_sdk_timestamp_ms') != frame.rgb_timestamp_ms
            or bridge.get('depth_sdk_timestamp_ms') != frame.depth_timestamp_ms
            or not _number(bridge.get('host_wall_at_receive_ms'))
            or type(bridge.get('host_mono_at_receive_ns')) is not int
            or type(bridge.get('wall_mono_sample_skew_ns')) is not int
            or not 0 <= bridge['wall_mono_sample_skew_ns'] <= 5_000_000
            or not 0 <= observed_ns - bridge['host_mono_at_receive_ns'] <= 50_000_000
            or now_ns < observed_ns):
        raise ValueError('global_time同boot主机墙钟/单调桥无效')
    received_wall = (bridge['host_wall_at_receive_ms'] +
                     (observed_ns - bridge['host_mono_at_receive_ns']) / 1e6)
    now_wall = bridge['host_wall_at_receive_ms'] + (
        now_ns - bridge['host_mono_at_receive_ns']) / 1e6
    if (not -50 <= received_wall - frame.rgb_timestamp_ms < 700
            or not -50 <= received_wall - frame.depth_timestamp_ms < 700
            or not -50 <= now_wall - frame.rgb_timestamp_ms < 700):
        raise ValueError('原SDK帧未来、超700毫秒或时钟域不符')
    return now_wall


def load_candidate_config(path=DEFAULT_CONFIG):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema') != 'classroom-guidance-candidate.v1' or data.get('mode') != 'live':
        raise ValueError('教室引导候选配置版本/模式无效')
    if data.get('body_profile') != 'project-fixed-person-trial':
        raise ValueError('本轮只复用已存单人尺寸档案')
    return data


class ClassroomGuidanceProvider:
    """缺实测几何时报告具体缺口；只有真实签证可交主控审批。"""

    def __init__(self, config, *, tracker=None, bypass=None, obstacle_tracker=None,
                 approval=None, body_profile=None, config_path=None):
        self.config = config
        self.config_path = Path(config_path) if config_path else None
        self.config_stamp = (self.config_path.stat().st_mtime_ns
                             if self.config_path and self.config_path.is_file() else
                             'missing' if self.config_path else None)
        self.config_file_digest = (hashlib.sha256(self.config_path.read_bytes()).hexdigest()
            if self.config_path and self.config_path.is_file() else None)
        self.config_digest = hashlib.sha256(json.dumps(config,sort_keys=True,
            separators=(',', ':'),ensure_ascii=False).encode()).hexdigest()
        self.config_error = None
        if body_profile is None:
            # live 固定档案与正式配置同在 peizhi；合成回放使用随包试验档。
            profile_path = ((self.config_path.parent / 'fixed_person_trial.json')
                if self.config_path and config.get('mode') == 'live' else
                HERE.parent / 'fixed_person_trial.json')
            body_profile = json.loads(profile_path.read_text('utf-8'))
        self.body = body_profile['body']
        self.fixture_mode = config.get('mode') == 'synthetic_fixture'
        self.scene_trial_path = ((self.config_path.parent / 'controlled_single_chair_trial.json')
            if self.config_path and not self.fixture_mode else
            HERE.parent / 'controlled_single_chair_trial.json')
        self.tracker = tracker or LocalTracker(visual=NativeVisualMap(),
            mode='offline_replay' if self.fixture_mode else 'live',
            allow_live_global_time=not self.fixture_mode)
        self.bypass = bypass or ConnectedBypassCandidate(native_workers=4)
        self.obstacles = obstacle_tracker or ObservedObstacle(
            min_cells=config['obstacle_detection']['min_blocked_cells'],
            stable_iou=config['obstacle_detection']['stable_overlap_iou'])
        self.approval_veto = approval
        self.task = None
        self.task_reference_epoch = None
        self.last_pose = None
        self.armed = False
        self.t_anchor_ground = None
        self.goal_obstacle_id = None
        self.locked_goal_z_m = None
        self.last_authorized_side = None
        self.last_verified_side = None
        self.initial_bypass_stable = False
        self.auto_bootstrap_first = None
        self.auto_bootstrap_start = None
        self.auto_bootstrap_error = None
        self.auto_bootstrap_last_attempt_s = 0.
        self.auto_bootstrap_attempts = 0
        self.auto_floor_candidate = None
        self.last_live_context = None
        self.confirmed_scene_id = None
        self.motion_history = deque(maxlen=16)
        self.motion_key = None
        self.guidance_side = None
        self.guidance_obstacle_id = None
        self.guidance_start = None
        self.locked_obstacle_bounds = None
        self.rear = RearEvidence()
        self.stop_episode = None
        self.pending_sample_job = None

    def reset(self):
        self.tracker.reset()
        self.bypass.reset()
        self.obstacles.reset()
        self.task = None
        self.task_reference_epoch = None
        self.last_pose = None
        self.armed = False
        self.t_anchor_ground = None
        self.goal_obstacle_id = None
        self.locked_goal_z_m = None
        self.last_authorized_side = None
        self.last_verified_side = None
        self.initial_bypass_stable = False
        self.auto_bootstrap_first = None
        self.auto_bootstrap_start = None
        self.auto_bootstrap_error = None
        self.auto_bootstrap_last_attempt_s = 0.
        self.auto_bootstrap_attempts = 0
        self.auto_floor_candidate = None
        self.last_live_context = None
        self.confirmed_scene_id = None
        self.motion_history.clear()
        self.motion_key = None
        self.guidance_side = None
        self.guidance_obstacle_id = None
        self.guidance_start = None
        self.locked_obstacle_bounds = None
        self.rear.reset()
        self.stop_episode = None
        self.pending_sample_job = None

    def confirm_controlled_scene(self, *, no_other_movers, chair_stationary,
                                 now_ns=None):
        """只接本机操作者本轮声明；坐标和来源身份由当前原帧自动绑定。"""
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        context = self.last_live_context or {}
        candidate = self.auto_floor_candidate or {}
        work = candidate.get('work_domain') or {}
        try:
            trial_bytes = self.scene_trial_path.read_bytes()
            trial = json.loads(trial_bytes)
        except (OSError, ValueError) as error:
            raise ValueError(f'受控试走档案缺失或无效:{error}') from error
        trial_bounds = trial.get('bounds_task_xz_m')
        if (trial.get('schema') != 'controlled-single-chair-trial.v1' or
                trial.get('status') != 'prepared_not_confirmed' or
                not isinstance(trial_bounds, list) or len(trial_bounds) != 4 or
                not all(_number(x) for x in trial_bounds) or
                not trial_bounds[0] < trial_bounds[1] or
                not trial_bounds[2] < trial_bounds[3] or
                not all(_number(trial.get(key)) and trial[key] > 0 for key in
                    ('scene_duration_s', 'static_floor_ttl_s',
                     'static_free_ttl_s', 'static_structure_ttl_s')) or
                not trial.get('source') or not trial.get('operator_statement') or
                not trial['scene_duration_s'] >= max(trial['static_floor_ttl_s'],
                    trial['static_free_ttl_s'], trial['static_structure_ttl_s'])):
            raise ValueError('受控试走档案范围、来源或期限无效')
        foot = np.asarray(work.get('start_foot_G_xz_m'), dtype=float)
        forward = np.asarray(work.get('start_forward_G_xz'), dtype=float)
        lateral = np.asarray(work.get('start_left_G_xz'), dtype=float)
        if (no_other_movers is not True or chair_stationary is not True or
                self.config_error or self.config_changed_on_disk() or self.fixture_mode or
                foot.shape != (2,) or forward.shape != (2,) or lateral.shape != (2,) or
                not np.isfinite(foot).all() or not np.isfinite(forward).all() or
                not np.isfinite(lateral).all() or
                type(context.get('valid_until_ns')) is not int or
                not context.get('observed_ns', now_ns + 1) <= now_ns < context['valid_until_ns'] or
                context.get('session_id') !=
                    candidate.get('floor_reference', {}).get('session_id') or
                context.get('source_epoch') !=
                    candidate.get('floor_reference', {}).get('source_epoch') or
                context.get('reference_epoch') !=
                    candidate.get('floor_reference', {}).get('reference_epoch') or
                context.get('boot_id') !=
                    candidate.get('floor_reference', {}).get('boot_id') or
                context.get('device_serial') !=
                    candidate.get('floor_reference', {}).get('device_serial') or
                context.get('depth_intrinsics_sha256') !=
                    candidate.get('floor_reference', {}).get('depth_intrinsics_sha256') or
                context.get('color_intrinsics_sha256') !=
                    candidate.get('floor_reference', {}).get('color_intrinsics_sha256')):
            raise ValueError('本轮单椅静态声明或当前G原帧绑定缺失，请保持待机')
        polygon = [foot + lateral * trial_bounds[0] + forward * trial_bounds[2],
            foot + lateral * trial_bounds[1] + forward * trial_bounds[2],
            foot + lateral * trial_bounds[1] + forward * trial_bounds[3],
            foot + lateral * trial_bounds[0] + forward * trial_bounds[3]]
        polygon = np.asarray(polygon)
        bounds = [float(polygon[:, 0].min()), float(polygon[:, 0].max()),
                  float(polygon[:, 1].min()), float(polygon[:, 1].max())]
        trial_sha = hashlib.sha256(trial_bytes).hexdigest()
        now_s = now_ns / 1e9
        scene = {**(self.config.get('scene_control') or {}),
            'schema': 'controlled-single-chair.v1', 'status': 'verified',
            'source_kind': 'verified_controlled_static_single_chair',
            'id': f"{context['session_id']}:epoch{context['source_epoch']}:scene:{context['source_frame_id']}",
            'source': ('本机操作者确认：' + trial['operator_statement'] +
                       '；固定试走档案SHA256:' + trial_sha),
            'session_id': context['session_id'],
            'source_epoch': context['source_epoch'], 'boot_id': context['boot_id'],
            'single_obstacle_binding': 'first_verified_complete_extent',
            'no_other_movers_verified': True, 'chair_stationary_verified': True,
            'bounds_xz_m': bounds,
            'bounds_polygon_G_xz_m': polygon.tolist(),
            'bounds_coordinate_frame': 'fixed_ground_G_xz_m',
            'declared_at_s': now_s,
            'valid_until_s': now_s + trial['scene_duration_s']}
        limits = {'status': 'verified',
            'static_free_ttl_s': trial['static_free_ttl_s'],
            'static_free_ttl_source': '受控试走档案SHA256:' + trial_sha,
            'static_structure_ttl_s': trial['static_structure_ttl_s'],
            'static_structure_ttl_source': '受控试走档案SHA256:' + trial_sha}
        floor = {**self.config['floor_reference'],
            'static_floor_ttl_s': trial['static_floor_ttl_s'],
            'static_floor_ttl_source': '受控试走档案SHA256:' + trial_sha}
        self.config = {**self.config, 'scene_control': scene,
                       'scene_static_limits': limits, 'floor_reference': floor}
        self.confirmed_scene_id = scene['id']
        self.bypass.reset()
        self.obstacles.reset()
        self.task = self.t_anchor_ground = None
        self.armed = False
        self.last_authorized_side = self.last_verified_side = None
        self.initial_bypass_stable = False
        self.motion_history.clear()
        self.motion_key = None
        self.guidance_side = None
        self.guidance_obstacle_id = None
        self.guidance_start = None
        self.locked_obstacle_bounds = None
        self.rear.reset()
        self.stop_episode = None
        self.pending_sample_job = None
        return {'status': 'verified', 'scene_id': scene['id'],
                'bounds_xz_m': bounds, 'bounds_polygon_G_xz_m': polygon.tolist(),
                'valid_until_s': scene['valid_until_s'],
                'static_floor_ttl_s': floor['static_floor_ttl_s'],
                'static_free_ttl_s': limits['static_free_ttl_s'],
                'static_structure_ttl_s': limits['static_structure_ttl_s'],
                'trial_sha256': trial_sha}

    def config_changed_on_disk(self):
        if self.config_path is None:
            return False
        # 坏配置期间每帧重新读取；只有成功解析才解除拒绝门。
        if self.config_error and self.config_error.startswith('candidate_config_invalid:'):
            return True
        try:
            stamp = self.config_path.stat().st_mtime_ns
        except OSError:
            stamp = 'missing'
        if stamp != self.config_stamp:
            return True
        try:
            digest = hashlib.sha256(self.config_path.read_bytes()).hexdigest()
        except OSError:
            digest = None
        return digest != self.config_file_digest

    def _reload_config(self, *, frame, epoch, pose, boot_id):
        if not self.config_changed_on_disk():
            return False
        try:
            new = load_candidate_config(self.config_path)
            digest = hashlib.sha256(json.dumps(new,sort_keys=True,
                separators=(',', ':'),ensure_ascii=False).encode()).hexdigest()
            self.config_stamp = self.config_path.stat().st_mtime_ns
            self.config_file_digest = hashlib.sha256(self.config_path.read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            try:
                self.config_stamp = self.config_path.stat().st_mtime_ns
            except OSError:
                self.config_stamp = 'missing'
            try:
                self.config_file_digest = hashlib.sha256(self.config_path.read_bytes()).hexdigest()
            except OSError:
                self.config_file_digest = None
            self.config_error = f'candidate_config_invalid:{error}'
            self.bypass.reset();self.obstacles.reset()
            self.task=self.t_anchor_ground=None;self.armed=False
            self.goal_obstacle_id=self.locked_goal_z_m=None
            self.last_authorized_side=None
            self.last_verified_side=None;self.initial_bypass_stable=False
            self.auto_bootstrap_first=None
            self.auto_bootstrap_start=None
            self.auto_bootstrap_error=None;self.auto_bootstrap_last_attempt_s=0.
            self.auto_bootstrap_attempts=0
            self.auto_floor_candidate=None
            self.confirmed_scene_id=None
            self.motion_history.clear();self.motion_key=None
            self.guidance_side=self.guidance_obstacle_id=None
            self.guidance_start=self.locked_obstacle_bounds=None
            self.rear.reset()
            self.stop_episode=None
            self.pending_sample_job=None
            return True
        if digest == self.config_digest:
            if self.config_error is None:
                return False
            self.config_error = self._binding_error(new, frame, epoch, pose, boot_id)
            return True
        # 同一 live 源的场地声明更新，不抛弃首帧G和锁定起步方向。
        retained = (self.auto_floor_candidate is not None and
            new.get('mode') == 'live' and
            new.get('scope') == self.config.get('scope') and
            new.get('body_profile') == self.config.get('body_profile') and
            (new.get('floor_reference') or {}).get('status') != 'verified' and
            (new.get('task_axis') or {}).get('status') != 'confirmed_startup_alignment' and
            self.auto_floor_candidate['floor_reference'].get('session_id') == frame.session_id and
            self.auto_floor_candidate['floor_reference'].get('source_epoch') == epoch and
            self.auto_floor_candidate['floor_reference'].get('boot_id') == boot_id and
            self.auto_floor_candidate['floor_reference'].get('reference_epoch') == pose.get('reference_epoch'))
        candidate = self.auto_floor_candidate if retained else None
        if retained:
            floor = dict(candidate['floor_reference'])
            scene = new.get('scene_control') or {}
            limits = new.get('scene_static_limits') or {}
            if (scene.get('status') == 'verified' and
                    limits.get('status') == 'verified' and
                    _number(limits.get('static_free_ttl_s')) and
                    limits['static_free_ttl_s'] > 0 and
                    limits.get('static_free_ttl_source')):
                # 仅新确认之后采到的原帧可按受控期限建立地面，不续旧格。
                floor['static_floor_ttl_s'] = limits['static_free_ttl_s']
                floor['static_floor_ttl_source'] = limits['static_free_ttl_source']
            new = {**new, 'floor_reference': floor,
                   'task_axis': candidate['task_axis']}
        self.config, self.config_digest = new, digest
        self.config_error = None
        self.bypass.reset();self.obstacles.reset()
        self.task=self.t_anchor_ground=None;self.armed=False
        self.goal_obstacle_id=self.locked_goal_z_m=None
        self.last_authorized_side=None
        self.last_verified_side=None;self.initial_bypass_stable=False
        self.auto_bootstrap_first=None
        self.auto_bootstrap_start=None
        self.auto_bootstrap_error=None;self.auto_bootstrap_last_attempt_s=0.
        self.auto_bootstrap_attempts=0
        self.auto_floor_candidate=candidate
        self.confirmed_scene_id=None
        self.motion_history.clear();self.motion_key=None
        self.guidance_side=self.guidance_obstacle_id=None
        self.guidance_start=self.locked_obstacle_bounds=None
        self.rear.reset()
        self.stop_episode=None
        self.pending_sample_job=None
        self.task_reference_epoch=None
        self.config_error = self._binding_error(new, frame, epoch, pose, boot_id)
        return True

    def apply_static_refresh(self, prepared, *, now_s):
        scene = self.config.get('scene_control') or {}
        if (scene.get('status') != 'verified' or
                scene.get('id') != prepared['scene_id'] or
                not _number(scene.get('valid_until_s')) or
                now_s >= scene['valid_until_s'] or
                self.config_error or self.config_changed_on_disk() or
                self.auto_floor_candidate is not None and
                self.confirmed_scene_id != prepared['scene_id']):
            return 0
        return self.bypass.commit_static_refresh(prepared, now_s=now_s)

    def take_sample_job(self):
        job, self.pending_sample_job = self.pending_sample_job, None
        return job

    def note_independent_stop_completed(self, risk_id, source_epoch, *, now_ns=None):
        """只收唯一播放器确认的独立前方停句完播回执。"""
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if not isinstance(risk_id, str) or not risk_id or type(source_epoch) is not int:
            raise ValueError('独立停句完播来源无效')
        context = self.last_live_context or {}
        if context.get('source_epoch') != source_epoch:
            raise ValueError('独立停句与当前来源轮不一致')
        self.stop_episode = {'schema': 'independent-stop-episode.v1',
            'source_kind': 'accepted_output_completed',
            'session_id': context['session_id'], 'source_epoch': source_epoch,
            'risk_id': risk_id, 'accepted_mono_ms': now_ns // 1_000_000,
            'valid_until_mono_ms': now_ns // 1_000_000 + 10_000}
        self.motion_history.clear()
        return self.stop_episode

    @staticmethod
    def _binding_error(config, frame, epoch, pose, boot_id):
        relocation = pose.get('relocalization') or {}
        continuity = frame.calibration.get('wearing_continuity') or {}
        relocated = (relocation.get('status') == 'verified' and
            relocation.get('method') == 'VisualMap' and
            relocation.get('new_source_epoch') == epoch and
            relocation.get('new_reference_epoch') == pose.get('reference_epoch') and
            relocation.get('new_source_frame_id') == frame.frame_id)
        for key in ('floor_reference','center_bound','task_axis'):
            entry = config.get(key) or {}
            if entry.get('status') not in ('verified','confirmed_startup_alignment'):
                continue
            same_epoch = (entry.get('source_epoch') == epoch and
                          entry.get('reference_epoch') == pose.get('reference_epoch'))
            inherited_anchor = (key in ('floor_reference', 'task_axis') and
                relocated and entry.get('source_epoch') == relocation.get('old_source_epoch') and
                entry.get('reference_epoch') == relocation.get('old_reference_epoch'))
            inherited_wearing = (key == 'center_bound' and relocated and
                continuity.get('status') == 'same_worn_session' and
                continuity.get('source') == 'retained_live_capture' and
                continuity.get('wearing_change_observed') is False and
                continuity.get('session_id') == frame.session_id and
                continuity.get('boot_id') == boot_id and
                continuity.get('device_serial') == frame.calibration.get('device_serial') and
                continuity.get('source_capture') == frame.source_capture and
                continuity.get('to_source_epoch') == epoch and
                type(continuity.get('from_source_epoch')) is int and
                continuity['from_source_epoch'] < epoch and
                type(entry.get('source_epoch')) is int and
                entry['source_epoch'] < epoch)
            if (entry.get('session_id') != frame.session_id or
                    not (same_epoch or inherited_anchor or inherited_wearing) or
                    entry.get('boot_id') != boot_id or
                    entry.get('device_serial') != frame.calibration.get('device_serial') or
                    entry.get('depth_intrinsics_sha256') !=
                        frame.calibration.get('depth_intrinsics_sha256') or
                    entry.get('color_intrinsics_sha256') !=
                        frame.calibration.get('color_intrinsics_sha256')):
                return f'{key}_source_mismatch'
        return None

    def _missing(self, pose, *, bridge_ok, sdk_ok, fixture=False):
        result = []
        if self.config_error:
            result.append(self.config_error)
        if not bridge_ok: result.append('global_time_host_bridge_missing_or_invalid')
        if not sdk_ok: result.append('sdk_current_profile_missing_or_mixed')
        if pose.get('tracking') != 'tracking': result.append('pose_not_tracking')
        for key, reason in (('floor_reference','wearable_ground_transform_missing'),
                            ('center_bound','camera_foot_to_body_center_bound_missing'),
                            ('task_axis','locked_task_axis_missing')):
            expected = 'confirmed_startup_alignment' if key == 'task_axis' else 'verified'
            if self.config.get(key, {}).get('status') != expected:
                result.append(reason)
        floor = self.config.get('floor_reference') or {}
        if floor.get('status') == 'verified' and (
                not isinstance(floor.get('camera_to_world'), dict) or
                not isinstance(floor.get('T_anchor_ground'), list) or
                not isinstance(floor.get('ground_validity'), dict) or
                not floor['ground_validity'].get('source') or
                floor['camera_to_world'].get('source_kind') != (
                    'synthetic_fixture' if fixture else 'wearable_calibrated') or
                floor['camera_to_world'].get('ground_validity') != floor['ground_validity'] or
                not floor.get('depth_sha256') or
                not floor.get('verification_method')):
            result.append('verified_floor_reference_metadata_incomplete')
        center = self.config.get('center_bound') or {}
        if center.get('status') == 'verified' and (
                not _number(center.get('max_offset_m')) or
                not _number(center.get('geometry_error_m')) or
                not _number(center.get('valid_until_s')) or
                not center.get('valid_scope') or not center.get('source')):
            result.append('verified_body_center_bound_metadata_incomplete')
        axis = self.config.get('task_axis') or {}
        if axis.get('status') == 'confirmed_startup_alignment' and (
                not axis.get('confirmation_source') or
                not isinstance(axis.get('task_forward_anchor'), list) or
                len(axis['task_forward_anchor']) != 3):
            result.append('confirmed_task_axis_vector_missing')
        return result

    def _task_from_pose(self, spec, pose, *, epoch):
        if self.task is not None and self.task_reference_epoch == pose['reference_epoch']:
            return self.task
        if (self.task_reference_epoch is not None and
                self.task_reference_epoch != pose['reference_epoch']):
            raise ValueError('pose_reference_epoch_changed_requires_new_ground_anchor')
        floor = self.config['floor_reference']
        axis = self.config['task_axis']
        camera = np.asarray(pose['T_anchor_camera'], dtype=float)
        rgb_depth = np.asarray(spec['rgb_from_depth']['matrix'], dtype=float)
        t_anchor_ground = np.asarray(spec['camera_to_world']['anchor_ground_matrix'],
                                     dtype=float)
        if (t_anchor_ground.shape != (4, 4) or not np.isfinite(t_anchor_ground).all()
                or abs(np.linalg.det(t_anchor_ground[:3, :3])) < .9):
            raise ValueError('已核地面锚变换无效')
        up = t_anchor_ground[:3, 1]
        up = up / np.linalg.norm(up)
        forward = np.asarray(axis['task_forward_anchor'], dtype=float)
        if forward.shape != (3,) or not np.isfinite(forward).all():
            raise ValueError('起步任务方向无效')
        relocation = pose.get('relocalization') or {}
        if relocation.get('status') == 'verified':
            old_from_new = np.asarray(relocation['T_old_anchor_new_anchor'], dtype=float)
            forward = np.linalg.inv(old_from_new)[:3, :3] @ forward
        forward -= up * np.dot(up, forward)
        if np.linalg.norm(forward) < .9:
            raise ValueError('起步任务方向不在地面内')
        forward = forward / np.linalg.norm(forward)
        camera_pos = (camera @ rgb_depth)[:3, 3]
        ground_origin = t_anchor_ground[:3, 3]
        foot = camera_pos - up * np.dot(camera_pos - ground_origin, up)
        scope = self.config['scope']
        cell = scope['cell_m']
        bound = self.config['center_bound']
        radius = math.hypot((self.body['width_m'] + 2 * self.body['clearance_m']) / 2,
                            (self.body['depth_m'] + 2 * self.body['clearance_m']) / 2)
        radius += bound['max_offset_m'] + bound['geometry_error_m']
        span = max(abs(scope['left_m']), abs(scope['right_m']))
        outer = math.ceil((span + radius + cell) / cell) * cell
        near = -math.ceil((radius + cell) / cell) * cell
        far = math.ceil((scope['far_m'] + radius + cell) / cell) * cell
        map_scope = {'x_min_m': -outer, 'x_max_m': outer,
                     'z_min_m': near, 'z_max_m': far,
                     'cell_m': cell, 'source': '当前佩戴检查窗任务投影',
                     'cell_source': scope['cell_source']}
        validity = floor['ground_validity']
        task = {'map_scope': map_scope, 'origin_anchor_m': foot.tolist(),
            'task_forward_anchor': forward.tolist(),
            'task_forward_source': (axis['confirmation_source'] +
                (' + ' + relocation['source'] if relocation.get('status') == 'verified'
                 else '')),
            'task_axis_locked': True, 'ground_up_anchor': up.tolist(),
            'ground_up_source': floor['camera_to_world']['source'],
            'ground_up_tolerance_deg': 2.,
            'goal_center_xz_m': [0., scope['far_m']],
            'goal_source': '从当前任务轴和已核观察范围派生',
            'forward_continuation_m': self.config['forward_continuation']['distance_m'],
            'forward_continuation_source': self.config['forward_continuation']['source'],
            'task_id': f"{spec['session_id']}:epoch{epoch}:local",
            'reference_epoch': pose['reference_epoch'],
            'static_floor_ttl_s': floor.get('static_floor_ttl_s', .5),
            'static_floor_ttl_source': floor.get('static_floor_ttl_source',
                '未启用受控场景时仅原帧500毫秒'),
            'static_floor_scope': 'controlled_single_chair',
            'static_floor_bounds_xz_m': [validity['x_min_m'], validity['x_max_m'],
                                          validity['z_near_m'], validity['z_far_m']],
            'static_floor_bounds_source': validity['source'],
            'max_pose_step_m': 1.5, 'max_pose_turn_deg': 30,
            'pose_jump_source': '当前开发有界位姿门'}
        if self.fixture_mode and axis.get('synthetic_task_origin_anchor_m') is not None:
            origin = axis['synthetic_task_origin_anchor_m']
            chosen_map = axis.get('synthetic_map_scope')
            if (not isinstance(origin, list) or len(origin) != 3 or
                    not all(_number(value) for value in origin) or
                    not isinstance(chosen_map, dict) or
                    not axis.get('synthetic_reference_source')):
                raise ValueError('合成任务原点或有限图缺明示来源')
            task['origin_anchor_m'] = origin
            task['map_scope'] = chosen_map
            task['task_source'] = axis['synthetic_reference_source']
        scene = self.config.get('scene_control') or {}
        limits = self.config.get('scene_static_limits') or {}
        if scene.get('status') == 'verified':
            task.update(static_free_ttl_s=limits.get('static_free_ttl_s'),
                static_free_ttl_source=limits.get('static_free_ttl_source'),
                static_free_bounds_xz_m=scene.get('bounds_xz_m'),
                static_free_bounds_source=scene.get('source'),
                static_structure_ttl_s=limits.get('static_structure_ttl_s'),
                static_structure_ttl_source=limits.get('static_structure_ttl_source'))
        _, mapping, translation = self.bypass._axes(spec, pose, task)
        if spec['scope'].get('moving_query') is not None and scene.get('status') == 'verified':
            raw_bounds = scene['bounds_xz_m']
            raw_corners = np.asarray([(x, z) for x in
                (raw_bounds[0], raw_bounds[1]) for z in
                (raw_bounds[2], raw_bounds[3])], dtype=float)
            scene_task = (mapping @ raw_corners.T).T + translation
            scene_bounds = [float(scene_task[:, 0].min()),
                            float(scene_task[:, 0].max()),
                            float(scene_task[:, 1].min()),
                            float(scene_task[:, 1].max())]
            task['static_free_bounds_xz_m'] = scene_bounds
            # 固定受控场景有限图保留所有原格和疑点身份；移动镜头只平移查询窗。
            task['map_scope'] = {**map_scope,
                'x_min_m': math.floor((scene_bounds[0] - radius - cell) / cell) * cell,
                'x_max_m': math.ceil((scene_bounds[1] + radius + cell) / cell) * cell,
                'z_min_m': math.floor((scene_bounds[2] - radius - cell) / cell) * cell,
                'z_max_m': math.ceil((scene_bounds[3] + radius + cell) / cell) * cell,
                'source': '本次受控单椅固定物理范围；每格仍须原Z16正证'}
            self.bypass.engine.grid_shape(task)
        corners = np.asarray([(x, z) for x in
            (validity['x_min_m'], validity['x_max_m']) for z in
            (validity['z_near_m'], validity['z_far_m'])], dtype=float)
        projected = (mapping @ corners.T).T + translation
        task['static_floor_bounds_xz_m'] = [float(projected[:,0].min()),
            float(projected[:,0].max()), float(projected[:,1].min()),
            float(projected[:,1].max())]
        task['seed_floor_bounds_xz_m'] = list(task['static_floor_bounds_xz_m'])
        if spec['scope'].get('moving_query') is not None and scene.get('status') == 'verified':
            task['static_floor_bounds_xz_m'] = list(task['static_free_bounds_xz_m'])
            task['static_floor_bounds_source'] = (
                scene['source'] + '；新地面格仅由相邻两帧原Z16射线确认')
        if self.fixture_mode and axis.get('synthetic_static_floor_bounds_xz_m') is not None:
            bounds = axis['synthetic_static_floor_bounds_xz_m']
            if (not isinstance(bounds, list) or len(bounds) != 4 or
                    not all(_number(value) for value in bounds) or
                    not axis.get('synthetic_reference_source')):
                raise ValueError('合成地面有界图缺明示来源')
            task['static_floor_bounds_xz_m'] = bounds
            task['static_floor_bounds_source'] = axis['synthetic_reference_source']
        self.task, self.task_reference_epoch = task, pose['reference_epoch']
        self.t_anchor_ground = t_anchor_ground
        self.obstacles.reset()
        self.armed = False
        self.goal_obstacle_id = None
        self.locked_goal_z_m = None
        self.last_authorized_side = None
        self.last_verified_side = None
        self.initial_bypass_stable = False
        return task

    def _initial_circle_covered(self, task, center, radius, now_s, *, allow_static=False):
        grid = task['map_scope']
        cell = grid['cell_m']
        cols = round((grid['x_max_m'] - grid['x_min_m']) / cell)
        rows = round((grid['z_max_m'] - grid['z_min_m']) / cell)
        states = np.full((rows, cols), '未知', dtype='<U3')
        for (row, col), item in self.bypass.cells.items():
            static_valid = (allow_static and
                item.get('support_kind') == 'controlled_static_free_memory' and
                item.get('static_free_source_frame_id') and
                _number(item.get('static_free_expires_at_s')) and
                now_s < item['static_free_expires_at_s'])
            if (0 <= row < rows and 0 <= col < cols and
                    item.get('state') == '已观测' and
                    _number(item.get('expires_at_s')) and
                    item['expires_at_s'] > now_s and
                    item.get('floor_source_frame_id') and
                    (item.get('dynamic_source_frame_id') or static_valid)):
                states[row, col] = '已观测'
        visited = set()
        status, _ = self.bypass.engine.sweep(center, center, states, grid,
                                             radius, radius, visited)
        return status == '已观测' and bool(visited)

    def _floor_gap_in_region(self, task, region, now_s):
        """只认任务格确实缺地面原证；上方缺证不能误叫低头。"""
        grid = task['map_scope']
        cell = grid['cell_m']
        c0 = max(0, math.floor((region[0] - grid['x_min_m']) / cell))
        c1 = min(round((grid['x_max_m'] - grid['x_min_m']) / cell) - 1,
                 math.ceil((region[1] - grid['x_min_m']) / cell) - 1)
        r0 = max(0, math.floor((region[2] - grid['z_min_m']) / cell))
        r1 = min(round((grid['z_max_m'] - grid['z_min_m']) / cell) - 1,
                 math.ceil((region[3] - grid['z_min_m']) / cell) - 1)
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                record = self.bypass.cells.get((row, col)) or {}
                if (record.get('state') != '受阻' and
                        not record.get('current_known_chair_occlusion') and
                        (not record.get('floor_source_frame_id') or
                         not _number(record.get('floor_expires_at_s')) or
                         record['floor_expires_at_s'] <= now_s)):
                    return True
        return False

    def _new_front_unknown(self, task, start, radius, budget, now_s, side=None):
        """只查下一步新进入身体包络的未知格，脚下旧缺口不算迫近。"""
        grid = task['map_scope']
        rows, cols = self.bypass.engine.grid_shape(task)
        geometry = np.full((rows, cols), '已观测', dtype='<U3')
        states = np.full((rows, cols), '未知', dtype='<U3')
        for key, item in self.bypass.cells.items():
            row, col = key
            if (0 <= row < rows and 0 <= col < cols and
                    _number(item.get('expires_at_s')) and
                    now_s < item['expires_at_s'] and
                    item.get('state') in ('已观测', '受阻')):
                states[key] = item['state']
        current = set()
        self.bypass.engine.sweep(start, start, geometry, grid,
                                 radius, radius, current)
        direction = np.array([0., 1.])
        if side in self.bypass.locked_paths:
            path = self.bypass.locked_paths[side].get('path') or []
            for point in path:
                delta = np.asarray(point, dtype=float) - np.asarray(start)
                if np.linalg.norm(delta) > grid['cell_m']:
                    direction = delta / np.linalg.norm(delta)
                    break
        cell = grid['cell_m']
        for distance in np.arange(cell, budget + cell * .5, cell):
            target = tuple(np.asarray(start) + direction * distance)
            visited = set()
            self.bypass.engine.sweep(start, target, geometry, grid,
                                     radius, radius, visited)
            if any(states[key] == '未知' for key in visited - current):
                return max(0., float(distance - cell))
        return None

    def _motion_and_look(self, frame, spec, pose, task, start, radius, bypass,
                         obstacle, scene_control, *, observed_ns, now_ns):
        """只从同任务新位姿给保守移动下界；静止仅用于原地补看。"""
        source_ref = f"{frame.session_id}:epoch{spec['source_epoch']}:{frame.frame_id}"
        fact = {'state': 'unknown', 'head_turn_only': False,
            'source_ref': source_ref,
            'valid_until_mono_ms': observed_ns // 1_000_000 + 500}
        if (task is None or start is None or not _number(radius) or
                scene_control is None or pose.get('tracking') != 'tracking' or
                now_ns >= observed_ns + 500_000_000):
            self.motion_history.clear()
            self.motion_key = None
            return fact, None
        center = self.config.get('center_bound') or {}
        if (center.get('status') != 'verified' or
                not _number(center.get('max_offset_m')) or
                not _number(center.get('geometry_error_m'))):
            self.motion_history.clear()
            self.motion_key = None
            return fact, None
        uncertainty = center['max_offset_m'] + center['geometry_error_m']
        key = (frame.session_id, spec['source_epoch'], pose.get('reference_epoch'),
               task.get('task_id'), scene_control.get('id'))
        if key != self.motion_key:
            self.motion_history.clear()
            self.motion_key = key
        forward = np.asarray(task['task_forward_anchor'], dtype=float)
        up = np.asarray(task['ground_up_anchor'], dtype=float)
        camera_axis = np.asarray(pose['T_anchor_camera'], dtype=float)[:3, 2]
        camera_axis -= up * float(np.dot(up, camera_axis))
        axis_norm = float(np.linalg.norm(camera_axis))
        if axis_norm < .3:
            return fact, None
        camera_axis /= axis_norm
        if self.motion_history and observed_ns <= self.motion_history[-1]['observed_ns']:
            return fact, None
        self.motion_history.append({'observed_ns': observed_ns,
            'x': float(start[0]), 'z': float(start[1]),
            'heading': camera_axis, 'source_ref': source_ref})
        while (self.motion_history and
                observed_ns - self.motion_history[0]['observed_ns'] > 1_500_000_000):
            self.motion_history.popleft()
        fact.update(position_source_ref=source_ref,
            pose_epoch=pose['reference_epoch'],
            body_center_z_m=float(start[1] - uncertainty),
            body_center_z_kind='camera_foot_minus_verified_center_bound',
            body_center_uncertainty_m=uncertainty)
        if len(self.motion_history) < 3:
            return fact, None
        first = self.motion_history[0]
        elapsed_s = (observed_ns - first['observed_ns']) / 1e9
        displacement = math.hypot(float(start[0]) - first['x'],
                                  float(start[1]) - first['z'])
        forward_delta = float(start[1]) - first['z']
        turn = math.degrees(math.acos(float(np.clip(
            np.dot(first['heading'], camera_axis), -1, 1))))
        steps = [b['z'] - a['z'] for a, b in
                 zip(self.motion_history, list(self.motion_history)[1:])]
        if (elapsed_s >= .7 and displacement <= .02 and turn <= 4.):
            fact['state'] = 'standing'
            fact['source'] = '本轮连续位姿0.7秒稳定候选；仅原地补看，不作身体精确定位'
        elif (elapsed_s >= .3 and forward_delta > 2 * uncertainty + .08 and
                sum(step > .02 for step in steps) >= 2):
            fact['state'] = 'moving'
            fact['source'] = '首尾镜头垂足前进超过两端体心几何界及8厘米；同任务连续位姿'
        elif turn > 6. and displacement <= 2 * uncertainty:
            fact['head_turn_only'] = True
        selected = (self.guidance_side if obstacle and
                    obstacle.get('id') == self.guidance_obstacle_id else None)
        sides = (selected,) if selected else ('left', 'right')
        unknown = []
        for side in sides:
            for item in (bypass.get(side) or {}).get('missing', []):
                region = item.get('xz_range_m')
                if (item.get('reason') == 'unobserved_cells' and
                        isinstance(region, list) and len(region) == 4 and
                        all(_number(v) for v in region) and
                        region[2] > start[1] + radius +
                            task['map_scope']['cell_m'] / 2 and
                        (selected or region[0] <= start[0] + radius and
                         region[1] >= start[0] - radius)):
                    unknown.append((max(0., region[2] - start[1] - radius),
                                    side, item.get('segment'), region))
        if unknown:
            _, side, segment, region = min(unknown)
            budget = self.config['forward_continuation']['distance_m']
            distance = (self._new_front_unknown(task, start, radius, budget,
                now_ns / 1e9, side=selected) if fact['state'] == 'moving' else None)
            if distance is not None:
                fact.update(distance_to_unknown_m=distance,
                    stop_budget_m=budget,
                    stop_budget_source='受控短试前缘新格触发距离，非现场制动实测',
                    approaching_unknown=True)
            safe_here = (fact['state'] == 'standing' and
                self._initial_circle_covered(task, start, radius,
                    now_ns / 1e9, allow_static=True))
            if (safe_here and segment == 'approach' and
                    region[2] <= start[1] + self.config['scope']['far_m'] and
                    self._floor_gap_in_region(task, region, now_ns / 1e9)):
                return fact, {'action': 'look_down', 'safe_from_here': True,
                    'missing_segment': segment, 'source_ref': source_ref,
                    'valid_until_mono_ms': fact['valid_until_mono_ms']}
        return fact, None

    def _completion_fact(self, frame, spec, pose, task, start, radius, scene,
                         rear, motion, checked, *, observed_ns, now_ns):
        """原后缘、身体下界和当前位置完整接续都齐才给一次完成候选。"""
        first = self.guidance_start or {}
        now_s = now_ns / 1e9
        if (not isinstance(rear, dict) or
                rear.get('status') != 'rear_and_cross_section_observed' or
                not _number(rear.get('valid_until_s')) or
                now_s >= rear['valid_until_s'] or
                not scene or not task or start is None or not _number(radius) or
                self.guidance_side not in ('left', 'right') or
                first.get('task_id') != task.get('task_id') or
                first.get('pose_epoch') != pose.get('reference_epoch') or
                motion.get('position_source_ref') is None or
                not _number(rear.get('rear_z_upper_m'))):
            return None
        body_radius = math.hypot((self.body['width_m']+2*self.body['clearance_m'])/2,
            (self.body['depth_m']+2*self.body['clearance_m'])/2)
        uncertainty = (self.config['center_bound']['max_offset_m'] +
                       self.config['center_bound']['geometry_error_m'])
        lower = float(start[1]-uncertainty)
        if (lower-body_radius <= rear['rear_z_upper_m'] or
                lower-first['camera_foot_z_upper_m'] <= .05):
            return None
        grid = task['map_scope']
        rows, cols = self.bypass.engine.grid_shape(task)
        states = np.full((rows, cols), '未知', dtype='<U3')
        for key, item in self.bypass.cells.items():
            if (item.get('state') == '已观测' and
                    _number(item.get('expires_at_s')) and
                    now_s < item['expires_at_s'] and
                    item.get('floor_source_frame_id') and
                    (item.get('dynamic_source_frame_id') or
                     item.get('static_free_source_frame_id'))):
                states[key] = '已观测'
            elif item.get('state') == '受阻':
                states[key] = '受阻'
        visited = set()
        target = (float(start[0]), float(start[1]+task['forward_continuation_m']))
        status, _ = self.bypass.engine.sweep(start, target, states, grid,
                                              radius, radius, visited)
        if status != '已观测' or not visited or checked is None:
            return None
        current_positive = sum(self.bypass.cells[key].get('source_frame_id') ==
                               frame.frame_id for key in visited)
        current_veto = False
        if checked.get('schema') == 'checked-spatial-endpoints.v1':
            raw = checked['result']
            if 'sampled_ray_counts' not in raw:
                return None
            _, mapping, translation = self.bypass._axes(spec, pose, task)
            inverse = np.linalg.inv(mapping)
            shape = (rows, cols)
            rays = np.asarray(raw['sampled_ray_counts'], dtype=np.int32) >= 1
            layers = _target_subcell_layers(
                np.moveaxis(rays, 0, -1).reshape(rays.shape[1],
                    rays.shape[2]*3, rays.shape[0]),
                spec['scope'], grid, shape, inverse, translation)
            current_positive = sum(bool(np.any(layers[key])) for key in visited)
            occupied = np.asarray(raw['obstacle_returns'], dtype=np.int32)
            low = np.asarray(raw['negative_ground_returns'], dtype=np.int32)
            veto = _target_occupied_mask((occupied > 0) | (low > 0),
                spec['scope'], grid, shape, inverse, translation)
            current_veto = any(bool(veto[key]) for key in visited)
        if not current_positive or current_veto:
            return None
        cells = []
        for row, col in sorted(visited):
            item = self.bypass.cells[row, col]
            cells.append({'row': row, 'col': col,
                'floor_source_frame_id': item['floor_source_frame_id'],
                'dynamic_source_frame_id': item.get('dynamic_source_frame_id'),
                'static_free_source_frame_id': item.get('static_free_source_frame_id'),
                'static_free_expires_at_s': item.get('static_free_expires_at_s'),
                'expires_at_s': item['expires_at_s']})
        if spec['evaluation_mode'] == 'live':
            try:
                now_wall_ms = wall_mono_now_ms(frame, spec['global_time_bridge'],
                    observed_ns=observed_ns, now_ns=now_ns,
                    boot_id=spec['boot_id'], session=frame.session_id,
                    epoch=spec['source_epoch'])
            except ValueError:
                return None
            pose_expiry_s = now_s + (pose['valid_until_ms']-now_wall_ms)/1000
        else:
            pose_expiry_s = (observed_ns / 1e9 +
                (pose['valid_until_ms']-spec['sdk_timestamp_ms'])/1000)
        if pose_expiry_s <= now_s:
            return None
        expiry_s = min([rear['valid_until_s'], scene['valid_until_s'],
                        self.config['center_bound']['valid_until_s'],
                        observed_ns / 1e9 + .5,
                        pose_expiry_s] +
                       [item['expires_at_s'] for item in cells])
        if expiry_s <= now_s:
            return None
        source_ref = motion['position_source_ref']
        return {'obstacle_id': self.guidance_obstacle_id,
            'side': self.guidance_side, 'scene_id': scene['id'],
            'body_center_z_m': lower,
            'body_center_z_kind': 'camera_foot_minus_verified_center_bound',
            'body_radius_m': body_radius,
            'obstacle_rear_z_m': rear['rear_z_upper_m'],
            'valid_until_mono_ms': math.floor(expiry_s*1000),
            'obstacle_relation': {'obstacle_id': self.guidance_obstacle_id,
                'reference_epoch': pose['reference_epoch'],
                'source_frame_id': frame.frame_id,
                'rear_z_m': rear['rear_z_upper_m'],
                'rear_source_frame_ids': rear['rear_source_frame_ids'],
                'rear_raw_sha256': rear['rear_raw_sha256'],
                'rear_valid_until_s': rear['valid_until_s']},
            'progress_certificate': {'task_id': task['task_id'],
                'obstacle_id': self.guidance_obstacle_id,
                'pose_epoch': pose['reference_epoch'],
                'start_position_source_ref': first['source_ref'],
                'current_position_source_ref': source_ref,
                'samples': [
                    {'source_ref': first['source_ref'],
                     'observed_mono_ms': first['observed_mono_ms'],
                     'body_center_z_m': first['camera_foot_z_upper_m']},
                    {'source_ref': source_ref,
                     'observed_mono_ms': observed_ns // 1_000_000,
                     'body_center_z_m': lower}]},
            'connected_passage_certificate': {
                'status': 'certified_observed',
                'current_revalidation': {'source_frame_id': frame.frame_id,
                    'raw_depth_sha256': checked['depth_sha256'],
                    'sampled_original_ray_hits_on_old_cells': int(current_positive),
                    'no_new_static_free': True},
                'source_frame_ids': sorted({frame.frame_id} |
                    {item['floor_source_frame_id'] for item in cells} |
                    {item.get('static_free_source_frame_id') for item in cells
                     if item.get('static_free_source_frame_id')}),
                'swept_cells': cells, 'missing': [],
                'earliest_expiry_s': expiry_s}}

    @staticmethod
    def _unknown_bypass(spec, missing):
        side = lambda name: {'status': 'unknown', 'segments': {}, 'certificate': None,
                             'missing': [{'side': name, 'segment': 'all', 'reason': reason}
                                         for reason in missing]}
        return {'schema': 'local-bypass-evidence.v1', 'status': 'unknown',
            'session_id': spec['session_id'], 'source_epoch': spec['source_epoch'],
            'source_frame_id': spec['source_frame_id'], 'sequence': spec['frame_number'],
            'boot_id': spec['boot_id'], 'sdk_clock_domain': spec['sdk_timestamp_domain'],
            'deadline_clock_domain': 'host_monotonic_same_boot',
            'observed_at_monotonic_s': spec['frame_monotonic_s'],
            'source_valid_until_monotonic_s': spec['frame_monotonic_s'] + .5,
            'valid_until_monotonic_s': None, 'coordinate_frame': 'task_ground_x_left_z_forward',
            'reference_epoch': (spec.get('reference_epoch') or None),
            'left': side('left'), 'right': side('right'),
            'movement_permission': False, 'revoke_previous': True,
            'reason': '；'.join(missing),
            'evidence_type': ('synthetic_fixture' if
                spec.get('evaluation_mode') == 'offline_replay' else
                'saved_or_live_depth')}

    def _scene_control(self, spec, now_s):
        scene = self.config.get('scene_control') or {}
        if scene.get('status') != 'verified':
            return None
        limits = self.config.get('scene_static_limits') or {}
        if (scene.get('schema') != 'controlled-single-chair.v1' or
                scene.get('source_kind') != 'verified_controlled_static_single_chair' or
                (not self.fixture_mode and
                 scene.get('bounds_coordinate_frame') != 'fixed_ground_G_xz_m') or
                not scene.get('id') or not scene.get('source') or
                scene.get('session_id') != spec['session_id'] or
                scene.get('source_epoch') != spec['source_epoch'] or
                scene.get('boot_id') != spec['boot_id'] or
                scene.get('no_other_movers_verified') is not True or
                scene.get('chair_stationary_verified') is not True or
                scene.get('single_obstacle_binding') != 'first_verified_complete_extent' or
                not isinstance(scene.get('bounds_xz_m'), list) or
                len(scene['bounds_xz_m']) != 4 or
                not all(_number(x) for x in scene['bounds_xz_m']) or
                not _number(scene.get('declared_at_s')) or
                not _number(scene.get('valid_until_s')) or
                not scene['declared_at_s'] <= now_s < scene['valid_until_s'] or
                limits.get('status') != 'verified' or
                not all(_number(limits.get(key)) and limits[key] > 0
                    for key in ('static_free_ttl_s', 'static_structure_ttl_s')) or
                not limits.get('static_free_ttl_source') or
                not limits.get('static_structure_ttl_source')):
            raise ValueError('controlled_scene_scope_or_ttl_unverified')
        if self.auto_floor_candidate is not None and not self.fixture_mode:
            polygon = np.asarray(scene.get('bounds_polygon_G_xz_m'), dtype=float)
            bounds = scene['bounds_xz_m']
            if (scene.get('id') != self.confirmed_scene_id or
                    polygon.shape != (4, 2) or not np.isfinite(polygon).all() or
                    abs(float(np.cross(polygon[1] - polygon[0],
                                       polygon[2] - polygon[1]))) < 1e-6 or
                    polygon[:, 0].min() < bounds[0] - 1e-6 or
                    polygon[:, 0].max() > bounds[1] + 1e-6 or
                    polygon[:, 1].min() < bounds[2] - 1e-6 or
                    polygon[:, 1].max() > bounds[3] + 1e-6):
                raise ValueError('controlled_scene_polygon_or_bounds_invalid')
        return {key: value for key, value in scene.items() if key != 'status'}

    @staticmethod
    def _bootstrap_frame_binding(frame, pose, depth_sha, epoch):
        return {'session_id': frame.session_id, 'source_epoch': epoch,
            'reference_epoch': pose['reference_epoch'],
            'source_capture': frame.source_capture,
            'source_frame_id': frame.frame_id,
            'depth_sha256': depth_sha,
            'sdk_clock_domain': frame.depth_clock,
            'depth_frame_number': frame.depth_frame_id,
            'rgb_frame_number': frame.rgb_frame_id,
            'rgb_sdk_timestamp_ms': frame.rgb_timestamp_ms,
            'depth_sdk_timestamp_ms': frame.depth_timestamp_ms,
            'T_anchor_rgb': pose['T_anchor_camera']}

    @staticmethod
    def _bootstrap_intrinsics(value):
        return {'width': value['width'], 'height': value['height'],
            'fx': value['fx'], 'fy': value['fy'],
            'cx': value.get('cx', value.get('ppx')),
            'cy': value.get('cy', value.get('ppy')),
            'distortion_model': value.get('distortion_model', value.get('model')),
            'coefficients': value.get('coefficients', value.get('coeffs')),
            'source': value.get('source', '本次启用SDK profile')}

    def _try_auto_bootstrap(self, frame, depth_path, pose, *, epoch, boot_id,
                            startup_confirmed, now_s):
        """正常live已启动时从保存原帧提候选；任何不确定都继续等待观察。"""
        floor = self.config.get('floor_reference') or {}
        axis = self.config.get('task_axis') or {}
        if floor.get('status') == 'verified':
            return
        if (not startup_confirmed or pose.get('tracking') != 'tracking' or
                pose.get('evidence_mode') != 'live' or
                not isinstance(pose.get('reference_epoch'), int) or
                not Path(depth_path).is_file()):
            return
        scene = self.config.get('scene_control') or {}
        limits = self.config.get('scene_static_limits') or {}
        scene_verified = (scene.get('status') == 'verified' and
            scene.get('bounds_coordinate_frame') == 'fixed_ground_G_xz_m' and
            scene.get('session_id') == frame.session_id and
            scene.get('source_epoch') == epoch and
            scene.get('boot_id') == boot_id and
            scene.get('no_other_movers_verified') is True and
            scene.get('chair_stationary_verified') is True and
            _number(scene.get('valid_until_s')) and now_s < scene['valid_until_s'])
        if self.auto_floor_candidate is not None:
            return
        # 失败后只按新帧节流重试；四次以上不永久关闭本轮初始化。
        retry_interval_s = 2. if self.auto_bootstrap_attempts >= 4 else .5
        if now_s - self.auto_bootstrap_last_attempt_s < retry_interval_s:
            return
        depth_sha = hashlib.sha256(Path(depth_path).read_bytes()).hexdigest()
        binding = self._bootstrap_frame_binding(frame, pose, depth_sha, epoch)
        current = {'path': Path(depth_path), 'frame': frame,
                   'pose': dict(pose), 'binding': binding, 'sha': depth_sha,
                   'boot_id': boot_id, 'epoch': epoch}
        start = self.auto_bootstrap_start
        if (start is None or start['frame'].session_id != frame.session_id or
                start['epoch'] != epoch or start['boot_id'] != boot_id or
                start['pose']['reference_epoch'] != pose['reference_epoch'] or
                start['frame'].source_capture != frame.source_capture):
            self.auto_bootstrap_start = current
        first = self.auto_bootstrap_first
        if (first is None or first['frame'].session_id != frame.session_id or
                first['epoch'] != epoch or first['boot_id'] != boot_id or
                first['pose']['reference_epoch'] != pose['reference_epoch'] or
                first['frame'].source_capture != frame.source_capture or
                first['frame'].stream_id != frame.stream_id or
                first['frame'].depth_clock != frame.depth_clock or
                first['frame'].depth_frame_id >= frame.depth_frame_id):
            self.auto_bootstrap_first = current
            return
        first_t = np.asarray(first['pose']['T_anchor_camera'], dtype=float)
        current_t = np.asarray(pose['T_anchor_camera'], dtype=float)
        translation = float(np.linalg.norm(first_t[:3, 3] - current_t[:3, 3]))
        relative = first_t[:3, :3].T @ current_t[:3, :3]
        turn = math.degrees(math.acos(float(np.clip((np.trace(relative)-1)/2,-1,1))))
        if translation < .12 and turn < 4.:
            return
        self.auto_bootstrap_last_attempt_s = now_s
        self.auto_bootstrap_attempts += 1
        calibration = frame.calibration
        first_cal = first['frame'].calibration
        if (calibration.get('device_serial') != first_cal.get('device_serial') or
                calibration.get('depth_intrinsics_sha256') !=
                    first_cal.get('depth_intrinsics_sha256') or
                calibration.get('color_intrinsics_sha256') !=
                    first_cal.get('color_intrinsics_sha256') or
                calibration.get('depth_to_color_matrix') !=
                    first_cal.get('depth_to_color_matrix')):
            self.auto_bootstrap_first = current
            return
        start_cal = self.auto_bootstrap_start['frame'].calibration
        if (start_cal.get('device_serial') != calibration.get('device_serial') or
                start_cal.get('depth_intrinsics_sha256') !=
                    calibration.get('depth_intrinsics_sha256') or
                start_cal.get('color_intrinsics_sha256') !=
                    calibration.get('color_intrinsics_sha256') or
                start_cal.get('depth_to_color_matrix') !=
                    calibration.get('depth_to_color_matrix')):
            self.auto_bootstrap_error = '起步源SDK profile已变化，需重新开始'
            return
        context = {'session_id': frame.session_id, 'source_epoch': epoch,
            'reference_epoch': pose['reference_epoch'], 'boot_id': boot_id,
            'device_serial': calibration.get('device_serial'),
            'first_frame_id': first['frame'].frame_id,
            'second_frame_id': frame.frame_id,
            'source_capture': frame.source_capture, 'evidence_mode': 'live',
            'scope': self.config['scope'],
            'controlled_classroom_floor_confirmed': scene_verified,
            'first_frame_binding': first['binding'],
            'second_frame_binding': binding,
            'scene_floor_ttl_s': limits.get('static_free_ttl_s') if
                scene_verified and limits.get('status') == 'verified' else None,
            'scene_floor_ttl_source': limits.get('static_free_ttl_source')}
        try:
            result = derive_auto_floor_and_axis(first['path'], depth_path,
                depth_intrinsics=self._bootstrap_intrinsics(calibration['depth']),
                color_intrinsics=self._bootstrap_intrinsics(calibration['color']),
                scale_m=calibration['depth_scale_m'],
                T_anchor_rgb_first=first['pose']['T_anchor_camera'],
                T_anchor_rgb_second=pose['T_anchor_camera'],
                T_rgb_depth=calibration['depth_to_color_matrix'],
                context=context, startup_confirmed=True)
        except (ValueError, KeyError, TypeError, OSError) as error:
            self.auto_bootstrap_error = str(error)
            # 首个地面拟合视角可换，起步前向仍锁最初可信位姿。
            self.auto_bootstrap_first = current
            return
        start_pose = np.asarray(self.auto_bootstrap_start['pose']['T_anchor_camera'], dtype=float)
        ground_anchor = np.asarray(result['floor_reference']['T_anchor_ground'], dtype=float)
        up = ground_anchor[:3, 1]
        forward = start_pose[:3, 2] - up * float(np.dot(up, start_pose[:3, 2]))
        norm = float(np.linalg.norm(forward))
        if norm < .3:
            self.auto_bootstrap_error = '起步光轴无法投到本轮地面'
            return
        forward /= norm
        result['task_axis']['task_forward_anchor'] = forward.tolist()
        result['task_axis']['confirmation_source'] = '可信开始时首帧光轴投到本轮实测G并锁定'
        result['task_axis']['start_source_frame_id'] = self.auto_bootstrap_start['frame'].frame_id
        # 有限工作域以锁定的起步视角建，地面ROI变化不重定义任务方向。
        anchor_from_ground = np.linalg.inv(ground_anchor)
        start_ground = (anchor_from_ground @ start_pose @
                        np.asarray(start_cal['depth_to_color_matrix'], dtype=float))
        foot = start_ground[:3, 3]
        direction = anchor_from_ground[:3, :3] @ forward
        direction[1] = 0.
        direction /= np.linalg.norm(direction)
        left = np.array([direction[2], 0., -direction[0]])
        result['work_domain']['start_foot_G_xz_m'] = [float(foot[0]), float(foot[2])]
        result['work_domain']['start_forward_G_xz'] = [float(direction[0]), float(direction[2])]
        result['work_domain']['start_left_G_xz'] = [float(left[0]), float(left[2])]
        scope = self.config['scope']
        corners = np.asarray([foot + left * x + direction * z for x in
            (scope['left_m'], scope['right_m']) for z in
            (scope['near_m'], scope['far_m'])])
        result['work_domain']['bounds_xz_m'] = [float(corners[:, 0].min()),
            float(corners[:, 0].max()), float(corners[:, 2].min()),
            float(corners[:, 2].max())]
        result['work_domain']['polygon_xz_m'] = corners[:, (0, 2)].tolist()
        # 静态许可范围必须在旋转的起步矩形内，不能把外包AABB当作已核区域。
        half_width = (scope['right_m'] - scope['left_m']) / 2
        half_length = (scope['far_m'] - scope['near_m']) / 2
        center = foot + left * (scope['right_m'] + scope['left_m']) / 2 + \
            direction * (scope['far_m'] + scope['near_m']) / 2
        c, s = abs(float(direction[2])), abs(float(direction[0]))
        hx, hz = half_width, half_length
        shrink = max((c * hx + s * hz) / half_width,
                     (s * hx + c * hz) / half_length)
        hx, hz = hx / shrink, hz / shrink
        result['work_domain']['safe_inner_bounds_xz_m'] = [
            float(center[0] - hx), float(center[0] + hx),
            float(center[2] - hz), float(center[2] + hz)]
        self.auto_floor_candidate = result
        path = Path(depth_path).parent / 'auto-floor-candidate.json'
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                             encoding='utf-8')
        temporary.replace(path)
        self.config = {**self.config,
            'floor_reference': result['floor_reference'],
            'task_axis': result['task_axis']}
        self.auto_bootstrap_first = None
        self.auto_bootstrap_error = None
        self.bypass.reset()
        self.obstacles.reset()
        self.task = self.t_anchor_ground = None
        self.armed = False
        self.last_verified_side = self.last_authorized_side = None
        self.initial_bypass_stable = False

    def _spec(self, frame, depth_path, *, observed_ns, now_ns, boot_id, source_epoch,
              bridge, fixture=False):
        floor = self.config['floor_reference']
        calibration = frame.calibration
        relocation = getattr(self, '_current_relocation', None) or {}
        old_anchor_ground = floor.get('T_anchor_ground')
        current_anchor_ground = old_anchor_ground
        if relocation.get('status') == 'verified' and old_anchor_ground is not None:
            old_from_new = np.asarray(relocation['T_old_anchor_new_anchor'], dtype=float)
            current_anchor_ground = (np.linalg.inv(old_from_new) @
                                     np.asarray(old_anchor_ground, dtype=float)).tolist()
        def as_check(value):
            value = value or {}
            return {'width': value.get('width'), 'height': value.get('height'),
                'fx': value.get('fx'), 'fy': value.get('fy'),
                'cx': value.get('cx', value.get('ppx')),
                'cy': value.get('cy', value.get('ppy')),
                'distortion_model': value.get('distortion_model', value.get('model')),
                'coefficients': value.get('coefficients', value.get('coeffs')),
                'source': value.get('source', '保存原内参；当前profile未核')}
        depth_intr = as_check(calibration.get('depth'))
        color_intr = as_check(calibration.get('color'))
        floor_tolerance = min(.04, self.config['scope']['cell_m'] / 2)
        error = (self.config.get('center_bound') or {}).get('geometry_error_m')
        holdout = floor.get('holdout_p95_m')
        difference = floor.get('height_difference_m')
        if fixture and _number(error) and error >= 0:
            contradiction_bound = 2 * floor_tolerance + error
            contradiction_source = '合成地面两倍原容差加合成几何误差；仅软件反例'
        elif (isinstance(holdout, list) and len(holdout) == 2 and
              all(_number(value) and value >= 0 for value in holdout) and
              _number(difference) and difference >= 0 and
              _number(error) and error >= 0):
            contradiction_bound = max(2 * floor_tolerance,
                2 * max(holdout) + difference + error)
            contradiction_source = '本次地面双ROI留出P95、高度差和已声明几何误差'
        else:
            contradiction_bound = None
            contradiction_source = None
        expand_ground = (not fixture or
            calibration.get('synthetic_fixed_ground_query') is True)
        scene = self.config.get('scene_control') or {}
        candidate_ground_bounds = (scene.get('bounds_xz_m') if expand_ground and
            scene.get('status') == 'verified' else None)
        matrix = calibration.get('depth_to_color_matrix')
        if matrix is None and isinstance(calibration.get('depth_to_color'), dict):
            ext = calibration['depth_to_color']
            if len(ext.get('rotation', [])) == 9 and len(ext.get('translation', [])) == 3:
                value = np.eye(4)
                value[:3,:3] = np.asarray(ext['rotation']).reshape(3,3,order='F')
                value[:3,3] = ext['translation']
                matrix = value.tolist()
        return {'schema': 'spatial-check-input.v1',
            'source_capture': frame.source_capture, 'stream_id': frame.stream_id,
            'source_epoch': source_epoch, 'source_frame_id': frame.frame_id,
            'frame_number': frame.depth_frame_id,
            'depth': {'png': depth_path.name, 'scale_m': calibration.get('depth_scale_m'),
                      'serial': calibration.get('device_serial'),
                      'source': '本轮D435i原生Z16'},
            'intrinsics': depth_intr, 'color_intrinsics': color_intr,
            'camera_to_world': ({**floor['camera_to_world'],
                'anchor_ground_matrix': current_anchor_ground,
                'anchor_ground_source': floor.get('source'),
                'source_anchor_ground_matrix': old_anchor_ground,
                'source_anchor_source_epoch': floor.get('source_epoch'),
                'source_anchor_reference_epoch': floor.get('reference_epoch'),
                'relocalization': relocation if relocation.get('status') == 'verified' else None,
                'verification_status': floor.get('status'),
                'verification_method': floor.get('verification_method'),
                'depth_sha256': floor.get('depth_sha256'),
                'ground_contradiction_bound_m': contradiction_bound,
                'ground_contradiction_source': contradiction_source,
                'ground_candidate_bounds_xz_m': candidate_ground_bounds,
                'ground_expansion_mode': ('controlled_connected_raw' if
                    candidate_ground_bounds is not None else None),
                **{key: floor.get(key) for key in ('session_id', 'source_epoch',
                    'reference_epoch', 'boot_id', 'device_serial',
                    'depth_intrinsics_sha256', 'color_intrinsics_sha256')}}
                if isinstance(floor.get('camera_to_world'), dict) else
                {'source': '佩戴地面标定待核', 'matrix': None}),
            'rgb_from_depth': {'matrix': matrix,
                'source_kind': 'synthetic_fixture' if fixture else 'sdk_current_profile',
                'source': '本轮启用D435i SDK profile',
                'version': (calibration.get('depth_intrinsics_sha256') or 'unverified')[:12],
                'device_serial': calibration.get('device_serial'),
                'session_id': frame.session_id,
                'depth_intrinsics_sha256': calibration.get('depth_intrinsics_sha256'),
                'color_intrinsics_sha256': calibration.get('color_intrinsics_sha256')},
            'scope': self.config['scope'], 'body': self.body,
            'frame_monotonic_s': observed_ns / 1e9,
            'evaluation_monotonic_s': now_ns / 1e9,
            'max_age_s': .5, 'max_age_source': '原观测500毫秒',
            'evaluation_mode': 'offline_replay' if fixture else 'live',
            'age_origin': 'offline_injected' if fixture else 'host_monotonic',
            'boot_id': boot_id, 'evaluation_boot_id': boot_id,
            'session_id': frame.session_id, 'evaluation_session_id': frame.session_id,
            'sdk_timestamp_ms': frame.depth_timestamp_ms,
            'sdk_timestamp_domain': frame.depth_clock,
            'global_time_bridge': bridge,
            'recording_context_id': (self.config.get('recording_context_id')
                                     if fixture else None),
            'source_boot_id_unknown': bool(fixture),
            'wearing_continuity': calibration.get('wearing_continuity'),
            'evidence_type': ('synthetic_first_hit_z16' if fixture else 'native_z16'),
            'body_profile_version': 'fixed_person_trial',
            'calibration_version': floor.get('version') or 'pending'}

    def process(self, frame, depth_path, *, observed_ns, now_ns, boot_id,
                source_epoch, bridge, clock_id, fixture=False, pose_override=None,
                startup_confirmed=False):
        if fixture != self.fixture_mode:
            raise ValueError('合成回放与生产Provider实例模式不一致')
        self.pending_sample_job = None
        bridge = bridge or {}
        if not isinstance(frame, Frame) or (bridge.get('session_id') and
                                           frame.session_id != bridge['session_id']):
            raise ValueError('本帧RGBD来源不一致')
        sdk_ok = (frame.calibration.get('session_id') == frame.session_id and
                  bool(frame.calibration.get('device_serial')) and
                  frame.depth_frame_id >= 0 and frame.rgb_frame_id >= 0)
        if fixture:
            now_wall_ms = None
            bridge_ok = (type(observed_ns) is int and type(now_ns) is int and
                         observed_ns <= now_ns < observed_ns + 500_000_000 and
                         isinstance(self.config.get('recording_context_id'), str) and
                         bool(self.config['recording_context_id']))
        else:
            try:
                now_wall_ms = wall_mono_now_ms(frame, bridge, observed_ns=observed_ns,
                    now_ns=now_ns, boot_id=boot_id, session=frame.session_id,
                    epoch=source_epoch)
                bridge_ok = True
            except ValueError:
                now_wall_ms, bridge_ok = None, False
        if pose_override is not None and bridge_ok:
            if (not isinstance(pose_override, dict) or
                    pose_override.get('frame_id') != frame.frame_id or
                    pose_override.get('session_id') != frame.session_id or
                    pose_override.get('stream_id') != frame.stream_id or
                    pose_override.get('rgb_frame_id') != frame.rgb_frame_id or
                    pose_override.get('depth_frame_id') != frame.depth_frame_id or
                    pose_override.get('clock') != frame.clock or
                    pose_override.get('source_epoch') != source_epoch or
                    pose_override.get('evidence_mode') != (
                        'offline_replay' if fixture else 'live') or
                    not _number(pose_override.get('valid_until_ms')) or
                    not fixture and now_wall_ms >= pose_override['valid_until_ms']):
                raise ValueError('快慢位姿来源不一致或过期')
            pose = pose_override
        else:
            pose = (self.tracker.update(frame, now_ms=now_wall_ms) if bridge_ok else
                    {'tracking': 'lost', 'reason': 'global_time_bridge_missing',
                     'reference_epoch': self.tracker.epoch, 'revoke_previous': True})
        pose = dict(pose, source_epoch=source_epoch)
        self._current_relocation = pose.get('relocalization')
        changed = self._reload_config(frame=frame, epoch=source_epoch,
                                      pose=pose, boot_id=boot_id)
        if (not fixture and bridge_ok and sdk_ok and pose.get('tracking') == 'tracking'):
            self.last_live_context = {'session_id': frame.session_id,
                'source_epoch': source_epoch, 'reference_epoch': pose.get('reference_epoch'),
                'boot_id': boot_id, 'device_serial': frame.calibration.get('device_serial'),
                'depth_intrinsics_sha256': frame.calibration.get('depth_intrinsics_sha256'),
                'color_intrinsics_sha256': frame.calibration.get('color_intrinsics_sha256'),
                'depth_scale_m': frame.calibration.get('depth_scale_m'),
                'depth_to_color_matrix': frame.calibration.get('depth_to_color_matrix'),
                'source_frame_id': frame.frame_id,
                'observed_ns': observed_ns,
                'valid_until_ns': observed_ns + 500_000_000}
        else:
            self.last_live_context = None
        if not fixture and bridge_ok and sdk_ok and self.config_error is None:
            self._try_auto_bootstrap(frame, depth_path, pose, epoch=source_epoch,
                boot_id=boot_id, startup_confirmed=startup_confirmed,
                now_s=now_ns / 1e9)
        if not changed and not (self.config_error or '').startswith('candidate_config_invalid:'):
            self.config_error = self._binding_error(self.config, frame,
                source_epoch, pose, boot_id)
        floor = self.config.get('floor_reference') or {}
        if self.config_error is None and floor.get('status') == 'verified':
            pose['ground_validity'] = floor.get('ground_validity')
        spec = self._spec(frame, Path(depth_path), observed_ns=observed_ns,
            now_ns=now_ns, boot_id=boot_id, source_epoch=source_epoch,
            bridge=bridge, fixture=fixture)
        spec['reference_epoch'] = pose.get('reference_epoch')
        missing = self._missing(pose, bridge_ok=bridge_ok, sdk_ok=sdk_ok,
                                fixture=fixture)
        try:
            scene_control = self._scene_control(spec, now_ns / 1e9)
        except ValueError as error:
            scene_control = None
            missing.append(str(error))
        bypass = self.bypass.update(spec, Path(depth_path).parent, pose,
            None, None, None) if missing else self._unknown_bypass(spec, ['awaiting_checked_frame'])
        checked = None
        obstacle = None
        task = None
        start = None
        radius = None
        raw_obstacle = None
        depth_to_task = None
        if not missing:
            try:
                camera = np.asarray(pose['T_anchor_camera'], dtype=float)
                rgb_depth = np.asarray(spec['rgb_from_depth']['matrix'], dtype=float)
                anchor_ground = np.asarray(spec['camera_to_world']['anchor_ground_matrix'],
                                           dtype=float)
                current_ground = (np.linalg.inv(anchor_ground) @ camera @ rgb_depth)
                if fixture and frame.calibration.get('synthetic_current_ground_matrix') is not None:
                    current_ground = np.asarray(
                        frame.calibration['synthetic_current_ground_matrix'], dtype=float)
                    if current_ground.shape != (4, 4) or not np.isfinite(current_ground).all():
                        raise ValueError('合成逐帧地面变换无效')
                spec['camera_to_world'] = {**spec['camera_to_world'],
                    'matrix': current_ground.tolist(),
                    'source': f"{spec['camera_to_world']['source']} + 同锚位姿 {pose['frame_id']}"}
                if not fixture or frame.calibration.get('synthetic_fixed_ground_query') is True:
                    base_scope = self.config['scope']
                    tx, tz = float(current_ground[0, 3]), float(current_ground[2, 3])
                    spec['scope'] = {**base_scope,
                        'left_m': base_scope['left_m'] + tx,
                        'right_m': base_scope['right_m'] + tx,
                        'near_m': base_scope['near_m'] + tz,
                        'far_m': base_scope['far_m'] + tz,
                        'moving_query': {
                            'mode': 'fixed_ground_translation_only',
                            'base_scope': dict(base_scope),
                            'camera_foot_xz_m': [tx, tz],
                            'source': '本帧同锚RGB位姿×当前SDK深度外参的地面垂足'}}
                task = self._task_from_pose(spec, pose, epoch=source_epoch)
                if scene_control is not None and spec['scope'].get('moving_query') is not None:
                    scene_control = {**scene_control,
                        'source_bounds_ground_xz_m': scene_control['bounds_xz_m'],
                        'bounds_xz_m': task['static_free_bounds_xz_m'],
                        'bounds_coordinate_frame': 'task_ground_x_left_z_forward'}
                # 已锁侧先签同源原端点；若快证不成立，update会退完整原射线检查。
                rear_connector = (self.guidance_side in ('left', 'right') and
                    self.rear.fixed_plane is not None)
                use_endpoint = (scene_control is not None and
                    (self.last_verified_side in self.bypass.locked_paths or
                     rear_connector) and not self.bypass.control_broken)
                if use_endpoint:
                    checked = self.bypass.fast_check(spec, Path(depth_path).parent,
                        sample_free=rear_connector)
                else:
                    checked = self.bypass.check(spec, Path(depth_path).parent)
                frame_result = checked['result']
                start, mapping, translation = self.bypass._axes(spec, pose, task)
                to_task = lambda point: mapping @ np.asarray(point) + translation
                body_radius = math.hypot((self.body['width_m']+2*self.body['clearance_m'])/2,
                                         (self.body['depth_m']+2*self.body['clearance_m'])/2)
                center = self.config['center_bound']
                radius = body_radius + center['max_offset_m'] + center['geometry_error_m']
                raw_obstacle = None
                depth_to_task = None
                if scene_control is not None:
                    raw_obstacle = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                    if (raw_obstacle is None or raw_obstacle.dtype != np.uint16 or
                            not np.array_equal(raw_obstacle, frame.depth)):
                        raise ValueError('当前障碍原Z16与已保存原帧不一致')
                    forward = np.asarray(task['task_forward_anchor'], dtype=float)
                    up = np.asarray(task['ground_up_anchor'], dtype=float)
                    lateral = np.cross(up, forward)
                    basis = np.stack((lateral, up, forward))
                    depth_anchor = camera @ rgb_depth
                    depth_to_task = np.eye(4)
                    depth_to_task[:3, :3] = basis @ depth_anchor[:3, :3]
                    depth_to_task[:3, 3] = basis @ (
                        depth_anchor[:3, 3] - np.asarray(task['origin_anchor_m']))
                obstacle = self.obstacles.update(frame_result, spec,
                    reference_epoch=pose['reference_epoch'],
                    to_task=to_task, effective_radius_m=radius,
                    current_center_xz_m=start,
                    controlled_single_chair=scene_control is not None,
                    raw_depth=raw_obstacle, depth_to_task=depth_to_task,
                    controlled_scene_bounds=(scene_control['bounds_xz_m']
                                             if scene_control else None))
                if obstacle is not None and fixture:
                    obstacle = {**obstacle, 'source_kind': 'synthetic_fixture'}
                if obstacle is None:
                    if (checked.get('schema') == 'checked-spatial-endpoints.v1' and
                            rear_connector):
                        bypass = self._unknown_bypass(spec,
                            ['current_obstacle_not_observed'])
                    else:
                        if checked.get('schema') == 'checked-spatial-endpoints.v1':
                            # 无已核后缘时，原完整射线仍须入同锚图。
                            checked = self.bypass.check(spec, Path(depth_path).parent)
                        bypass = self.bypass.observe_frame(spec, Path(depth_path).parent,
                            pose, task, center, checked_frame=checked,
                            scene_control=scene_control)
                    missing.append('current_obstacle_not_observed')
                    self.last_verified_side = None
                    self.initial_bypass_stable = False
                    circle = bypass.get('start_circle') or {}
                    self.armed = (circle.get('status') == '已观测' and
                        (circle.get('conditional_on_controlled_static_scene') is False or
                         scene_control is not None) and
                        _number(circle.get('earliest_expiry_s')) and
                        (now_ns / 1e9 if fixture else time.monotonic()) <
                            circle['earliest_expiry_s'] and
                        frame.frame_id in (circle.get('source_frame_ids') or []))
                else:
                    required_z = (obstacle['z_far_m'] + radius +
                                  task['forward_continuation_m'])
                    cell = task['map_scope']['cell_m']
                    if self.goal_obstacle_id != obstacle['id']:
                        self.goal_obstacle_id = obstacle['id']
                        self.locked_goal_z_m = None
                        self.last_verified_side = None
                        self.initial_bypass_stable = False
                    if self.locked_goal_z_m is None or required_z > self.locked_goal_z_m + 1e-9:
                        self.locked_goal_z_m = math.ceil((required_z - 1e-9) / cell) * cell
                    task['goal_center_xz_m'] = [0., self.locked_goal_z_m]
                    task['goal_source'] = '同障碍已测最远挡路界按任务格向上锁定；新真实伸出才提高'
                    bypass = self.bypass.update(spec, Path(depth_path).parent, pose,
                        task, obstacle, center, checked_frame=checked,
                        scene_control=scene_control,
                        preferred_side=self.last_verified_side)
                    valid_sides = [side for side in ('left', 'right') if
                        (bypass.get(side) or {}).get('status') == 'certified_observed']
                    side_now = (self.last_verified_side if
                        self.last_verified_side in valid_sides else
                        max(valid_sides, key=lambda side: (
                            (bypass[side].get('width_margin_m') or 0),
                            side == 'right')) if valid_sides else None)
                    self.last_verified_side = side_now
                    if (side_now is not None and
                            bypass.get('current_frame_fast_revalidated') is True):
                        self.initial_bypass_stable = True
                    if bypass.get('status') not in ('candidate', 'advice_candidate'):
                        missing.extend(item.get('reason', 'unknown') for item in
                            bypass.get('left', {}).get('missing', [])[:2])
                    self.armed = (bypass.get('current_frame_fast_revalidated') is True or
                        self._initial_circle_covered(
                            task, start, radius,
                            now_ns / 1e9 if fixture else time.monotonic(),
                            allow_static=scene_control is not None))
                if not self.armed:
                    missing.append('initial_body_volume_unobserved')
            except (ValueError, KeyError, TypeError, OSError) as error:
                missing.append(f'current_check_failed:{error}')
                bypass = self._unknown_bypass(spec, missing)
        authorization = {'approved': False, 'movement_permission': False,
                         'obstacle_id': obstacle['id'] if obstacle else None,
                         'source_frame_id': frame.frame_id,
                         'valid_until_mono_ms': observed_ns // 1_000_000 + 500}
        if (not missing and self.armed and
                (fixture or self.auto_floor_candidate is None or scene_control is not None) and
                bypass.get('status') in (
                'candidate', 'advice_candidate') and self.initial_bypass_stable):
            authorization = (certify_fixture_bypass(bypass, spec, pose,
                armed=self.armed, now_s=now_ns / 1e9,
                scene_control=scene_control) if fixture else
                certify_bypass(bypass, spec, pose, self.task, self.config,
                armed=self.armed, now_s=time.monotonic()))
            if authorization['approved'] and self.approval_veto is not None and not self.approval_veto(
                    bypass, spec, pose):
                authorization['approved'] = authorization['movement_permission'] = False
        self.last_authorized_side = (authorization.get('side') if authorization['approved']
                                     else None)
        if (bypass.get('current_frame_fast_revalidated') is True and
                frame.depth_frame_id % 3 == 0 and task is not None and
                scene_control is not None):
            self.pending_sample_job = {'spec': spec,
                'base': str(Path(depth_path).parent), 'pose': pose,
                'task': task, 'scene': scene_control,
                'identity_repr': repr(self.bypass.identity),
                'expected_depth_sha256': checked['depth_sha256'],
                'expected_spec_sha256': checked['spec_sha256']}
        if obstacle and self.guidance_obstacle_id not in (None, obstacle.get('id')):
            self.guidance_side = self.guidance_obstacle_id = None
            self.guidance_start = self.locked_obstacle_bounds = None
            self.rear.reset()
        if authorization['approved']:
            if self.guidance_start is None and start is not None:
                uncertainty = (self.config['center_bound']['max_offset_m'] +
                               self.config['center_bound']['geometry_error_m'])
                self.guidance_start = {
                    'source_ref': f'{frame.session_id}:epoch{source_epoch}:{frame.frame_id}',
                    'observed_mono_ms': observed_ns // 1_000_000,
                    'camera_foot_z_upper_m': float(start[1]+uncertainty),
                    'pose_epoch': pose.get('reference_epoch'),
                    'task_id': task.get('task_id') if task else None}
            self.guidance_side = authorization.get('side')
            self.guidance_obstacle_id = obstacle.get('id') if obstacle else None
        if obstacle is not None and obstacle.get('id') == self.guidance_obstacle_id:
            self.locked_obstacle_bounds = [obstacle['x_min_m'], obstacle['x_max_m'],
                obstacle['z_near_m'], obstacle['z_far_m']]
        rear_fact = None
        if (self.guidance_side in ('left', 'right') and
                self.guidance_obstacle_id and self.locked_obstacle_bounds and
                depth_to_task is not None and scene_control is not None and
                checked is not None and task is not None):
            rear_fact = self.rear.update(frame=frame, depth_to_task=depth_to_task,
                obstacle_id=self.guidance_obstacle_id,
                obstacle_bounds=self.locked_obstacle_bounds,
                scene=scene_control, reference_epoch=pose['reference_epoch'],
                observed_s=observed_ns / 1e9,
                raw_sha256=checked['depth_sha256'], ground_y_task=0.,
                cell_m=task['map_scope']['cell_m'])
        motion, look_action = self._motion_and_look(frame, spec, pose, task, start,
            radius, bypass, obstacle, scene_control, observed_ns=observed_ns,
            now_ns=now_ns)
        completion_fact = self._completion_fact(frame, spec, pose, task, start, radius,
            scene_control, rear_fact, motion, checked, observed_ns=observed_ns,
            now_ns=now_ns)
        slow_frontier_clear = None
        if (task is not None and start is not None and _number(radius) and
                scene_control is not None and checked is not None and
                int(np.count_nonzero(frame.depth)) >= 1000 and
                frame.frame_id.startswith(f'{frame.session_id}:epoch{source_epoch}:')):
            grid = task['map_scope']
            rows, cols = self.bypass.engine.grid_shape(task)
            states = np.full((rows, cols), '未知', dtype='<U3')
            now_s = now_ns / 1e9
            for key, item in self.bypass.cells.items():
                if (_number(item.get('expires_at_s')) and
                        now_s < item['expires_at_s'] and
                        item.get('state') in ('已观测', '受阻')):
                    states[key] = item['state']
            covered = set()
            status, _ = self.bypass.engine.sweep(start,
                (start[0], start[1]+.5), states, grid,
                radius, radius, covered)
            if status == '已观测' and covered:
                try:
                    local_seq = int(frame.frame_id.rsplit(':', 1)[1])
                except ValueError:
                    local_seq = None
                if local_seq is not None:
                    slow_frontier_clear = {'session_id': frame.session_id,
                        'source_epoch': source_epoch, 'capture_seq': local_seq,
                        'source_frame_id': frame.frame_id,
                        'observed_ns': observed_ns,
                        'valid_until_ns': observed_ns+500_000_000,
                        'basis': 'same_frame_checked_map_with_original_sources'}
        if motion['state'] == 'moving':
            self.stop_episode = None
        stop_episode = self.stop_episode
        if (stop_episode is not None and
                (scene_control is None or
                 stop_episode.get('session_id') != frame.session_id or
                 stop_episode.get('source_epoch') != source_epoch or
                 now_ns // 1_000_000 >= stop_episode['valid_until_mono_ms'])):
            stop_episode = None
        setup_status = None
        if bridge_ok and sdk_ok:
            if self.config.get('floor_reference', {}).get('status') == 'pending_site_measurement':
                setup_status = ('floor_candidate_ready' if self.auto_floor_candidate is not None
                                else 'floor_pending')
            elif self.auto_floor_candidate is not None and scene_control is None:
                setup_status = 'scene_confirmation_pending'
            elif self.config.get('center_bound', {}).get('status') != 'verified':
                setup_status = 'body_center_bound_pending'
            elif (self.config_error in ('floor_reference_source_mismatch',
                                       'task_axis_source_mismatch') and
                    (pose.get('relocalization') or {}).get('status') != 'verified'):
                setup_status = 'relocalization_pending'
        policy_fact = {'schema': 'guidance-policy.v1', 'session_id': frame.session_id,
            'task_id': (self.task or {}).get('task_id'),
            'source_epoch': source_epoch, 'source_frame_id': frame.frame_id,
            'pose_reference_epoch': pose.get('reference_epoch'),
            'sequence': frame.depth_frame_id, 'clock_id': clock_id,
            'boot_id': boot_id, 'sdk_clock_domain': frame.depth_clock,
            'deadline_clock_domain': ('recorded_monotonic_context' if fixture
                                      else 'host_monotonic_same_boot'),
            'recording_context_id': (self.config.get('recording_context_id')
                                     if fixture else None),
            'source_ref': f'{frame.session_id}:epoch{source_epoch}:{frame.frame_id}',
            'observed_mono_ms': observed_ns // 1_000_000,
            'valid_until_mono_ms': observed_ns // 1_000_000 + 500,
            'forward_blocked': bool(obstacle and obstacle['intersects_forward_sweep']),
            'bypass': bypass, 'authorization': authorization,
            'scene_control': ({'status': 'verified', **scene_control}
                              if scene_control else None),
            'setup': {'status': setup_status, 'missing': list(dict.fromkeys(missing))}
                if setup_status else None,
            'hazard': {'kind': 'none'},
            'motion': motion, 'look_action': look_action,
            'completion': completion_fact,
            'stop_episode': stop_episode}
        classroom_pose = None
        if pose.get('tracking') == 'tracking' and pose.get('T_anchor_camera') is not None:
            classroom_pose = {'schema': 'classroom-pose-context.v1',
                'version': 1, 'evidence_mode': ('synthetic' if fixture else 'live'),
                'session_id': frame.session_id, 'source_epoch': source_epoch,
                'source_frame_id': frame.frame_id,
                'reference_epoch': pose.get('reference_epoch'),
                'boot_id': boot_id, 'source_capture': frame.source_capture,
                'depth_file': str(Path(depth_path).resolve()),
                'colour_file': str(Path(depth_path).with_suffix('.jpg').resolve()),
                'color_file': str(Path(depth_path).with_suffix('.jpg').resolve()),
                'depth_frame_id': frame.depth_frame_id,
                'rgb_frame_id': frame.rgb_frame_id,
                'depth_timestamp_ms': frame.depth_timestamp_ms,
                'rgb_timestamp_ms': frame.rgb_timestamp_ms,
                'depth_clock_domain': frame.depth_clock,
                'rgb_clock_domain': frame.clock,
                'observed_mono_ns': observed_ns,
                'global_time_bridge': bridge,
                'device_serial': frame.calibration.get('device_serial'),
                'depth_intrinsics': frame.calibration.get('depth'),
                'color_intrinsics': frame.calibration.get('color'),
                'depth_scale_m': frame.calibration.get('depth_scale_m'),
                'depth_intrinsics_sha256': frame.calibration.get('depth_intrinsics_sha256'),
                'color_intrinsics_sha256': frame.calibration.get('color_intrinsics_sha256'),
                'T_anchor_rgb': pose['T_anchor_camera'],
                'T_rgb_depth': spec['rgb_from_depth']['matrix'],
                'pose_quality': pose.get('quality')}
        frontier_snapshot = None
        if (task is not None and scene_control is not None and
                pose.get('tracking') == 'tracking' and
                self.config.get('center_bound', {}).get('status') == 'verified'):
            frontier_snapshot = {
                'session_id': frame.session_id, 'source_epoch': source_epoch,
                'reference_epoch': pose.get('reference_epoch'),
                'boot_id': boot_id, 'device_serial': frame.calibration.get('device_serial'),
                'depth_intrinsics_sha256': frame.calibration.get('depth_intrinsics_sha256'),
                'color_intrinsics_sha256': frame.calibration.get('color_intrinsics_sha256'),
                'depth_scale_m': frame.calibration.get('depth_scale_m'),
                'depth_to_color_matrix': copy.deepcopy(
                    frame.calibration.get('depth_to_color_matrix')),
                'source_frame_id': frame.frame_id, 'observed_ns': observed_ns,
                'scene_id': scene_control['id'],
                'scene_valid_until_s': scene_control['valid_until_s'],
                'map_scope': task['map_scope'],
                'origin_anchor_m': task['origin_anchor_m'],
                'task_forward_anchor': task['task_forward_anchor'],
                'ground_up_anchor': task['ground_up_anchor'],
                'body_radius_m': radius,
                'ground_contradiction_bound_m': spec['camera_to_world'].get(
                    'ground_contradiction_bound_m'),
                'body_center_uncertainty_m': (
                    self.config['center_bound']['max_offset_m'] +
                    self.config['center_bound']['geometry_error_m']),
                'cells': [[row, col, item.get('state'), item.get('expires_at_s'),
                           item.get('source_frame_id')]
                          for (row, col), item in self.bypass.cells.items()
                          if _number(item.get('expires_at_s')) and
                          item['expires_at_s'] > now_ns / 1e9]}
        return {'schema': 'classroom-guidance-provider.v1',
            'session_id': frame.session_id, 'source_epoch': source_epoch,
            'source_frame_id': frame.frame_id, 'observed_ns': observed_ns,
            'evaluated_ns': now_ns, 'pose': pose, 'bypass': bypass,
            'obstacle': obstacle, 'missing': list(dict.fromkeys(missing)),
            'rear_evidence': rear_fact,
            'slow_frontier_clear': slow_frontier_clear,
            'policy_fact': policy_fact, 'classroom_pose': classroom_pose,
            'frontier_snapshot': frontier_snapshot,
            'task_snapshot': ({key: task.get(key) for key in
                ('task_id', 'map_scope', 'origin_anchor_m', 'task_forward_anchor',
                 'goal_center_xz_m', 'static_floor_bounds_xz_m',
                 'static_free_bounds_xz_m', 'static_floor_ttl_s',
                 'static_free_ttl_s', 'static_structure_ttl_s')}
                if task is not None else None),
            'sampled_static_refresh_requested': self.pending_sample_job is not None,
            'checked': checked is not None,
            'auto_floor_candidate': ({'status': self.auto_floor_candidate['status'],
                'source': self.auto_floor_candidate['floor_reference']['source'],
                'height_depth_m': self.auto_floor_candidate['floor_reference']['height_depth_m'],
                'validity': self.auto_floor_candidate['floor_reference']['ground_validity'],
                'work_domain': self.auto_floor_candidate.get('work_domain'),
                'requires': ['controlled_scene_confirmation', 'body_center_bound']}
                if self.auto_floor_candidate is not None else None),
            'auto_floor_probe': {'attempts': self.auto_bootstrap_attempts,
                'last_error': self.auto_bootstrap_error,
                'candidate_file': (str(Path(depth_path).parent /
                    'auto-floor-candidate.json') if self.auto_floor_candidate is not None
                    else None)},
            'config_changed': changed,
            'movement_permission': False}

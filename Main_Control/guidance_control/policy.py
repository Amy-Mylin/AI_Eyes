"""局部引导提示政策。只消费有来源的空间事实，不操作传感器或播放器。"""

from __future__ import annotations

import math


SEGMENTS = ('approach', 'alongside', 'turn', 'exit')
LOOK_TEXT = {'look_down': '请稍微低头，我确认一下脚前的地面。',
             'look_left': '请向左转头，我确认一下前方空间。',
             'look_right': '请向右转头，我确认一下前方空间。'}
SETUP_TEXT = {'floor_pending': '请先站定，稍微低头，我确认一下脚前。',
              'relocalization_pending': '请先停步，我还没确认你的位置。'}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


class GuidancePolicy:
    """一轮只锁一侧、一条动作；新危险可抢占，未知不能变可走。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.session = None
        self.epoch = None
        self.sequence = -1
        self.observed_ms = -1
        self.selected_side = None
        self.obstacle_id = None
        self.stopped_by_device = False
        self.look_key = None
        self.look_text = None
        self.completed_key = None
        self.setup_key = None
        self.advice_start_ref = None
        self.advice_start_z = None
        self.advice_pose_epoch = None
        self.advice_body_radius_m = None
        self.last_moving_toward_unknown = False
        self.safety_episode_key = None
        self.last_deadline_ms = -1

    @staticmethod
    def _side_certified(side, now_s, current_frame, scene_ok=False):
        if not isinstance(side, dict) or side.get('status') != 'certified_observed':
            return False
        cert = side.get('certificate') or {}
        segments = side.get('segments') or {}
        conditional = cert.get('conditional_on_controlled_static_scene') is True
        if conditional and not scene_ok:
            return False
        def cell_valid(cell):
            if (not isinstance(cell, dict) or type(cell.get('row')) is not int or
                    type(cell.get('col')) is not int or
                    not cell.get('floor_source_frame_id') or
                    not number(cell.get('expires_at_s')) or
                    cell['expires_at_s'] <= now_s):
                return False
            if cell.get('support_kind') == 'controlled_static_free_memory':
                return (conditional and bool(cell.get('static_free_source_frame_id')) and
                    bool(cell.get('static_free_capture_pose_frame_id')) and
                    number(cell.get('static_free_original_dynamic_deadline_s')) and
                    number(cell.get('static_free_expires_at_s')) and
                    cell['static_free_expires_at_s'] > now_s)
            return bool(cell.get('dynamic_source_frame_id'))
        if (not isinstance(cert.get('swept_cells'), list) or not cert['swept_cells']
                or current_frame not in cert.get('source_frame_ids', [])
                or not number(cert.get('earliest_expiry_s'))
                or cert['earliest_expiry_s'] <= now_s or side.get('missing')
                or cert.get('turn_envelope') !=
                   'axis_aligned_square_enclosing_body_circumcircle'
                or any(not cell_valid(cell) for cell in cert['swept_cells'])):
            return False
        current_segments = [segments.get(name) for name in SEGMENTS
                            if isinstance(segments.get(name), dict) and
                            segments[name].get('status') != 'passed_not_current']
        if not current_segments:
            return False
        if any(segments.get(name, {}).get('status') == 'passed_not_current'
               for name in SEGMENTS):
            if (cert.get('remaining_only') is not True or
                    not number(cert.get('progress_along_locked_path_m')) or
                    cert['progress_along_locked_path_m'] <= 0):
                return False
        return all(isinstance(segments.get(name), dict) and
                   (segments[name].get('status') == 'passed_not_current' or
                    (segments[name].get('status') in ('已观测', 'certified_observed')
                     and number(segments[name].get('earliest_expiry_s'))
                     and segments[name]['earliest_expiry_s'] > now_s
                     and segments[name].get('covered_cells', 0) > 0
                     and not segments[name].get('missing'))) for name in SEGMENTS)

    @staticmethod
    def _geometry_valid(bypass):
        envelope = bypass.get('envelope') or {}
        values = [envelope.get(k) for k in ('body_radius_m',
            'camera_foot_to_body_center_bound_m', 'geometry_error_bound_m',
            'effective_radius_m')]
        return (all(number(x) and x >= 0 for x in values)
                and values[0] >= .344
                and abs(values[3] - sum(values[:3])) < .005
                and bool(envelope.get('offset_bound_source'))
                and bool(envelope.get('valid_scope'))
                and bool(bypass.get('task_forward_source'))
                and bool(bypass.get('ground_source')))

    def observe(self, fact, now_ms, *, fixture=False):
        if not isinstance(fact, dict) or fact.get('schema') != 'guidance-policy.v1':
            raise ValueError('政策证据版本无效')
        bypass = fact.get('bypass') or {}
        session, epoch = fact.get('session_id'), fact.get('source_epoch')
        seq, observed, deadline = (fact.get('sequence'), fact.get('observed_mono_ms'),
                                   fact.get('valid_until_mono_ms'))
        if (not isinstance(session, str) or not session or type(epoch) is not int
                or type(seq) is not int or type(observed) is not int
                or type(deadline) is not int or not observed <= now_ms < deadline
                or deadline > observed + 500):
            raise ValueError('政策来源或原期限无效')
        if self.session == session and self.epoch is not None and epoch < self.epoch:
            raise ValueError('旧来源轮次')
        if self.session != session or self.epoch != epoch:
            self.reset()
            self.session, self.epoch = session, epoch
        if seq <= self.sequence or observed <= self.observed_ms:
            raise ValueError('政策来源倒序或旧帧')
        self.sequence, self.observed_ms, self.last_deadline_ms = seq, observed, deadline
        obstacle = bypass.get('obstacle_id')
        stop = fact.get('stop_episode') or {}
        stop_current = (stop.get('schema') == 'independent-stop-episode.v1'
            and stop.get('source_kind') == 'accepted_output_completed'
            and stop.get('session_id') == session
            and stop.get('source_epoch') == epoch
            and isinstance(stop.get('risk_id'), str) and bool(stop['risk_id'])
            and type(stop.get('accepted_mono_ms')) is int
            and type(stop.get('valid_until_mono_ms')) is int
            and stop['accepted_mono_ms'] <= now_ms < stop['valid_until_mono_ms'])
        retained_single_chair = (obstacle is None and self.selected_side and
            (fact.get('scene_control') or {}).get('status') == 'verified')
        if obstacle != self.obstacle_id and not retained_single_chair:
            self.selected_side = None
            self.look_key = None
            self.look_text = None
            self.stopped_by_device = False
            self.safety_episode_key = None
            self.advice_start_ref = self.advice_start_z = self.advice_pose_epoch = None
            self.advice_body_radius_m = None
            self.obstacle_id = obstacle
        if stop_current:
            self.stopped_by_device = True
        hazard = fact.get('hazard') or {}
        if (hazard.get('kind') == 'imminent_collision'
                and hazard.get('source_ref') == fact.get('source_ref')
                and type(hazard.get('valid_until_mono_ms')) is int
                and now_ms < hazard['valid_until_mono_ms'] <= deadline):
            self.stopped_by_device = True
            return self._action('hard_stop', '停下。', f"collision:{hazard.get('risk_id')}",
                                'emergency', fact, min(deadline, hazard['valid_until_mono_ms']))
        setup_status = (fact.get('setup') or {}).get('status')
        if setup_status in SETUP_TEXT:
            self.setup_key = f'setup_{setup_status}:{session}:epoch{epoch}'
            return self._action('setup', SETUP_TEXT[setup_status],
                                self.setup_key, 'information', fact, deadline)
        motion = fact.get('motion') or {}
        motion_current = (motion.get('source_ref') == fact.get('source_ref')
                          and type(motion.get('valid_until_mono_ms')) is int
                          and now_ms < motion['valid_until_mono_ms'] <= deadline)
        moving = (motion_current and motion.get('state') == 'moving'
                  and motion.get('head_turn_only') is not True)
        distance = motion.get('distance_to_unknown_m')
        budget = motion.get('stop_budget_m')
        approaching = (moving and motion.get('approaching_unknown') is True
                       and number(distance) and number(budget)
                       and 0 <= distance <= budget)
        self.last_moving_toward_unknown = approaching
        now_s = now_ms / 1000
        pose_reference_epoch = fact.get('pose_reference_epoch', epoch if fixture else None)
        valid_bypass = (bypass.get('schema') == 'local-bypass-evidence.v1'
                        and bypass.get('session_id') == session
                        and bypass.get('source_epoch') == epoch
                        and bypass.get('source_frame_id') == fact.get('source_frame_id')
                        and bypass.get('sequence') == seq
                        and isinstance(fact.get('boot_id'), str) and bool(fact['boot_id'])
                        and bypass.get('boot_id') == fact['boot_id']
                        and isinstance(fact.get('sdk_clock_domain'), str)
                        and bool(fact['sdk_clock_domain'])
                        and bypass.get('sdk_clock_domain') == fact['sdk_clock_domain']
                        and bypass.get('deadline_clock_domain') == fact.get('deadline_clock_domain')
                        and fact.get('deadline_clock_domain') in (
                            ('host_monotonic_same_boot', 'recorded_monotonic_context')
                            if fixture else ('host_monotonic_same_boot',))
                        and (fact.get('deadline_clock_domain') != 'recorded_monotonic_context'
                             or fixture and (bypass.get('evidence_type') == 'synthetic_fixture'
                             or isinstance(fact.get('recording_context_id'), str)
                             and bool(fact['recording_context_id'])
                             and fact['recording_context_id'] == bypass.get('recording_context_id')))
                        and number(bypass.get('observed_at_monotonic_s'))
                        and math.floor(bypass['observed_at_monotonic_s'] * 1000) == observed
                        and number(bypass.get('source_valid_until_monotonic_s'))
                        and now_s < bypass['source_valid_until_monotonic_s'] <= (
                            bypass['observed_at_monotonic_s'] + .5)
                        and number(bypass.get('valid_until_monotonic_s'))
                        and now_s < bypass['valid_until_monotonic_s'] <= min(
                            bypass['source_valid_until_monotonic_s'],
                            bypass['observed_at_monotonic_s'] + .5)
                        and type(pose_reference_epoch) is int
                        and pose_reference_epoch >= 1
                        and bypass.get('reference_epoch') == pose_reference_epoch
                        and bypass.get('coordinate_frame') == 'task_ground_x_left_z_forward'
                        and (fixture or bypass.get('evidence_type') != 'synthetic_fixture')
                        and bypass.get('movement_permission') is False
                        and bool((bypass.get('body') or {}).get('profile_source'))
                        and self._geometry_valid(bypass))
        approved = fact.get('authorization') or {}
        scene = fact.get('scene_control') or {}
        controlled = bypass.get('controlled_static_free') or {}
        scene_ok = (scene.get('status') == 'verified' and
            scene.get('schema') == 'controlled-single-chair.v1' and
            scene.get('session_id') == session and scene.get('source_epoch') == epoch and
            scene.get('boot_id') == fact.get('boot_id') and
            scene.get('no_other_movers_verified') is True and
            scene.get('chair_stationary_verified') is True and
            number(scene.get('valid_until_s')) and now_s < scene['valid_until_s'] and
            controlled.get('scene_id') == scene.get('id') and
            controlled.get('scene_source') == scene.get('source') and
            number(controlled.get('scene_valid_until_s')) and
            now_s < controlled['scene_valid_until_s'] <= scene['valid_until_s'])
        sides = {name: (valid_bypass and self._side_certified(bypass.get(name), now_s,
                                                             fact.get('source_frame_id'),
                                                             scene_ok=scene_ok)
                        and name not in (bypass.get('revoke_sides') or [])
                        and approved.get('movement_permission') is True
                        and approved.get('approved') is True
                        and approved.get('obstacle_id') == obstacle
                        and approved.get('source_frame_id') == fact.get('source_frame_id')
                        and (approved.get('side') == name or
                             name in (approved.get('sides') or []))
                        and type(approved.get('valid_until_mono_ms')) is int
                        and now_ms < approved['valid_until_mono_ms'] <= deadline)
                 for name in ('left','right')}
        complete = fact.get('completion') or {}
        target_obstacle = complete.get('obstacle_id') or obstacle
        radius = complete.get('body_radius_m')
        connection = complete.get('connected_passage_certificate') or {}
        progress = complete.get('progress_certificate') or {}
        relation = complete.get('obstacle_relation') or {}
        connection = connection if isinstance(connection, dict) else {}
        current_revalidation = connection.get('current_revalidation') or {}
        progress = progress if isinstance(progress, dict) else {}
        relation = relation if isinstance(relation, dict) else {}
        samples = progress.get('samples') or []
        progress_valid = (self.advice_start_ref and
            progress.get('task_id') == fact.get('task_id') and
            progress.get('obstacle_id') == target_obstacle and
            progress.get('pose_epoch') == self.advice_pose_epoch and
            progress.get('start_position_source_ref') == self.advice_start_ref and
            progress.get('current_position_source_ref') == motion.get('position_source_ref') and
            isinstance(samples, list) and len(samples) >= 2 and
            all(isinstance(sample, dict) for sample in samples) and
            samples[0].get('source_ref') == self.advice_start_ref and
            samples[-1].get('source_ref') == motion.get('position_source_ref') and
            all(number(sample.get('body_center_z_m')) and
                type(sample.get('observed_mono_ms')) is int and sample.get('source_ref')
                for sample in samples) and
            all(b['observed_mono_ms'] > a['observed_mono_ms']
                for a,b in zip(samples,samples[1:])) and
            samples[-1]['body_center_z_m'] - samples[0]['body_center_z_m'] > .05 and
            number(motion.get('body_center_z_m')) and
            abs(samples[-1]['body_center_z_m'] - motion['body_center_z_m']) < .02)
        completion_scene_ok = (scene.get('status') == 'verified' and
            scene.get('session_id') == session and scene.get('source_epoch') == epoch and
            scene.get('boot_id') == fact.get('boot_id') and
            scene.get('id') == complete.get('scene_id') and
            number(scene.get('valid_until_s')) and now_s < scene['valid_until_s'])
        if (self.selected_side and motion_current and completion_scene_ok and
                complete.get('obstacle_id') == self.obstacle_id == target_obstacle
                and complete.get('side') == self.selected_side
                and fact.get('task_id') and progress_valid
                and number(complete.get('body_center_z_m'))
                and number(complete.get('obstacle_rear_z_m')) and number(radius)
                and number(self.advice_body_radius_m)
                and abs(radius-self.advice_body_radius_m) < .02
                and complete.get('body_center_z_kind') ==
                    'camera_foot_minus_verified_center_bound'
                and complete['body_center_z_m'] - radius > complete['obstacle_rear_z_m']
                and abs(complete['body_center_z_m'] - motion['body_center_z_m']) < .02
                and relation.get('obstacle_id') == target_obstacle
                and relation.get('reference_epoch') == pose_reference_epoch
                and relation.get('source_frame_id') == fact.get('source_frame_id')
                and number(relation.get('rear_z_m'))
                and abs(relation['rear_z_m'] - complete['obstacle_rear_z_m']) < .02
                and isinstance(relation.get('rear_source_frame_ids'), list)
                and len(set(relation['rear_source_frame_ids'])) >= 2
                and number(relation.get('rear_valid_until_s'))
                and now_s < relation['rear_valid_until_s']
                and isinstance(connection, dict)
                and connection.get('status') == 'certified_observed'
                and current_revalidation.get('source_frame_id') == fact.get('source_frame_id')
                and bool(current_revalidation.get('raw_depth_sha256'))
                and number(current_revalidation.get('sampled_original_ray_hits_on_old_cells'))
                and current_revalidation['sampled_original_ray_hits_on_old_cells'] >= 1
                and current_revalidation.get('no_new_static_free') is True
                and fact.get('source_frame_id') in connection.get('source_frame_ids', [])
                and bool(connection.get('swept_cells')) and not connection.get('missing')
                and all(type(cell.get('row')) is int and type(cell.get('col')) is int
                        and cell.get('floor_source_frame_id')
                        and (cell.get('dynamic_source_frame_id') or
                             cell.get('static_free_source_frame_id') and
                             number(cell.get('static_free_expires_at_s')) and
                             now_s < cell['static_free_expires_at_s'])
                        and number(cell.get('expires_at_s')) and cell['expires_at_s'] > now_s
                        for cell in connection['swept_cells'])
                and number(connection.get('earliest_expiry_s'))
                and now_s < connection['earliest_expiry_s']
                and type(complete.get('valid_until_mono_ms')) is int
                and now_ms < complete['valid_until_mono_ms']):
            key = f'completed:{target_obstacle}:{self.selected_side}'
            self.completed_key = key
            return self._action('completed', '已绕过，可以继续向前。', key,
                'navigation', fact, min(deadline, complete['valid_until_mono_ms'],
                                        int(connection['earliest_expiry_s'] * 1000)))
        if self.completed_key == f'completed:{target_obstacle}:{self.selected_side}':
            return {'kind': 'silent', 'withdraw': True, 'valid_until_mono_ms': deadline,
                    'source_epoch': epoch, 'sequence': seq, 'observed_mono_ms': observed}
        if (valid_bypass and obstacle and
                (fact.get('forward_blocked') is True or
                 self.selected_side is not None and sides.get(self.selected_side))):
            side = self.selected_side if sides.get(self.selected_side) else None
            if side is None:
                candidates = [name for name in ('left','right') if sides[name]]
                if candidates:
                    side = max(candidates, key=lambda name:
                        (bypass[name].get('width_margin_m') or 0, name == 'right'))
            if side:
                if self.selected_side != side:
                    self.advice_start_ref = motion.get('position_source_ref')
                    self.advice_start_z = motion.get('body_center_z_m')
                    self.advice_pose_epoch = motion.get('pose_epoch')
                    self.advice_body_radius_m = (
                        bypass.get('envelope') or {}).get('body_radius_m')
                self.selected_side = side
                self.stopped_by_device = False
                self.safety_episode_key = None
                key = f'advice:{obstacle}:{side}'
                text = f"前方有障碍，建议从{'右' if side == 'right' else '左'}侧绕。"
                side_data = bypass[side]
                side_deadline = min([deadline, approved['valid_until_mono_ms'],
                    int(bypass['source_valid_until_monotonic_s'] * 1000),
                    int(bypass['valid_until_monotonic_s'] * 1000),
                    int(side_data['certificate']['earliest_expiry_s'] * 1000)] +
                    [int(side_data['segments'][name]['earliest_expiry_s'] * 1000)
                     for name in SEGMENTS if
                     side_data['segments'][name].get('status') != 'passed_not_current'])
                return self._action('advice', text, key, 'navigation', fact,
                                    side_deadline)
        if (approaching or valid_bypass and obstacle and
                bypass.get('left', {}).get('status') == 'blocked' and
                bypass.get('right', {}).get('status') == 'blocked'):
            self.stopped_by_device = True
            key = f'safety_stop:{obstacle or session}'
            if self.safety_episode_key == key:
                return {'kind': 'silent', 'withdraw': True,
                    'valid_until_mono_ms': deadline, 'source_epoch': epoch,
                    'sequence': seq, 'observed_mono_ms': observed}
            self.safety_episode_key = key
            return self._action('safety_stop', '停下。', key,
                                'emergency', fact, deadline)
        look = fact.get('look_action') or {}
        if (self.stopped_by_device and motion_current and motion.get('state') == 'standing'
                and look.get('action') in LOOK_TEXT and look.get('safe_from_here') is True
                and look.get('missing_segment') in SEGMENTS
                and look.get('source_ref') == fact.get('source_ref')
                and type(look.get('valid_until_mono_ms')) is int
                and now_ms < look['valid_until_mono_ms'] <= deadline):
            key = f"look:{obstacle}:{look['missing_segment']}:{look['action']}"
            if self.look_key is None:
                self.look_key = key
                self.look_text = LOOK_TEXT[look['action']]
            if key == self.look_key:
                return self._action('look', self.look_text, self.look_key,
                                    'information', fact, look['valid_until_mono_ms'])
        return {'kind': 'silent', 'withdraw': True, 'valid_until_mono_ms': deadline,
                'source_epoch': epoch, 'sequence': seq, 'observed_mono_ms': observed}

    @staticmethod
    def _action(kind, text, key, priority, fact, deadline):
        return {'kind': kind, 'text': text, 'key': key, 'priority': priority,
                'valid_until_mono_ms': deadline,
                'source_epoch': fact['source_epoch'], 'sequence': fact['sequence'],
                'observed_mono_ms': fact['observed_mono_ms'], 'withdraw': False}

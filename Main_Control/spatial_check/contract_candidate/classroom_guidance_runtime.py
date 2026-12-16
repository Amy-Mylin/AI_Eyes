"""佩戴彩深快显与慢空间候选分离；最多一项在算、一项最新待算。"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import queue
import threading
import time
import numpy as np

from front_surface import FrontSurface
from classroom_guidance_provider import (ClassroomGuidanceProvider,
    wall_mono_now_ms)
from head_surface_approach import HeadSurfaceApproach
from native_visual import NativeVisualMap
from navigation import Frame, LocalTracker
from connected_bypass_candidate import make_checked_endpoints
from connected_bypass_native import make_counter
from fast_unknown_frontier import check as check_unknown_frontier


class ClassroomGuidanceRuntime:
    def __init__(self, capture, source, *, config, loop, approval=None,
                 resume_reference=None):
        self.capture, self.source, self.loop = capture, source, loop
        self.provider = ClassroomGuidanceProvider(config, approval=approval,
            config_path=getattr(capture, 'guidance_config_path', None))
        self.provider_lock = threading.RLock()
        self.front = FrontSurface()
        self.fast_tracker = LocalTracker(visual=NativeVisualMap(), mode='live',
                                         allow_live_global_time=True)
        self.head_approach = HeadSurfaceApproach()
        self.resume_reference = resume_reference
        self.last_tracked_reference = None
        self.provisional_relocalization = None
        self.verified_relocalization = None
        self.fast_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='guidance-fast-pose')
        self.fast_running = False
        self.fast_pending = None
        self.dropped_fast = 0
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='guidance-spatial')
        self.static_pool = ThreadPoolExecutor(max_workers=1,
            thread_name_prefix='guidance-static-sample')
        native_path = Path(__file__).resolve().parents[1] / 'libconnected_bypass_rays.so'
        self.sample_counter = make_counter(native_path, 1) if native_path.is_file() else None
        self.static_running = False
        self.static_pending = None
        self.ready_static = None
        self.pending_stop_receipt = None
        self.lock = threading.RLock()
        self.running = False
        self.pending = None
        self.closed = False
        self.last_result = None
        self.view_state = {'moving': False, 'changed': False}
        self.view_changed = False
        self.dropped_pending = 0
        self.frontier_snapshot = None
        self.frontier_pose_history = []
        self.frontier_history_key = None

    def _job(self, raw, color, *, seq, observed_ns, sdk_frame):
        selected = getattr(self.capture.pipe, 'selected', None)
        calibration = self.capture.tracker_calibration
        if selected is None or calibration is None:
            raise ValueError('当前SDK选中组或本轮profile缺失')
        group, bridge_sample = selected
        depth, rgb = group.get_depth_frame(), group.get_color_frame()
        if not depth or not rgb or depth.get_frame_number() != sdk_frame:
            raise ValueError('取帧器与运行器的SDK深度帧不一致')
        session, epoch = self.capture.session, self.capture.epoch
        frame_id = f'{session}:epoch{epoch}:{seq}'
        frame = Frame(source_capture=f"d435i:{calibration['device_serial']}",
            run_id=session, session_id=session,
            stream_id=f'd435i-rgbd:epoch{epoch}', frame_id=frame_id,
            rgb_frame_id=rgb.get_frame_number(), depth_frame_id=sdk_frame,
            rgb_timestamp_ms=rgb.get_timestamp(), depth_timestamp_ms=depth.get_timestamp(),
            clock=str(rgb.get_frame_timestamp_domain()),
            depth_clock=str(depth.get_frame_timestamp_domain()),
            rgb=color.copy(), depth=raw.copy(), calibration=calibration)
        bridge = {**bridge_sample, 'sdk_clock_domain': frame.clock,
            'boot_id': self.capture.capture_boot_id, 'session_id': session,
            'source_epoch': epoch, 'source_frame_id': frame_id,
            'rgb_sdk_timestamp_ms': frame.rgb_timestamp_ms,
            'depth_sdk_timestamp_ms': frame.depth_timestamp_ms,
            'source': 'sdk_global_os_system_to_same_boot_host_wall'}
        return frame, bridge, self.capture.out / f'{seq:06d}.png', observed_ns, epoch

    def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
        now = time.monotonic_ns()
        if self.provider.config_changed_on_disk():
            try:
                self.source.queue.put_nowait({'type': 'guidance.policy_revoke',
                    'reason': 'candidate_config_changed',
                    'session_id': self.capture.session,
                    'source_epoch': self.capture.epoch,
                    'timestamp_mono_ms': now // 1_000_000})
            except queue.Full:
                self.source.dropped += 1
        front = self.front.observe(raw, self.capture.scale,
            session=self.capture.session, epoch=self.capture.epoch, seq=seq,
            sdk_frame=sdk_frame, observed_ns=observed_ns, now_ns=now)
        row['candidate'] = None
        row['gap_evidence'] = None
        row['front_surface'] = front
        last = self.last_result
        missing = (last or {}).get('missing') or []
        row['state'] = 'unknown'
        row['text'] = ('当前近表面可见，通路仍待证；' if front['status'] == 'blocked' else
                       '正在核对连续通路；') + ('缺：' + '、'.join(missing[:2]) if missing else '不作通行许可')
        try:
            job = self._job(raw, color, seq=seq, observed_ns=observed_ns,
                            sdk_frame=sdk_frame)
            front_for_motion = dict(front)
            if front['status'] == 'blocked' and len(self.front.history) == 3:
                front_for_motion['_overlap_mask'] = np.logical_and.reduce(
                    [entry[1] for entry in self.front.history])
            fast_job = (job, front_for_motion,
                {'state': row['state'], 'front_surface': front})
            with self.lock:
                if self.closed:
                    raise RuntimeError('运行器已关闭')
                if self.fast_running:
                    if self.fast_pending is not None:
                        self.dropped_fast += 1
                    self.fast_pending = fast_job
                else:
                    self._submit_fast(fast_job)
        except (ValueError, RuntimeError) as error:
            self.loop.call_soon_threadsafe(self._diagnostic, seq, observed_ns, str(error))
        with self.source.lock:
            urgent_active = bool(self.source.active_key and
                self.source.active_key[0] == 'front_surface')
        return {'frontSurface': front, 'localFacts': [], 'cue': None,
            'stopRequired': urgent_active, 'footSpaceConfirmed': False,
            'movementPermission': False, 'viewStability': self.view_state,
            'meaning': '引导依据正在独立检查；此帧没有行走许可'}

    def _submit_fast(self, job):
        self.fast_running = True
        future = self.fast_pool.submit(self._calculate_fast, job)
        future.add_done_callback(self._fast_finished)

    def _calculate_fast(self, fast_job):
        job, front, row = fast_job
        frame, bridge, depth_path, observed_ns, epoch = job
        try:
            bridge_now_ns = time.monotonic_ns()
            now_wall = wall_mono_now_ms(frame, bridge, observed_ns=observed_ns,
                now_ns=bridge_now_ns, boot_id=self.capture.capture_boot_id,
                session=self.capture.session, epoch=epoch)
            pose = dict(self.fast_tracker.update(frame, now_ms=now_wall),
                        source_epoch=epoch)
            pose = self._relocalize(frame, pose)
        except ValueError:
            pose = {'tracking': 'lost', 'source_epoch': epoch,
                'reference_epoch': self.fast_tracker.epoch}
        approach = self.head_approach.observe(frame.depth, front, pose,
            self.capture.tracker_calibration, observed_ns=observed_ns,
            source_epoch=epoch)
        frontier = None
        if pose.get('tracking') == 'tracking' and pose.get('T_anchor_camera') is not None:
            key = (frame.session_id, epoch, pose.get('reference_epoch'),
                   self.capture.capture_boot_id)
            if key != self.frontier_history_key:
                self.frontier_pose_history.clear()
                self.frontier_history_key = key
            depth_anchor = (np.asarray(pose['T_anchor_camera'], dtype=float) @
                np.asarray(frame.calibration['depth_to_color_matrix'], dtype=float))
            self.frontier_pose_history.append((observed_ns, depth_anchor[:3, 3].copy()))
            self.frontier_pose_history = [(stamp, point) for stamp, point in
                self.frontier_pose_history if 0 <= observed_ns-stamp <= 1_500_000_000]
            snapshot = self.frontier_snapshot
            if snapshot is not None and not approach['imminent']:
                pose_valid_ns = (bridge_now_ns + int(max(0.,
                    pose.get('valid_until_ms', now_wall)-now_wall)*1e6))
                frontier = check_unknown_frontier(snapshot, frame, pose,
                    epoch=epoch, boot_id=self.capture.capture_boot_id,
                    capture_seq=int(front['seq']),
                    observed_ns=observed_ns, now_ns=time.monotonic_ns(),
                    pose_valid_until_ns=pose_valid_ns,
                    history=self.frontier_pose_history)
        if (pose.get('tracking') == 'tracking' and
                (self.resume_reference is None or
                 (pose.get('relocalization') or {}).get('status') == 'verified')):
            features = self.fast_tracker.previous
            if features is not None:
                relation = pose.get('relocalization') or {}
                mapped_reference = (np.asarray(relation['T_old_anchor_new_anchor']) @
                    np.asarray(pose['T_anchor_camera']) if
                    relation.get('status') == 'verified' else
                    np.asarray(pose['T_anchor_camera']))
                self.last_tracked_reference = {
                    'session_id': frame.session_id, 'source_epoch': epoch,
                    'reference_epoch': pose['reference_epoch'],
                    'anchor_source_epoch': relation.get('old_source_epoch', epoch),
                    'anchor_reference_epoch': relation.get('old_reference_epoch',
                                                           pose['reference_epoch']),
                    'boot_id': self.capture.capture_boot_id,
                    'source_capture': frame.source_capture,
                    'device_serial': frame.calibration['device_serial'],
                    'depth_intrinsics_sha256': frame.calibration['depth_intrinsics_sha256'],
                    'color_intrinsics_sha256': frame.calibration['color_intrinsics_sha256'],
                    'T_old_anchor_reference': mapped_reference.tolist(),
                    'features': {key: value.copy() if hasattr(value, 'copy') else value
                                 for key, value in features.items()},
                    'source_frame_id': frame.frame_id}
        return job, front, row, pose, approach, frontier

    def export_resume_reference(self):
        with self.lock:
            return self.last_tracked_reference

    def _relocalize(self, frame, pose):
        old = self.resume_reference
        if old is None:
            return pose
        if (old.get('session_id') != frame.session_id or
                old.get('boot_id') != self.capture.capture_boot_id or
                old.get('source_capture') != frame.source_capture or
                old.get('device_serial') != frame.calibration.get('device_serial') or
                old.get('depth_intrinsics_sha256') !=
                    frame.calibration.get('depth_intrinsics_sha256') or
                old.get('color_intrinsics_sha256') !=
                    frame.calibration.get('color_intrinsics_sha256') or
                old.get('source_epoch', -1) >= self.capture.epoch):
            return {**pose, 'relocalization': {'status': 'source_mismatch'}}
        if pose.get('tracking') not in ('tracking', 'initializing') or not pose.get('T_anchor_camera'):
            self.provisional_relocalization = None
            self.verified_relocalization = None
            return pose
        verified = self.verified_relocalization
        if verified is not None:
            if verified['new_reference_epoch'] == pose.get('reference_epoch'):
                return {**pose, 'relocalization': {**verified,
                    'new_source_frame_id': frame.frame_id}}
            self.verified_relocalization = None
            self.provisional_relocalization = None
        features = self.fast_tracker.previous
        if features is None:
            return pose
        try:
            t_query_old, quality = self.fast_tracker.visual.estimate(
                old['features'], features, frame.calibration)
            if (t_query_old is None or quality.get('reason') != 'ok' or
                    quality.get('inliers', 0) < 40 or
                    quality.get('inlier_ratio', 0) < .45 or
                    quality.get('reprojection_median_px', 99) > 1.5 or
                    min(quality.get('inlier_span_px', [0, 0])) < 50 or
                    type(quality.get('depth_residual_median_m')) not in (int, float) or
                    not math.isfinite(quality['depth_residual_median_m']) or
                    quality['depth_residual_median_m'] > .08):
                self.provisional_relocalization = None
                return {**pose, 'relocalization': {'status': 'insufficient_visual_match',
                                                   'quality': quality}}
            t_old_ref = np.asarray(old['T_old_anchor_reference'], dtype=float)
            t_new_current = np.asarray(pose['T_anchor_camera'], dtype=float)
            t_old_current_direct = t_old_ref @ np.linalg.inv(t_query_old)
            candidate = t_old_current_direct @ np.linalg.inv(t_new_current)
            prior = self.provisional_relocalization
            if (prior is None or prior['new_reference_epoch'] != pose['reference_epoch'] or
                    prior['new_source_frame_id'] == frame.frame_id):
                self.provisional_relocalization = {'T_old_anchor_new_anchor': candidate,
                    'new_reference_epoch': pose['reference_epoch'],
                    'new_source_frame_id': frame.frame_id, 'quality': quality}
                return {**pose, 'relocalization': {'status': 'provisional_visual_match',
                                                   'quality': quality}}
            first = prior['T_old_anchor_new_anchor']
            delta_m = float(np.linalg.norm(candidate[:3, 3] - first[:3, 3]))
            rotation = first[:3, :3].T @ candidate[:3, :3]
            delta_rad = math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
            scope = self.provider.config.get('scope') or {}
            bound = self.provider.config.get('center_bound') or {}
            budget = bound.get('geometry_error_m')
            cell = scope.get('cell_m', .125)
            envelope = .3447517215 + bound.get('max_offset_m', 0) + (
                budget if type(budget) in (int, float) else 0)
            outer = math.ceil((max(abs(scope.get('left_m', 0)),
                                   abs(scope.get('right_m', 0))) +
                               envelope + cell) / cell) * cell
            far = math.ceil((scope.get('far_m', 0) + envelope + cell) / cell) * cell
            radius_m = math.hypot(outer, far)
            field_error = delta_m + radius_m * math.sin(delta_rad)
            if (type(budget) not in (int, float) or not math.isfinite(budget) or
                    budget <= 0 or not bound.get('source') or
                    delta_rad >= math.radians(10) or field_error > budget):
                self.provisional_relocalization = {'T_old_anchor_new_anchor': candidate,
                    'new_reference_epoch': pose['reference_epoch'],
                    'new_source_frame_id': frame.frame_id, 'quality': quality}
                return {**pose, 'relocalization': {'status': 'cross_view_budget_exceeded',
                    'observed_disagreement_m': field_error,
                    'field_error_budget_m': budget}}
            verified = {'status': 'verified', 'method': 'VisualMap',
                'old_source_epoch': old.get('anchor_source_epoch', old['source_epoch']),
                'old_reference_epoch': old.get('anchor_reference_epoch',
                                               old['reference_epoch']),
                'old_source_frame_id': old['source_frame_id'],
                'old_keyframe_frame_id': old['source_frame_id'],
                'old_task_forward_anchor': (self.provider.config.get('task_axis') or
                                            {}).get('task_forward_anchor'),
                'new_source_epoch': self.capture.epoch,
                'new_reference_epoch': pose['reference_epoch'],
                'new_source_frame_id': frame.frame_id,
                'first_new_frame_id': prior['new_source_frame_id'],
                'second_new_frame_id': frame.frame_id,
                'T_old_anchor_new_anchor': first.tolist(),
                'translation_error_bound_m': delta_m,
                'rotation_error_bound_deg': math.degrees(delta_rad),
                'field_error_budget_m': budget,
                'field_error_budget_source': bound.get('source'),
                'source': '双当前视图与旧关键帧PnP一致性；开发预算，非外部真值界',
                'quality': {'direct_pnp': prior['quality'],
                    'second_view_independent': quality,
                    'consistency_disagreement': {'translation_m': delta_m,
                        'rotation_deg': math.degrees(delta_rad)},
                    'observed_disagreement_m': field_error,
                    'scope_radius_m': radius_m}}
            self.verified_relocalization = verified
            self.provisional_relocalization = None
            self.head_approach.reset()
            return {**pose, 'relocalization': verified}
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            self.provisional_relocalization = None
            return {**pose, 'relocalization': {'status': 'relocalization_failed',
                                               'reason': str(error)}}

    def _fast_finished(self, future):
        try:
            self.loop.call_soon_threadsafe(self._accept_fast, future)
        except RuntimeError:
            pass  # 本轮已结束，旧worker结果不得回灌新任务。
        with self.lock:
            next_job, self.fast_pending = self.fast_pending, None
            if (next_job is not None and
                    time.monotonic_ns() >= next_job[0][3] + 500_000_000):
                self.dropped_fast += 1
                next_job = None
            if self.closed or next_job is None:
                self.fast_running = False
            else:
                self._submit_fast(next_job)

    def _accept_fast(self, future):
        if self.closed:
            return
        try:
            job, front, row, pose, approach, frontier = future.result()
        except Exception as error:
            self._diagnostic(self.capture.seq, -1, f'fast_pose_failed:{error}')
            return
        frame, bridge, depth_path, observed_ns, epoch = job
        self.capture.record({'kind': 'front_approach', 'session': self.capture.session,
            'sourceEpoch': epoch, 'sourceFrameId': frame.frame_id,
            'observedNs': observed_ns, 'status': approach['status'],
            'imminent': approach['imminent'],
            'posePendingReplaced': self.dropped_fast,
            'plannerPendingReplaced': self.dropped_pending,
            'longWindow': approach.get('long_window'),
            'shortWindow': approach.get('short_window'),
            'sameSurface': approach.get('same_surface')})
        if frontier is not None:
            self.capture.record({'kind': 'unknown_frontier_fast',
                'session': frame.session_id, 'sourceEpoch': epoch,
                'sourceFrameId': frame.frame_id, 'captureSeq': int(front['seq']),
                'sdkDepthFrameNumber': frame.depth_frame_id,
                'status': frontier.get('status'),
                'distanceToNewUnknownM': frontier.get('distanceToNewUnknownM'),
                'observedNs': observed_ns,
                'deadlineNs': frontier.get('deadlineNs')})
        if (epoch != self.capture.epoch or self.source.closed or
                time.monotonic_ns() >= observed_ns + 500_000_000):
            return
        if front.get('clearConfirmed'):
            with self.source.lock:
                self.source.completed_independent.pop('front_surface', None)
        if frontier and frontier.get('status') == 'frontier_clear':
            with self.source.lock:
                self.source.completed_independent.pop('unknown_frontier', None)
        if approach['imminent']:
            self.source.bind_frame(row, epoch, int(front['seq']), observed_ns)
            try:
                self.source.request('front_surface', epoch, int(front['seq']),
                    observed_ns + 500_000_000)
            finally:
                self.source.clear_frame()
        elif frontier and frontier.get('status') == 'approaching_unknown':
            self.source.bind_frame({'unknown_frontier': frontier}, epoch,
                int(front['seq']), observed_ns)
            try:
                self.source.request('unknown_frontier', epoch, int(front['seq']),
                    frontier['deadlineNs'], observed_ns=observed_ns)
            finally:
                self.source.clear_frame()
        elif frontier and frontier.get('status') == 'current_conflict':
            pass  # 本帧新强弱/低地风险交原危险门；不能把未知说成已清。
        elif self.source.active_key is not None and self.source.active_key[0] == 'unknown_frontier':
            self.source.cancel('当前新前缘已核清或来源失效')
        elif (self.source.active_key is not None and
              self.source.active_key[0] == 'front_surface'):
            self.source.cancel_independent_loss(allow_tail=front['status'] == 'unknown')
        slow_job = (*job, pose)
        with self.lock:
            if self.running:
                if self.pending is not None:
                    self.dropped_pending += 1
                self.pending = slow_job
            else:
                self._submit(slow_job)

    def _submit(self, job):
        self.running = True
        future = self.pool.submit(self._calculate, job)
        future.add_done_callback(self._finished)

    def _calculate(self, job):
        frame, bridge, depth_path, observed_ns, epoch, pose = job
        with self.provider_lock:
            with self.lock:
                ready, self.ready_static = self.ready_static, None
                stop_receipt, self.pending_stop_receipt = self.pending_stop_receipt, None
            refreshed = (self.provider.apply_static_refresh(ready,
                now_s=time.monotonic()) if ready is not None else 0)
            if stop_receipt is not None:
                try:
                    self.provider.note_independent_stop_completed(*stop_receipt[:2],
                        now_ns=stop_receipt[2])
                except ValueError:
                    pass
            result = self.provider.process(frame, depth_path, observed_ns=observed_ns,
                now_ns=time.monotonic_ns(), boot_id=self.capture.capture_boot_id,
                source_epoch=epoch, bridge=bridge, clock_id=self.source.clock_id,
                pose_override=pose,
                startup_confirmed=getattr(self.capture, 'startup_forward_confirmed', False))
            result['_sample_job'] = self.provider.take_sample_job()
            result['sampled_static_refreshed_old_cells'] = refreshed
            return result

    def confirm_scene(self):
        with self.provider_lock:
            return self.provider.confirm_controlled_scene(
                no_other_movers=True, chair_stationary=True)

    def mark_started(self, risk_id, epoch, seq):
        with self.source.lock:
            if (risk_id != self.source._risk_id or epoch != self.capture.epoch or
                    self.source.active_key is None or
                    self.source.active_key[0] not in ('front_surface', 'unknown_frontier')):
                return False
            self.source.started_independent_ids.add(risk_id)
        return True

    def mark_completed(self, risk_id, epoch, seq):
        with self.source.lock:
            if (risk_id != self.source._risk_id or epoch != self.capture.epoch or
                    self.source.active_key is None or
                    self.source.active_key[0] not in ('front_surface', 'unknown_frontier')):
                return False
            phrase = self.source.active_key[0]
            self.source.completed_independent[phrase] = risk_id
            # 完整回执只结束当前播报权限；同一近块的已交付记忆保留到真实clear。
            self.source.cancel('短停已完整交付，撤当前播放权限')
        if phrase == 'front_surface':
            with self.lock:
                self.pending_stop_receipt = (risk_id, epoch, time.monotonic_ns())
        return True

    def _finished(self, future):
        try:
            self.loop.call_soon_threadsafe(self._accept_future, future)
        except RuntimeError:
            pass
        with self.lock:
            next_job, self.pending = self.pending, None
            if self.closed or next_job is None:
                self.running = False
            else:
                self._submit(next_job)

    def _enqueue_static(self, job):
        if self.sample_counter is None:
            return
        with self.lock:
            if self.closed:
                return
            if self.static_running:
                self.static_pending = job
            else:
                self._submit_static(job)

    def _submit_static(self, job):
        self.static_running = True
        future = self.static_pool.submit(self._calculate_static, job)
        future.add_done_callback(self._finished_static)

    def _calculate_static(self, job):
        checked = make_checked_endpoints(job['spec'], job['base'],
            sample_counter=self.sample_counter)
        if (checked['depth_sha256'] != job['expected_depth_sha256'] or
                checked['spec_sha256'] != job['expected_spec_sha256']):
            raise ValueError('后台原Z16或几何输入已更换，丢弃晚到样本')
        return self.provider.bypass.prepare_static_refresh(
            job['spec'], job['base'], job['pose'], job['task'], job['scene'],
            checked, job['identity_repr'])

    def _finished_static(self, future):
        try:
            prepared = future.result()
        except Exception as error:
            self.loop.call_soon_threadsafe(self._diagnostic, self.capture.seq, -1,
                f'sampled_static_refresh_failed:{error}')
            prepared = None
        with self.lock:
            if not self.closed and prepared is not None:
                if (self.ready_static is None or
                        prepared['observed_s'] > self.ready_static['observed_s']):
                    self.ready_static = prepared
            next_job, self.static_pending = self.static_pending, None
            if self.closed or next_job is None:
                self.static_running = False
            else:
                self._submit_static(next_job)

    def _diagnostic(self, seq, observed_ns, reason):
        if not self.closed:
            self.capture.record({'kind': 'guidance_provider', 'session': self.capture.session,
                'sourceEpoch': self.capture.epoch, 'seq': seq,
                'observedNs': observed_ns, 'reason': reason,
                'status': 'unknown', 'boxNs': time.monotonic_ns()})

    def _accept_future(self, future):
        if self.closed:
            return
        try:
            result = future.result()
        except Exception as error:
            self._diagnostic(self.capture.seq, -1, f'provider_failed:{error}')
            return
        sample_job = result.pop('_sample_job', None)
        self.last_result = result
        if (result['source_epoch'] == self.capture.epoch and
                time.monotonic_ns() < result['observed_ns'] + 500_000_000):
            self.frontier_snapshot = result.get('frontier_snapshot')
        now_ns = time.monotonic_ns()
        fact_file = self.capture.out / (
            f"guidance_fact_epoch{result['source_epoch']}_"
            f"depth{result['policy_fact']['sequence']}.json")
        try:
            fact_file.write_text(json.dumps({
                'schema': 'classroom-guidance-frame-audit.v1',
                'policy_fact': result['policy_fact'],
                'task_snapshot': result.get('task_snapshot'),
                'missing': result['missing'],
                'pose': result['pose'],
                'observed_ns': result['observed_ns'],
                'evaluated_ns': result['evaluated_ns']},
                ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
        except (OSError, TypeError, ValueError) as error:
            self._diagnostic(self.capture.seq, result['observed_ns'],
                             f'guidance_fact_save_failed:{error}')
            return
        self.capture.record({'kind': 'guidance_frame_audit',
            'session': result['session_id'], 'sourceEpoch': result['source_epoch'],
            'sourceFrameId': result['source_frame_id'], 'factFile': str(fact_file)})
        context = result.get('classroom_pose')
        if context is not None:
            context_file = self.capture.out / (
                f"classroom_pose_epoch{context['source_epoch']}_"
                f"rgb{context['rgb_frame_id']}_depth{context['depth_frame_id']}.json")
            try:
                context_file.write_text(json.dumps(context, ensure_ascii=False,
                    separators=(',', ':')), encoding='utf-8')
                self.capture.record({'kind': 'classroom_pose',
                    'session': context['session_id'], 'sourceEpoch': context['source_epoch'],
                    'sourceFrameId': context['source_frame_id'],
                    'referenceEpoch': context['reference_epoch'],
                    'contextFile': str(context_file), 'depthFile': context['depth_file'],
                    'colourFile': context['colour_file'], 'observedNs': result['observed_ns']})
            except (OSError, TypeError, ValueError) as error:
                self._diagnostic(self.capture.seq, result['observed_ns'],
                                 f'classroom_pose_save_failed:{error}')
        if result.get('config_changed'):
            try:
                self.source.queue.put_nowait({'type': 'guidance.policy_revoke',
                    'reason': 'candidate_config_reloaded',
                    'session_id': result['session_id'],
                    'source_epoch': result['source_epoch'],
                    'timestamp_mono_ms': now_ns // 1_000_000})
            except queue.Full:
                self.source.dropped += 1
        bypass = result['bypass']
        self.capture.record({'kind': 'guidance_provider', 'session': self.capture.session,
            'sourceEpoch': result['source_epoch'], 'sourceFrameId': result['source_frame_id'],
            'observedNs': result['observed_ns'], 'evaluatedNs': result['evaluated_ns'],
            'publishedNs': now_ns, 'poseState': result['pose'].get('tracking'),
            'bypassState': bypass.get('status'),
            'leftState': (bypass.get('left') or {}).get('status'),
            'rightState': (bypass.get('right') or {}).get('status'),
            'missing': result['missing'], 'movementPermission': False})
        if (result['source_epoch'] != self.capture.epoch or self.source.closed
                or now_ns >= result['observed_ns'] + 500_000_000):
            return
        clear = result.get('slow_frontier_clear') or {}
        if (clear.get('session_id') == result['session_id'] and
                clear.get('source_epoch') == result['source_epoch'] and
                clear.get('source_frame_id') == result['source_frame_id'] and
                clear.get('observed_ns') == result['observed_ns'] and
                type(clear.get('valid_until_ns')) is int and
                now_ns < clear['valid_until_ns']):
            with self.source.lock:
                active = self.source.active_key
            if (active is not None and active[0] == 'unknown_frontier' and
                    active[1] == result['source_epoch'] and
                    active[2] == clear.get('capture_seq')):
                self.source.cancel('同一原帧完整空间复核已清未知前缘')
        fact = result['policy_fact']
        message = {'schema_version': 'interaction.v0.1',
            'type': 'guidance.policy_evidence',
            'producer': {'role': 'main_control', 'instance_id': self.source.producer_id},
            'clock_id': self.source.clock_id, 'evidence_mode': 'live',
            'timestamp_mono_ms': now_ns // 1_000_000,
            'data': {'fact': fact}}
        try:
            self.source.queue.put_nowait(message)
        except queue.Full:
            self.source.dropped += 1
        if sample_job is not None:
            self._enqueue_static(sample_job)

    def close(self):
        with self.lock:
            self.closed = True
            self.pending = None
            self.fast_pending = None
        self.fast_pool.shutdown(wait=False, cancel_futures=True)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.static_pool.shutdown(wait=False, cancel_futures=True)
        self.front.clear()
        self.head_approach.reset()
        self.source.close()

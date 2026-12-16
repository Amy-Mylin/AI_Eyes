"""单会话逐帧编排：统一帧→导航→有限控制状态→大屏只读负载。"""

from __future__ import annotations

import math
import copy
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from replay_clock import ReplayClock
from route_rejoin import RouteTask


ROOT = Path(__file__).resolve().parents[2]
for module in ('sensor_input', 'route_navigation', 'guidance_control', 'spatial_check'):
    sys.path.insert(0, str(ROOT / 'Main_Control' / module))
sys.path.insert(0, str(ROOT / 'AI_Visualization/View_Code/adapters'))
from navigation import Frame, NavigationPipeline  # noqa: E402
from task_direction import TaskDirectionProvider  # noqa: E402
from control import GuidanceControl  # noqa: E402
from check import validate_intrinsics  # noqa: E402
from engine import SpatialEngine, rigid  # noqa: E402
from probe_depth_decision_guidance import validate_pair  # noqa: E402
from integration_projection import pose_from_tracker, navigation_from_route, guidance_from_message, spatial_development_from_v2, spatial_from_v2  # noqa: E402


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def raw_intrinsics(item):
    if not isinstance(item, dict) or len(item.get('size_hw', [])) != 2:
        raise ValueError('当前流内参缺失')
    height, width = item['size_hw']
    return {'width': width, 'height': height, 'fx': item['fx'], 'fy': item['fy'],
            'ppx': item['cx'], 'ppy': item['cy'], 'model': item['model'],
            'coeffs': item['coeffs']}


def frame_from_packet(packet, source_capture, stream_id):
    """只逆向映射同包标定字段；缺项拒绝，不借其他批次清单。"""
    meta = packet.meta
    source = meta['source']
    stamps = meta['timestamps']
    calibration = meta['calibration']
    intr = calibration['intrinsics']
    extr = calibration.get('depth_to_color_device_report')
    if not isinstance(extr, dict) or not extr.get('rotation') or not extr.get('translation'):
        raise ValueError('同批 depth_to_color 设备外参缺失')
    frame_id = source.get('sample_id') or source.get('frame_id')
    rgb_number, depth_number = source.get('rgb_frame'), source.get('depth_frame')
    if (not frame_id and source.get('kind') == 'realsense_live'
            and type(rgb_number) is int and type(depth_number) is int):
        frame_id = f'd{depth_number}-r{rgb_number}'
    if (not isinstance(frame_id, str) or not frame_id
            or type(rgb_number) is not int or type(depth_number) is not int
            or packet.rgb_bgr is None or packet.depth_z16 is None):
        raise ValueError('当前 RGB/深度原帧身份或图像缺失')
    raw = {'color': raw_intrinsics(intr['rgb']), 'depth': raw_intrinsics(intr['depth']),
           'depth_to_color': extr, 'depth_scale_m': calibration['depth_scale_m']}
    return Frame(source_capture=source_capture, run_id=meta['run_id'], session_id=meta['session_id'],
                 stream_id=stream_id, frame_id=frame_id, rgb_frame_id=rgb_number,
                 depth_frame_id=depth_number, rgb_timestamp_ms=stamps['rgb_ms'],
                 depth_timestamp_ms=stamps['depth_ms'], clock=stamps['rgb_clock'],
                 depth_clock=stamps['depth_clock'], rgb=packet.rgb_bgr,
                 depth=packet.depth_z16, calibration=raw)


class IntegrationRuntime:
    """文件源和 SharedInput 可订阅同一 handle_packet；现场额外依据由调用方提供。"""

    def __init__(self, *, source_capture: str, stream_id: str, route=None,
                 mode='offline_replay', task_id='integration-review', fixture_mode=False,
                 verify_task_event=None, verify_live_clock=None, expected_session_id=None,
                 verify_space_context=None, perception_bridge=None, live_now_source_ms=None,
                 route_destination=None):
        if not source_capture or not stream_id or mode not in ('offline_replay', 'live'):
            raise ValueError('采集批次、流和运行模式必须明确')
        self.source_capture, self.stream_id = source_capture, stream_id
        self.expected_session_id = expected_session_id
        self.route_package = route
        self.mode, self.task_id = mode, task_id
        self.verify_live_clock = verify_live_clock
        self.live_now_source_ms = live_now_source_ms
        self.verify_space_context = verify_space_context
        self.perception_bridge = perception_bridge
        self.pipeline = NavigationPipeline(mode=mode)
        self.route_task = (RouteTask(route, task_id=task_id, mode=mode,
                                     destination=route_destination or '已加载开发路线的末端（未指定实际目的地）')
                           if route is not None else None)
        self.spatial_engine = SpatialEngine()
        self.spatial_known = {}
        self.guidance = GuidanceControl(instance_id='integration-runtime', fixture_mode=fixture_mode)
        def verify_initial(event):
            if fixture_mode:
                return event.get('evidence_mode') == 'synthetic_state'
            return verify_task_event(event) is True if verify_task_event is not None else False
        self.task_direction = TaskDirectionProvider(verify_initial_event=verify_initial)
        self.clock = None
        self.session_id = None
        self.last_sequence = -1
        self.last_capture_ms = None
        self.last_frame_id = None
        self.last_clock_packet = None
        self.route_resume_clock_pending = False
        self.last_pose = None
        self.last_route = None
        self.last_task = None
        self.last_spatial = None
        self.space_deadline_s = None
        self.last_perception = None
        self.last_task_display = None
        self.ended = False
        self.paused = False
        self.user_task_state = 'active'
        # 保存路线必须先于查询帧；跨设备时钟映射另需上游独立核验。
        self.route_reference_end_ms = max(node['rgb_timestamp_ms'] for node in route['nodes']) if route else None

    def _control(self, message):
        responses = self.guidance.handle(message)
        display = []
        for item in responses:
            if item['type'] in ('guidance.event', 'output.cancel', 'output.cancel.result', 'playback.status'):
                display.append({'type': 'guidance', 'data': guidance_from_message(
                    item, self.task_id, f'{self.source_capture}:{self.session_id or "no-session"}')})
        return responses, display

    def _verified_resume_time(self, packet=None):
        """仅取经独立核验的相机来源时钟，不比较控制器单调时钟。"""
        packet = packet if packet is not None else self.last_clock_packet
        if (self.mode != 'live' or packet is None or self.clock is None
                or self.clock.time_domain != 'timestamp_domain.system_time'
                or self.live_now_source_ms is None or self.verify_live_clock is None):
            return None
        stamps = packet.meta.get('timestamps') or {}
        if any(stamps.get(key) != self.clock.time_domain for key in ('rgb_clock', 'depth_clock')):
            return None
        try:
            now = self.live_now_source_ms()
            if (finite(now) and (self.clock.now_ms is None or now >= self.clock.now_ms)
                    and self.verify_live_clock(packet, now) is True):
                return now
        except (ValueError, TypeError, RuntimeError):
            pass
        return None

    def _resume_route_task(self):
        boundary = self._verified_resume_time() if self.mode == 'live' else None
        self.route_task.control('resume', now_ms=boundary)
        self.route_resume_clock_pending = self.mode == 'live' and boundary is None
        if self.route_resume_clock_pending:
            self.route_task.revoke_evidence('resume_source_clock_unverified')

    def handle_control(self, message):
        """只转交正式控制/连接/回执；不自行产生已播放或已停声事实。"""
        typ = message.get('type')
        playback_key = None
        before_playback = None
        before_cancel = None
        if typ == 'playback.status':
            data = message.get('data') or {}
            playback_key = f"{data.get('source_event_id')}:{data.get('utterance_id')}:{data.get('segment_index')}"
            before_playback = copy.deepcopy(self.guidance.playback.get(playback_key))
        elif typ == 'output.cancel.result':
            before_cancel = copy.deepcopy(self.guidance.cancel_requests.get(message.get('request_id')))
        responses, display = self._control(message)
        if (typ == 'playback.status' and self.guidance.playback.get(playback_key) is not None
                and self.guidance.playback[playback_key] != before_playback):
            display.append({'type': 'guidance', 'data': guidance_from_message(
                message, self.task_id, f'{self.source_capture}:{self.session_id or "fixture"}')})
        if (typ == 'output.cancel.result' and self.guidance.cancel_requests.get(message.get('request_id')) is not None
                and self.guidance.cancel_requests[message['request_id']] != before_cancel):
            display.append({'type': 'guidance', 'data': guidance_from_message(
                message, self.task_id, f'{self.source_capture}:{self.session_id or "fixture"}')})
        for item in responses:
            if item['type'] != 'control.result' or item.get('data', {}).get('accepted') is not True:
                continue
            mode = item['data'].get('actual_mode')
            # 控制器幂等重发保留历史业务回包；只按其当前真实模式改展示状态。
            if mode != self.guidance.mode:
                continue
            status = ('paused' if mode == 'paused' else 'completed' if mode == 'idle'
                      else 'active' if mode in ('active_local', 'active_route') else None)
            if status is None:
                continue
            self.user_task_state = status
            if self.route_task is not None:
                if status == 'completed':
                    self.route_task.control('end')
                elif status == 'paused' and self.route_task.status == 'active':
                    self.route_task.control('pause')
                elif status == 'active' and self.route_task.status == 'paused':
                    self._resume_route_task()
            if status in ('paused', 'completed'):
                if self.clock:
                    for kind in ('pose', 'route', 'space'):
                        self.clock.revoke(kind)
                if status == 'completed':
                    self.spatial_engine.reset()
                    if self.perception_bridge is not None:
                        self.last_perception = self.perception_bridge.status('user_ended')
            title = f'引导{status}；控制器已接收；输出回执单独核'
            key = (status, title, None)
            if key != self.last_task_display:
                self.last_task_display = key
                task_display = {'type': 'task', 'data': {
                    'taskId': self.task_id, 'mode': 'navigation', 'status': status,
                    'executor': 'integration-runtime', 'title': title}}
                if status == 'active':
                    display.insert(0, task_display)
                else:
                    display.append(task_display)
        return {'kind': 'control', 'input_type': message['type'], 'responses': responses,
                'route_task': self.route_task.snapshot() if self.route_task else None,
                'dashboard_events': display}

    def declare_task_reference(self, vector_anchor, declaration, *, now_source_ms=None):
        """仅接已有显式初始化事件；普通 control.intent 不会调用此方法。"""
        if self.last_pose is None:
            return {'accepted': False, 'reason': 'local_pose_missing'}
        return self.task_direction.declare_initial(self.last_pose, vector_anchor,
                                                   declaration, now_ms=now_source_ms)

    def _task_event(self, task, status='active'):
        title = f"任务参考{task['task_status']}；身体方向{task['body_direction_status']}；仅观察"
        data = {'taskId': self.task_id, 'mode': 'navigation', 'status': status,
                'executor': 'integration-runtime', 'title': title[:160]}
        key = (status, title, task.get('task_reference_epoch'))
        if key == self.last_task_display:
            return None
        self.last_task_display = key
        return {'type': 'task', 'data': data}

    def _revoke(self, reason, now_ms=None):
        if self.route_task is not None:
            if reason in ('eof', 'subset_end'):
                self.route_task.control('end')
            else:
                self.route_task.revoke_evidence(reason)
        if self.clock:
            self.clock.revoke('pose')
            self.clock.revoke('route')
            self.clock.revoke('space')
        self.spatial_engine.reset()
        self.spatial_known.clear()
        self.last_spatial = None
        self.space_deadline_s = None
        if self.perception_bridge is not None:
            self.last_perception = self.perception_bridge.status('source_eof' if reason == 'eof' else reason)
        pose = self.pipeline.local.reset()
        pose['reason'] = reason
        self.last_task = self.task_direction.observe(pose, now_ms=now_ms)
        self.pipeline.route = None
        self.last_pose = pose
        self.last_route = None
        responses, display = self._control({'type': 'guidance.connection',
                                            'timestamp_mono_ms': int(now_ms or 0),
                                            'data': {'connected': False}})
        task_status = 'completed' if reason in ('eof', 'subset_end') else 'paused'
        task_event = self._task_event(self.last_task, task_status)
        if task_event:
            display.append(task_event)
        if pose.get('frame_id') and self.session_id:
            display.insert(0, {'type': 'pose', 'data': pose_from_tracker(
                pose, self.task_id, f'{self.session_id}:{pose["frame_id"]}')})
        return {'kind': 'revocation', 'reason': reason, 'pose': pose,
                'now_source_ms': now_ms,
                'task_direction': self.last_task,
                'route_state': 'revoked', 'guidance_responses': responses,
                'route_task': self.route_task.snapshot() if self.route_task else None,
                'dashboard_events': display}

    def handle_packet(self, packet, *, evaluation_source_ms=None, spatial_context=None,
                      navigation_context=None):
        processing_started = time.perf_counter()
        if self.ended or self.paused:
            raise ValueError('源已结束或暂停；旧帧不能续期')
        if self.user_task_state == 'completed':
            return {'kind': 'ignored_task_completed', 'session_id': self.session_id,
                    'source_sequence': packet.meta.get('sequence'), 'dashboard_events': [],
                    'route_task': self.route_task.snapshot() if self.route_task else None,
                    'reason': 'user_ended_old_task'}
        if spatial_context is not None and spatial_context.get('mode') == 'synthetic_fixture':
            return self._fixture_spatial(packet, spatial_context)
        meta = packet.meta
        if self.expected_session_id is not None and meta.get('session_id') != self.expected_session_id:
            return self._revoke('原采集session与预期不一致')
        origin = meta.get('source') or {}
        recorded_scene = (origin.get('kind') in ('scene_capture', 'owner_file') or
                          origin.get('kind') == 'recorded_replay'
                          and origin.get('original_kind') == 'scene_capture')
        if self.mode == 'live' and (origin.get('kind') not in ('realsense_live', 'dual_live')
                                    or self.verify_live_clock is None
                                    or self.live_now_source_ms is None
                                    or self.verify_live_clock(packet, evaluation_source_ms) is not True):
            return self._revoke('实时来源或独立时钟映射未验证')
        if ((recorded_scene and meta.get('run_id') != self.source_capture)
                or (origin.get('kind') == 'realsense_live'
                    and meta.get('run_id') != self.source_capture)
                or (origin.get('kind') == 'dual_live'
                    and meta.get('run_id') != self.source_capture)
                or (not recorded_scene
                    and origin.get('kind') not in ('realsense_live', 'dual_live')
                    and origin.get('capture_id') != self.source_capture)
                or (origin.get('stream_id') is not None
                    and origin['stream_id'] != self.stream_id)):
            return self._revoke('采集或流身份不匹配')
        stamps = meta['timestamps']
        rgb_only = packet.depth_z16 is None or not meta['validity'].get('depth_geometry')
        capture_ms = stamps.get('rgb_ms') if rgb_only else stamps.get('depth_ms')
        clock_domain = stamps.get('rgb_clock') if rgb_only else stamps.get('depth_clock')
        evaluation_ms = capture_ms if evaluation_source_ms is None else evaluation_source_ms
        if self.mode == 'live' and evaluation_source_ms is None:
            return self._revoke('实时源缺同时间域评估时钟')
        if (not finite(capture_ms) or not finite(evaluation_ms)
                or evaluation_ms < capture_ms or not clock_domain
                or not rgb_only and stamps.get('rgb_clock') != stamps.get('depth_clock')):
            return self._revoke('源时间/时间域无效', evaluation_ms if finite(evaluation_ms) else 0)
        if self.session_id is None:
            self.session_id = meta['session_id']
            self.clock = ReplayClock(self.session_id, clock_domain)
        if meta['session_id'] != self.session_id or clock_domain != self.clock.time_domain:
            return self._revoke('会话或时间域变化；须新建运行实例', evaluation_ms)
        if self.mode == 'live' and self.route_task is not None and self.route_task.status == 'active':
            if self.route_resume_clock_pending:
                boundary = self._verified_resume_time(packet)
                if boundary is None:
                    return self._revoke('resume_source_clock_unverified', evaluation_ms)
                self.route_task.resume_after_ms = max(boundary, self.route_task.last_time or boundary)
                self.route_resume_clock_pending = False
                return self._revoke('resume_boundary_established_requires_new_frame', evaluation_ms)
            boundary = self.route_task.resume_after_ms
            if boundary is not None and any(not finite(stamps.get(key)) or stamps[key] <= boundary
                                             for key in ('rgb_ms', 'depth_ms')):
                return self._revoke('pre_resume_capture_queued', evaluation_ms)
        if self.clock.now_ms is not None and (capture_ms < self.clock.now_ms
                                               or evaluation_ms < self.clock.now_ms):
            return self._revoke('迟到帧早于当前回放时钟', evaluation_ms)
        sequence = meta['sequence']
        if (type(sequence) is not int or sequence <= self.last_sequence
                or self.last_capture_ms is not None and capture_ms <= self.last_capture_ms):
            return self._revoke('旧帧或倒序帧', evaluation_ms)
        self.last_sequence, self.last_capture_ms = sequence, capture_ms
        if self.mode == 'live':
            self.last_clock_packet = packet
        self.last_frame_id = meta['source'].get('sample_id') or meta['source'].get('frame_id')
        if rgb_only:
            return self._rgb_only_frame(packet, capture_ms, evaluation_ms)
        if (not packet.spatial_ready() or not meta['validity'].get('temporal')
                or evaluation_ms >= stamps['rgb_ms'] + 700):
            return self._revoke('源图像/时序无效或位姿已过期', evaluation_ms)
        try:
            frame = frame_from_packet(packet, self.source_capture, self.stream_id)
            depth = frame.calibration['depth']
            validate_intrinsics({
                'width': depth['width'], 'height': depth['height'], 'fx': depth['fx'], 'fy': depth['fy'],
                'cx': depth['ppx'], 'cy': depth['ppy'], 'distortion_model': depth['model'],
                'coefficients': depth['coeffs'], 'source': meta['calibration']['version'],
            }, frame.depth.shape[1], frame.depth.shape[0])
        except (KeyError, TypeError, ValueError) as error:
            return self._revoke(f'导航入参缺失：{error}', evaluation_ms)
        if (self.route_package is not None and self.pipeline.route is None
                and frame.rgb_timestamp_ms > self.route_reference_end_ms):
            self.pipeline.route = self.route_task.pipeline.route
        spatial_result = None
        route_input_evidence = None
        spatial_ms = 0.0
        pose_started = time.perf_counter()
        # 定位一次，先保留本帧候选，再检查空间，最后只提交一次路线状态。
        result = self.pipeline.locate_frame(frame, now_ms=evaluation_ms if self.mode == 'live' else None)
        pose, route_location = result['local_pose'], result['route_location']
        task = self.task_direction.observe(pose, now_ms=evaluation_ms)
        request = self.pipeline.route.reconnect_request(route_location) if route_location else None
        spatial_started = time.perf_counter()
        spatial_result = self._production_spatial(packet, frame, pose, task,
                                                  spatial_context, evaluation_ms)
        spatial_ms = (time.perf_counter() - spatial_started) * 1000
        if route_location is not None:
            body_vector, body_receipt, spatial_receipt = self._route_inputs(
                frame, pose, route_location, spatial_result, navigation_context, evaluation_ms)
            route_input_evidence = {'body_forward_route': body_vector,
                                    'body_receipt': body_receipt, 'spatial_receipt': spatial_receipt,
                                    'reconnect_request': request}
            consumed = self.route_task.consume_location(
                route_location, body_forward_route=body_vector, body_evidence=body_receipt,
                spatial=spatial_receipt, now_ms=evaluation_ms)
            result['navigation'] = consumed['navigation']
        pose_route_ms = (time.perf_counter() - pose_started) * 1000 - spatial_ms
        self.clock.set_epoch(str(pose['reference_epoch']))
        if pose['tracking'] == 'tracking' and pose.get('valid_until_ms', -1) > evaluation_ms:
            ttl = pose['valid_until_ms'] - capture_ms
            self.clock.publish('pose', frame.frame_id, sequence, capture_ms, ttl,
                               str(pose['reference_epoch']))
        else:
            self.clock.revoke('pose')
        route_location = result['route_location']
        navigation = result['navigation']
        if route_location and route_location.get('route_status') == 'localized' and route_location.get('valid_until_ms', -1) > evaluation_ms:
            self.clock.publish('route', frame.frame_id, sequence, capture_ms,
                               route_location['valid_until_ms'] - capture_ms,
                               str(pose['reference_epoch']))
        else:
            self.clock.revoke('route')
        if pose['tracking'] != 'tracking':
            self.clock.revoke('route')
        self.clock.advance(evaluation_ms)
        self.last_pose, self.last_route, self.last_task = pose, navigation, task
        projection_started = time.perf_counter()
        display = []
        task_event = self._task_event(task) if self.user_task_state == 'active' else None
        if task_event:
            display.append(task_event)
        remaining = pose.get('valid_until_ms') - evaluation_ms if pose.get('valid_until_ms') is not None else None
        display.append({'type': 'pose', 'data': pose_from_tracker(
            pose, self.task_id, f'{self.session_id}:{frame.frame_id}',
            remaining_ms=remaining if remaining and remaining > 0 else None)})
        if navigation and self.clock.valid('pose'):
            query = {**route_location, 'navigation': navigation}
            display.append({'type': 'navigation', 'data': navigation_from_route(
                self.route_package, query, self.task_id, f'{self.session_id}:{frame.frame_id}')})
        projection_ms = (time.perf_counter() - projection_started) * 1000
        perception_report = None
        perception_ms = 0.0
        if self.perception_bridge is not None:
            perception_started = time.perf_counter()
            try:
                perception_report, perception_event = self.perception_bridge.process(
                    packet, frame.frame_id, self.task_id)
            except Exception:
                perception_report, perception_event = self.perception_bridge.status('predict_or_publish_failed'), None
            self.last_perception = perception_report
            perception_ms = (time.perf_counter() - perception_started) * 1000
            if perception_event is not None:
                display.append({'type': 'perception', 'data': perception_event})
        if spatial_result is None:
            if self.last_spatial is not None:
                self.spatial_engine.reset()
                self.clock.revoke('space')
            self.last_spatial = None
            self.space_deadline_s = None
        else:
            self.last_spatial = spatial_result
        spatial_projection_started = time.perf_counter()
        if spatial_result is not None:
            published = spatial_context.get('publish_monotonic_s') if isinstance(spatial_context, dict) else None
            cutoff = self.space_deadline_s
            if finite(published) and finite(cutoff) and published >= spatial_result['evaluation_monotonic_s']:
                remaining = 1000 * (cutoff - published)
                if remaining > 0:
                    source_ref = f'{self.session_id}:{frame.frame_id}'
                    data = (spatial_from_v2(spatial_result, self.task_id, source_ref,
                                            evidence_mode='live', remaining_ms=min(500, remaining),
                                            source_frame_id=frame.frame_id,
                                            reference_epoch=pose['reference_epoch'])
                            if self.mode == 'live' else
                            spatial_development_from_v2(spatial_result, self.task_id, source_ref,
                                                        evidence_mode='recorded',
                                                        remaining_ms=min(500, remaining)))
                    display.append({'type': 'spatial', 'data': data})
        projection_ms += (time.perf_counter() - spatial_projection_started) * 1000
        if self.mode == 'live':
            current_live_ms = self.live_now_source_ms()
            if (not finite(current_live_ms) or current_live_ms < evaluation_ms
                    or self.verify_live_clock(packet, current_live_ms) is not True):
                return self._revoke('实时处理结束时钟映射无效', current_live_ms if finite(current_live_ms) else 0)
            self.clock.advance(current_live_ms)
            pose_deadline = pose.get('valid_until_ms')
            if pose['tracking'] == 'tracking' and (not finite(pose_deadline) or current_live_ms >= pose_deadline):
                self.clock.revoke('pose')
                self.clock.revoke('route')
                pose = {**pose, 'tracking': 'lost', 'reason': 'pose_expired_during_processing',
                        'T_anchor_camera': None, 'valid_until_ms': None,
                        'revoke_previous': True}
                navigation = ({**navigation, 'state': 'lost', 'reason': 'pose_expired_during_processing',
                               'actionable': False, 'live_actionable': False}
                              if navigation is not None else None)
                display = [item for item in display if item['type'] not in ('pose', 'navigation')]
                display.append({'type': 'pose', 'data': pose_from_tracker(
                    pose, self.task_id, f'{self.session_id}:{frame.frame_id}')})
                self.last_pose, self.last_route = pose, navigation
                if self.route_task is not None:
                    self.route_task.revoke_evidence('pose_expired_during_processing')
                task = {**task, 'task_status': 'unknown', 'task_direction': None,
                        'body_forward_anchor': None, 'valid_until_ms': None,
                        'reason': 'pose_expired_during_processing'}
                self.last_task = task
                display = [item for item in display if item['type'] != 'task']
                updated_task = self._task_event(task)
                if updated_task:
                    display.insert(0, updated_task)
            elif pose['tracking'] == 'tracking':
                for item in display:
                    if item['type'] == 'pose':
                        item['data']['sourceRemainingMs'] = min(
                            item['data'].get('sourceRemainingMs', 700),
                            pose_deadline - current_live_ms)
            if (route_location and finite(route_location.get('valid_until_ms'))
                    and current_live_ms >= route_location['valid_until_ms']):
                self.clock.revoke('route')
                display = [item for item in display if item['type'] != 'navigation']
                navigation = ({**navigation, 'state': 'lost', 'reason': 'route_expired_during_processing',
                               'actionable': False, 'live_actionable': False}
                              if navigation is not None else None)
                self.last_route = navigation
                if self.route_task is not None:
                    self.route_task.revoke_evidence('route_expired_during_processing')
            if spatial_result is not None:
                clock_now = spatial_context.get('current_monotonic_s') if isinstance(spatial_context, dict) else None
                space_now = clock_now() if callable(clock_now) else None
                cutoff = self.space_deadline_s
                if (not finite(space_now) or not finite(cutoff)
                        or space_now < spatial_result['evaluation_monotonic_s']
                        or space_now >= cutoff):
                    self.spatial_engine.reset()
                    self.clock.revoke('space')
                    spatial_result = None
                    self.last_spatial = None
                    self.space_deadline_s = None
                    display = [item for item in display if item['type'] != 'spatial']
                else:
                    for item in display:
                        if item['type'] == 'spatial':
                            item['data']['sourceRemainingMs'] = min(
                                item['data']['sourceRemainingMs'], 1000 * (cutoff - space_now))
            if self.perception_bridge is not None:
                latest = self.perception_bridge.feed.read()
                if not latest.available:
                    display = [item for item in display if item['type'] != 'perception']
                    perception_report = {'schema': 'object-observations.v1', 'available': False,
                                         'state': latest.state, 'reason': latest.reason,
                                         'age_ms': latest.age_ms, 'candidate_count': None,
                                         'candidates': None}
            if self.route_task is not None:
                current_route_task = self.route_task.tick(current_live_ms)
                if navigation and navigation.get('actionable') and not current_route_task['actionable']:
                    navigation = {**navigation, 'state': 'lost', 'actionable': False,
                                  'live_actionable': False, 'reason': current_route_task['reason']}
                    self.last_route = navigation
                    display = [item for item in display if item['type'] != 'navigation']
            if pose['tracking'] != 'tracking' or spatial_result is None:
                if self.route_task is not None:
                    self.route_task.revoke_evidence('pose_or_space_unavailable')
                _, cancelled_display = self._control({'type': 'guidance.connection',
                    'timestamp_mono_ms': int(current_live_ms), 'data': {'connected': False}})
                display.extend(cancelled_display)
        # 真实来源缺人体方向、地面变换、正式空间批准和播放器；控制器不收越级批准。
        missing = ['body_direction', 'verified_ground_transform', 'body_profile',
                   'spatial_approval', 'playback_output']
        if spatial_result is not None:
            missing = ['movement_permission', 'playback_output']
        if self.route_package is not None:
            missing.append('near_connection_unverified')
        if not meta['validity'].get('cross_pixel'):
            missing.append('verified_cross_pixel_calibration')
        if self.user_task_state == 'paused':
            self.clock.revoke('pose')
            self.clock.revoke('route')
            self.clock.revoke('space')
            if navigation is not None:
                navigation = {**navigation, 'actionable': False,
                              'live_actionable': False, 'reason': 'user_paused'}
            display = []
        processing_ms = (time.perf_counter() - processing_started) * 1000
        return {'kind': 'frame', 'run_id': meta['run_id'], 'session_id': self.session_id,
                'stream_id': self.stream_id, 'frame_id': frame.frame_id, 'sequence': sequence,
                'capture_timestamp_ms': capture_ms, 'capture_time_domain': stamps['depth_clock'],
                'evaluation_source_ms': evaluation_ms, 'calibration_version': meta['calibration']['version'],
                'pose': pose, 'route_location': route_location, 'navigation': navigation,
                'route_input_evidence': route_input_evidence,
                'route_task': self.route_task.snapshot() if self.route_task else None,
                'task_direction': task,
                'pose_valid': self.clock.valid('pose'), 'route_valid': self.clock.valid('route'),
                'spatial_status': spatial_result['verdict'] if spatial_result is not None else 'unknown',
                'spatial_reason': (spatial_result['reason'] if spatial_result is not None else
                                   '原深度内参已核；缺已验证地面变换、人体档案及身体方向，未运行完整通行判定'),
                'spatial_result': spatial_result,
                'perception_status': perception_report,
                'missing_dependencies': missing,
                'processing_ms': {'pose_route': round(max(0, pose_route_ms), 3),
                                  'spatial_engine_and_binding': round(spatial_ms, 3),
                                  'perception_bridge': round(perception_ms, 3),
                                  'model': perception_report.get('model_ms') if perception_report else None,
                                  'projection': round(projection_ms, 3),
                                  'total': round(processing_ms, 3)},
                'dashboard_events': display}

    def _rgb_only_frame(self, packet, capture_ms, evaluation_ms):
        meta = packet.meta
        source, stamps = meta['source'], meta['timestamps']
        intr = (meta.get('calibration') or {}).get('intrinsics', {}).get('rgb') or {}
        image = packet.rgb_bgr
        frame_id = self.last_frame_id
        if (self.perception_bridge is None or not isinstance(frame_id, str) or not frame_id
                or type(source.get('rgb_frame')) is not int
                or image is None or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or image.shape[:2] != tuple(intr.get('size_hw', ()))
                or evaluation_ms >= capture_ms + 700):
            return self._revoke('独立RGB来源、尺寸或时效无效', evaluation_ms)
        reset = self.pipeline.local.reset()
        if self.route_task is not None:
            self.route_task.revoke_evidence('depth_unavailable_rgb_independent')
        self.pipeline.route = None
        self.spatial_engine.reset()
        self.spatial_known.clear()
        self.clock.revoke('pose')
        self.clock.revoke('route')
        self.clock.revoke('space')
        self.clock.advance(evaluation_ms)
        pose = {**reset, 'frame_id': frame_id, 'source_capture': self.source_capture,
                'run_id': meta['run_id'], 'session_id': meta['session_id'],
                'stream_id': self.stream_id, 'rgb_timestamp_ms': capture_ms,
                'clock': stamps['rgb_clock'], 'tracking': 'lost',
                'reason': 'depth_unavailable_rgb_independent',
                'T_anchor_camera': None, 'valid_until_ms': None}
        self.last_pose = pose
        self.last_route = None
        self.last_spatial = None
        self.last_task = self.task_direction.observe(pose, now_ms=evaluation_ms)
        responses, control_display = self._control({'type': 'guidance.connection',
                                                     'timestamp_mono_ms': int(evaluation_ms),
                                                     'data': {'connected': False}})
        try:
            perception, event = self.perception_bridge.process(packet, frame_id, self.task_id)
        except Exception:
            perception, event = self.perception_bridge.status('predict_or_publish_failed'), None
        if perception.get('reason') in {
            'live_rgb_timebase_unverified', 'live_rgb_arrival_missing',
            'replay_rgb_timebase_missing', 'replay_rgb_time_mapping_missing',
            'rgb_arrival_clock_invalid', 'replay_epoch_changed',
        }:
            return self._revoke('独立RGB时基无效', evaluation_ms)
        self.last_perception = perception
        display = [{'type': 'pose', 'data': {
            'taskId': self.task_id, 'sourceRef': f'{self.session_id}:{frame_id}:depth_missing',
            'sourceFrameId': frame_id, 'tracking': 'lost',
            'referenceEpoch': pose['reference_epoch'], 'reason': pose['reason'],
            'coordinateFrame': 'rgb_optical_x_right_y_down_z_forward',
            'transform': None, 'sourceCapture': self.source_capture,
            'sourceRunId': meta['run_id'], 'sourceSessionId': self.session_id,
            'sourceStreamId': self.stream_id, 'captureTimestampMs': capture_ms,
            'captureClock': stamps['rgb_clock']}}]
        displayed = self._task_event(self.last_task)
        if displayed:
            display.insert(0, displayed)
        if event is not None:
            display.append({'type': 'perception', 'data': event})
        display.extend(control_display)
        if self.user_task_state == 'paused':
            display = []
        return {'kind': 'frame', 'frame_id': frame_id, 'session_id': self.session_id,
                'sequence': meta['sequence'], 'capture_timestamp_ms': capture_ms,
                'capture_time_domain': stamps['rgb_clock'], 'rgb_only': True,
                'pose': pose, 'pose_valid': False, 'route_location': None,
                'route_valid': False, 'spatial_status': 'unknown',
                'spatial_reason': '深度缺失；位姿、空间及路线行动撤销，二维RGB独立检查',
                'missing_dependencies': ['depth_geometry', 'near_connection_unverified',
                                         'movement_permission', 'playback_output'],
                'perception_status': perception, 'guidance_responses': responses,
                'dashboard_events': display}

    @staticmethod
    def _source_depth_matches(packet, spec, base):
        path = (Path(base) / spec['depth']['png']).resolve()
        source = packet.meta.get('source') or {}
        if (not path.is_file() or packet.depth_z16 is None
                or source.get('depth_path') is not None
                and path != Path(source['depth_path']).resolve()):
            return False
        with Image.open(path) as image:
            if image.format != 'PNG' or image.mode not in ('I', 'I;16'):
                return False
            pixels = np.asarray(image)
        # Pillow 在不同平台可把同一 Z16 PNG 解成 int32；先核范围再安全转型。
        if (pixels.ndim != 2 or not np.issubdtype(pixels.dtype, np.integer)
                or pixels.min() < 0 or pixels.max() > 65535
                or packet.depth_z16.dtype != np.uint16
                or packet.depth_z16.shape != pixels.shape):
            return False
        return np.array_equal(pixels.astype(np.uint16), packet.depth_z16)

    def _production_spatial(self, packet, frame, pose, task_direction, context, evaluation_ms):
        if context is None:
            return None
        if (self.guidance.fixture_mode or context.get('schema') != 'integration-spatial-context.v1'
                or context.get('mode') != 'production'
                or self.verify_space_context is None
                or self.verify_space_context(packet, context) is not True
                or pose.get('tracking') != 'tracking'
                or task_direction.get('task_status') != 'confirmed_by_upstream_event'
                or task_direction.get('body_forward_anchor') is not None):
            return None
        meta = packet.meta
        calibration = meta['calibration']
        cross = calibration.get('cross_pixel') or {}
        spec, task = context.get('spatial_input'), context.get('task')
        ground, profile, body_direction = (context.get(key) for key in
                                           ('ground_evidence', 'body_profile', 'body_direction_evidence'))
        if (not isinstance(spec, dict) or not isinstance(task, dict)
                or not isinstance(ground, dict) or not isinstance(profile, dict)
                or not isinstance(body_direction, dict)
                or context.get('session_id') != meta['session_id']
                or context.get('stream_id') != self.stream_id
                or context.get('calibration_version') != calibration['version']
                or context.get('camera_frame') != 'depth_optical'
                or not meta['validity'].get('cross_pixel')
                or cross.get('status') != 'verified'
                or cross.get('batch_id') != meta['session_id']
                or spec.get('session_id') != meta['session_id']
                or spec.get('source_frame_id') != frame.frame_id
                or spec.get('frame_number') != frame.depth_frame_id
                or spec.get('sdk_timestamp_ms') != frame.depth_timestamp_ms
                or spec.get('sdk_timestamp_domain') != frame.depth_clock
                or spec.get('calibration_version') != calibration['version']
                or spec.get('evaluation_mode') != ('live' if self.mode == 'live' else 'offline_replay')
                or spec.get('age_origin') != ('host_monotonic' if self.mode == 'live' else 'offline_injected')
                or spec.get('depth', {}).get('scale_m') != calibration['depth_scale_m']
                or ground.get('session_id') != meta['session_id']
                or ground.get('calibration_version') != calibration['version']
                or ground.get('camera_frame') != 'depth_optical'
                or ground.get('camera_to_world') != spec.get('camera_to_world')
                or profile.get('status') != 'ready_for_spatial_review'
                or profile.get('session_id') != meta['session_id']
                or profile.get('version') != spec.get('body_profile_version')
                or profile.get('body') != spec.get('body')
                or not finite(profile.get('valid_until_monotonic_s'))
                or not finite(ground.get('valid_until_monotonic_s'))
                or not finite(task.get('valid_until_monotonic_s'))
                or not finite(spec.get('frame_monotonic_s'))
                or not finite(spec.get('evaluation_monotonic_s'))
                or not finite(spec.get('max_age_s')) or spec['max_age_s'] <= 0
                or not spec['frame_monotonic_s'] <= spec['evaluation_monotonic_s']
                or spec['evaluation_monotonic_s'] >= min(
                    spec['frame_monotonic_s'] + spec['max_age_s'],
                    profile['valid_until_monotonic_s'], ground['valid_until_monotonic_s'],
                    task['valid_until_monotonic_s'])
                or body_direction.get('source_capture') != frame.source_capture
                or body_direction.get('run_id') != frame.run_id
                or body_direction.get('session_id') != meta['session_id']
                or body_direction.get('stream_id') != frame.stream_id
                or body_direction.get('frame_id') != frame.frame_id
                or body_direction.get('clock') != frame.clock
                or body_direction.get('reference_epoch') != pose['reference_epoch']
                or body_direction.get('vector_anchor') != task.get('body_forward_anchor')
                or not finite(body_direction.get('valid_until_ms'))
                or body_direction['valid_until_ms'] <= evaluation_ms
                or not finite(pose.get('valid_until_ms')) or pose['valid_until_ms'] <= evaluation_ms
                or not finite(task_direction.get('valid_until_ms'))
                or task_direction['valid_until_ms'] <= evaluation_ms
                or task.get('task_forward_anchor') != task_direction.get('task_direction')
                or task.get('task_source') != task_direction.get('direction_source')
                or not self._source_depth_matches(packet, spec, context.get('base_dir', '.'))):
            return None
        try:
            rotation = np.asarray(cross['rotation_row_major'], float).reshape(3, 3)
            translation = np.asarray(cross['translation_m'], float)
            t_rgb_depth = np.eye(4)
            t_rgb_depth[:3, :3] = rotation
            t_rgb_depth[:3, 3] = translation
            rigid(t_rgb_depth, 'T_rgb_depth')
            t_anchor_rgb = rigid(pose['T_anchor_camera'], 'T_anchor_rgb')
            # 同批已核 T_rgb_depth 把原深度光学点映到RGB光学系；左乘当前RGB局部位姿。
            t_anchor_depth = t_anchor_rgb @ t_rgb_depth
            depth_pose = {**pose, 'T_anchor_camera': t_anchor_depth.tolist(),
                          'frame_id': frame.frame_id, 'clock': frame.depth_clock,
                          'valid_until_ms': min(pose['valid_until_ms'],
                                                body_direction['valid_until_ms'],
                                                task_direction['valid_until_ms'])}
            result = self.spatial_engine.update(spec, Path(context['base_dir']), depth_pose, task)
            path_deadline = result.get('path_evidence_valid_until_monotonic_s')
            self.space_deadline_s = (min(path_deadline, profile['valid_until_monotonic_s'],
                                         ground['valid_until_monotonic_s'],
                                         task['valid_until_monotonic_s'])
                                     if finite(path_deadline) else None)
            return result
        except (KeyError, TypeError, ValueError, IndexError):
            return None

    def _route_inputs(self, frame, pose, location, spatial_result, context, now_ms):
        if (not isinstance(context, dict) or location is None
                or location.get('route_status') != 'localized'
                or pose.get('tracking') != 'tracking'
                or context.get('schema') != 'integration-route-context.v1'):
            return None, None, None
        body = context.get('body_direction_evidence')
        if (not isinstance(body, dict) or body.get('source_capture') != frame.source_capture
                or body.get('run_id') != frame.run_id or body.get('session_id') != frame.session_id
                or body.get('stream_id') != frame.stream_id or body.get('frame_id') != frame.frame_id
                or body.get('clock') != frame.clock
                or body.get('local_reference_epoch') != pose['reference_epoch']
                or body.get('evidence_mode') != ('synthetic' if self.guidance.fixture_mode else 'live')
                or not finite(body.get('valid_until_ms')) or body['valid_until_ms'] <= now_ms
                or not isinstance(body.get('source'), str) or not body['source']):
            return None, None, None
        try:
            vector = np.asarray(body['vector_anchor'], float)
            if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < .5:
                return None, None, None
            t_route_rgb = rigid(location['T_route_camera'], 'T_route_rgb')
            t_anchor_rgb = rigid(pose['T_anchor_camera'], 'T_anchor_rgb')
            # T_route_anchor = T_route_rgb × inv(T_anchor_rgb)，只变换独立身体向量。
            t_route_anchor = t_route_rgb @ np.linalg.inv(t_anchor_rgb)
            body_route = (t_route_anchor[:3, :3] @ vector).tolist()
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
            return None, None, None
        common = {key: getattr(frame, key) for key in
                  ('source_capture', 'run_id', 'session_id', 'stream_id', 'frame_id', 'clock')}
        binding = {'route_reference_epoch': location['reference_epoch'],
                   'route_id': location['route_id'], 'route_revision': location['route_revision'],
                   'route_anchor_id': location['route_anchor_id'],
                   'route_coordinate_frame': location['coordinate_frame']}
        body_receipt = {**common, **binding,
                        'valid_until_ms': min(body['valid_until_ms'], pose['valid_until_ms'],
                                              location['valid_until_ms']),
                        'source_ref': body['source']}
        # v2为候选且movement_permission=false：可送同源失效回执，不会变成通行许可。
        spatial_receipt = {**common, **binding,
                           'valid_until_ms': body_receipt['valid_until_ms'],
                           'connected_passage_valid': False,
                           'source_ref': f'integration:no_verified_connected_passage:{frame.frame_id}',
                           'reason': 'near_connection_unverified',
                           'movement_permission': False}
        deadline = context.get('spatial_deadline_rgb_ms')
        if (spatial_result is not None and spatial_result.get('movement_permission') is False
                and spatial_result.get('pose_source_frame_id') == frame.frame_id
                and spatial_result.get('map_reference_epoch') == pose['reference_epoch']
                and context.get('clock_mapping_source')
                and finite(deadline) and deadline > now_ms):
            spatial_receipt = {**common, **binding,
                               'valid_until_ms': min(deadline, body_receipt['valid_until_ms']),
                               'connected_passage_valid': False,
                               'source_ref': f"spatial-v2:{frame.frame_id}",
                               'movement_permission': False}
        return body_route, body_receipt, spatial_receipt

    def _fixture_spatial(self, packet, context):
        if (not self.guidance.fixture_mode or self.mode != 'offline_replay'
                or context.get('schema') != 'integration-spatial-context.v1'
                or packet.meta.get('source', {}).get('kind') != 'synthetic_fixture'):
            raise ValueError('合成空间必须使用显式离线fixture入口')
        source = context.get('event')
        oracle = context.get('authoritative_path_cells')
        if not isinstance(source, dict) or not isinstance(oracle, dict):
            raise ValueError('合成原事件或闭边权威来源缺失')
        spec, pose, task = (source[key] for key in ('spatial_input', 'pose', 'task'))
        base = Path(context['base_dir']).resolve()
        if (spec.get('development_fixture') is not True
                or spec.get('evidence_type') != 'synthetic_first_hit_z16'
                or packet.meta['session_id'] != spec['session_id']
                or packet.meta['sequence'] != spec['frame_number']
                or packet.meta['source'].get('sample_id') != spec['source_frame_id']
                or packet.meta['timestamps'].get('depth_ms') != spec['sdk_timestamp_ms']
                or packet.meta['timestamps'].get('depth_clock') != spec['sdk_timestamp_domain']
                or not self._source_depth_matches(packet, spec, base)):
            raise ValueError('合成FramePacket与原Z16/时间/来源不一致')
        if self.session_id is None:
            self.session_id = spec['session_id']
            self.clock = ReplayClock(self.session_id, 'offline_injected')
        if (spec['session_id'] != self.session_id or spec['frame_number'] <= self.last_sequence
                or self.last_capture_ms is not None
                and spec['frame_monotonic_s'] * 1000 <= self.last_capture_ms):
            raise ValueError('合成旧帧或会话变化不得续期')
        self.last_sequence = spec['frame_number']
        self.last_capture_ms = spec['frame_monotonic_s'] * 1000
        self.spatial_known[spec['source_frame_id']] = source
        spatial_started = time.perf_counter()
        result = self.spatial_engine.update(spec, base, pose, task)
        engine_ms = (time.perf_counter() - spatial_started) * 1000
        decision, _ = validate_pair(source, result, base,
                                    allowed_actions=('advance', 'detour_left', 'detour_right'),
                                    require_path_evidence=True,
                                    known_source_frames=self.spatial_known,
                                    allow_earlier_deadline=True,
                                    authoritative_path_cells=oracle)
        self.clock.set_epoch(str(pose['reference_epoch']))
        frame_ms = self.last_capture_ms
        self.clock.advance(frame_ms)
        if decision['actionable_in_replay']:
            limit = 1000 * (decision['valid_until_monotonic_s'] - spec['frame_monotonic_s'])
            self.clock.publish('space', spec['source_frame_id'], spec['frame_number'],
                               frame_ms, limit, str(pose['reference_epoch']))
        else:
            self.clock.revoke('space')
        self.clock.advance(spec['evaluation_monotonic_s'] * 1000)
        self.last_pose = pose
        self.last_frame_id = spec['source_frame_id']
        self.last_spatial = result
        return {'kind': 'frame', 'source_frame_id': spec['source_frame_id'],
                'session_id': spec['session_id'], 'pose': pose,
                'spatial_result': result, 'development_decision': decision,
                'space_valid': self.clock.valid('space'),
                'production_movement_permission': False,
                'processing_ms': {'spatial_engine_update': round(engine_ms, 3)},
                'evidence': 'synthetic_first_hit_fixture'}

    def tick(self, now_source_ms):
        if not finite(now_source_ms) or self.clock is None:
            raise ValueError('tick须使用当前来源时钟')
        self.clock.advance(now_source_ms)
        pose_event = self.pipeline.local.invalidate(now_source_ms, self.clock.time_domain)
        task_event = self.task_direction.observe(pose_event, now_ms=now_source_ms) if pose_event else None
        if (task_event is None and self.last_task is not None
                and self.last_task.get('task_status') != 'unknown'
                and finite(self.last_task.get('valid_until_ms'))
                and now_source_ms >= self.last_task['valid_until_ms']):
            task_event = {**self.last_task, 'task_status': 'unknown', 'task_direction': None,
                          'task_coordinate_frame_id': None, 'valid_until_ms': None,
                          'direction_source': None, 'reason': 'task_reference_expired_no_new_frame',
                          'revoke_previous': True, 'body_forward_anchor': None}
        route_event = self.pipeline.route.invalidate(now_source_ms, self.clock.time_domain) if self.pipeline.route else None
        route_task_event = self.route_task.tick(now_source_ms, clock=self.clock.time_domain) if self.route_task else None
        if pose_event is not None or not self.clock.valid('pose'):
            self.clock.revoke('pose')
            self.clock.revoke('route')
        if route_event is not None or not self.clock.valid('route'):
            self.clock.revoke('route')
        perception_status = None
        if self.perception_bridge is not None:
            view = self.perception_bridge.feed.read()
            perception_status = {'available': view.available, 'state': view.state,
                                 'reason': view.reason, 'age_ms': view.age_ms}
        space_valid = self.clock.valid('space')
        if not space_valid:
            self.clock.revoke('space')
        responses, display = self._control({'type': 'guidance.tick', 'timestamp_mono_ms': int(now_source_ms)})
        if task_event is not None:
            self.last_task = task_event
            displayed = self._task_event(task_event, 'active') if self.user_task_state == 'active' else None
            if displayed:
                display.insert(0, displayed)
        if pose_event is not None and pose_event.get('frame_id') and self.session_id:
            display.insert(0, {'type': 'pose', 'data': pose_from_tracker(
                pose_event, self.task_id, f'{self.session_id}:{pose_event["frame_id"]}')})
        if self.user_task_state == 'paused':
            display = []
        return {'kind': 'tick', 'now_source_ms': now_source_ms,
                'pose_valid': self.clock.valid('pose'), 'route_valid': self.clock.valid('route'),
                'space_valid': space_valid,
                'perception_status': perception_status,
                'pose_event': pose_event, 'route_event': route_event,
                'route_task': route_task_event,
                'task_direction': task_event,
                'guidance_responses': responses, 'dashboard_events': display}

    def pause_source(self):
        if self.clock:
            self.clock.pause()
        self.paused = True
        if self.route_task is not None and self.route_task.status == 'active':
            self.route_task.control('pause')
        return self._revoke('source_paused', self.last_capture_ms)

    def resume_source(self):
        if self.ended:
            raise ValueError('已结束来源不能恢复')
        if self.clock:
            self.clock.resume()
        self.paused = False
        if self.route_task is not None and self.route_task.status == 'paused' and self.user_task_state != 'paused':
            self._resume_route_task()
        return {'kind': 'source_resumed', 'need_new_frame': True}

    def handle_source_status(self, status):
        state = status.get('state')
        if state not in ('eof', 'error', 'subset_end'):
            raise ValueError('来源状态不支持')
        self.ended = True
        end_time = self.clock.now_ms if self.clock else self.last_capture_ms
        if self.clock:
            self.clock.disconnect()
        return self._revoke(state, end_time)

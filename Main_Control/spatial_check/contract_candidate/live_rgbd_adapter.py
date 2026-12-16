"""D435i 实时采集到唯一控制/输出的隔离候选接缝；导入不会打开设备。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classroom_runner import BoxMonitor, Session
from producer import CandidateCoordinator


class ObservedPipe:
    """记录最终被旧取帧器选中的 SDK 组和同瞬间墙钟/单调钟桥。"""

    def __init__(self, inner):
        self.inner = inner
        self.selected = None

    def poll_for_frames(self):
        group = self.inner.poll_for_frames()
        if group:
            before = time.monotonic_ns()
            wall = time.time_ns()
            after = time.monotonic_ns()
            self.selected = (group, {'host_wall_at_receive_ms': wall / 1e6,
                'host_mono_at_receive_ns': (before + after) // 2,
                'wall_mono_sample_skew_ns': after - before})
        return group

    def __getattr__(self, name):
        return getattr(self.inner, name)


def sdk_intrinsics(profile):
    intr = profile.as_video_stream_profile().get_intrinsics()
    return {'width': intr.width, 'height': intr.height,
        'fx': intr.fx, 'fy': intr.fy, 'cx': intr.ppx, 'cy': intr.ppy,
        'ppx': intr.ppx, 'ppy': intr.ppy,
        'model': str(intr.model), 'coeffs': list(intr.coeffs),
        'distortion_model': str(intr.model), 'coefficients': list(intr.coeffs),
        'source': '本轮启用SDK流profile'}


def sdk_extrinsic_matrix(depth_stream, color_stream):
    value = depth_stream.get_extrinsics_to(color_stream)
    matrix = np.eye(4, dtype=float)
    # rs2_extrinsics.rotation 由 SDK 定义为列主序 3×3。
    matrix[:3, :3] = np.asarray(value.rotation, dtype=float).reshape(3, 3, order='F')
    matrix[:3, 3] = np.asarray(value.translation, dtype=float)
    return matrix.tolist()


class WearableMonitor:
    """佩戴模式不借用固定双块参考；本帧近表面由独立运行器检查。"""

    baseline = None

    def __init__(self):
        self.display = self

    def set_source_start(self, *_):
        pass

    def withdraw(self, *_):
        pass

    def update(self, raw, scale, seq, observed_ns):
        return {'state': 'unknown', 'text': '正在检查当前前方近表面',
                'candidate': None, 'pair': None, 'metrics': None}


class RuntimeView:
    """保持 Session.next_live 所需的旧接口，真实输出只交候选生产端。"""

    def __init__(self, candidate):
        self.candidate = candidate

    @property
    def view_state(self):
        if hasattr(self.candidate, 'view_state'):
            return self.candidate.view_state
        return self.candidate.runtime.view_state

    @property
    def view_changed(self):
        if hasattr(self.candidate, 'view_changed'):
            return self.candidate.view_changed
        return self.candidate.runtime.view_changed

    @view_changed.setter
    def view_changed(self, value):
        if hasattr(self.candidate, 'view_changed'):
            self.candidate.view_changed = value
        else:
            self.candidate.runtime.view_changed = value

    def observe(self, *args, **kwargs):
        return self.candidate.observe(*args, **kwargs)

    def close(self):
        self.candidate.close()


class ContractCaptureSession(Session):
    """沿用原 next_live 的取最新组、丢旧组、保存彩深和 SDK 元数据。"""

    def __init__(self, *, out_root: Path, ground_profile: dict,
                 wearable_mode=False, policy_mode=False, session_id=None):
        self.mode = 'live'
        self.session = session_id or ('classroom_live_' +
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:4])
        self.out = out_root / self.session
        self.out.mkdir(parents=True, exist_ok=False)
        self.log = (self.out / 'events.jsonl').open('x', encoding='utf-8')
        self.state = 'starting'
        self.epoch = 1
        self.seq = 0
        self.last_preview = 0
        self.last_display_state = None
        self.pipe = None
        self.scale = None
        self.source_meta = None
        self.depth_intrinsics = None
        self.capture_boot_id = None
        self.corridor_profile = None
        self.near_ground_profile = ground_profile
        self.wearable_mode = wearable_mode
        self.policy_mode = policy_mode
        self.tracker_calibration = None
        self.wearing_continuity = None
        self.observation_recovery = True
        self.recovery_runtime = None
        self.last_depth_sdk = None
        self.last_live_frame_ns = None
        self.last_live_poll_ns = None
        self.discard_after_poll_gap = False
        self.pair_far_mm = None
        self.monitor = WearableMonitor() if wearable_mode else BoxMonitor(self.session, self.epoch)
        self.audio = None
        self.voice = None

    def status(self, state, message):
        return Session.status(self, state, message)

    def frame(self, raw, color_bgr, observed_ns, original, row):
        # 复用旧桥同帧预览、时效和记录格式；声音仍由合同唯一出口控制。
        if getattr(self, 'policy_mode', False) and self.recovery_runtime is not None:
            candidate = getattr(self.recovery_runtime, 'candidate', None)
            config = getattr(getattr(candidate, 'provider', None), 'config', {})
            labels = {'floor_reference': '佩戴地面参考', 'center_bound': '身体占用范围',
                      'task_axis': '起步方向'}
            pending = [text for key, text in labels.items()
                       if (config.get(key) or {}).get('status') not in
                       ('verified', 'confirmed_startup_alignment')]
            scene = config.get('scene_control') or {}
            if (scene.get('status') != 'verified' or
                    not isinstance(scene.get('valid_until_s'), (int, float)) or
                    time.monotonic() >= scene['valid_until_s']):
                pending.append('单椅场地确认')
            if pending:
                row = dict(row)
                row['state'] = 'initializing'
                row['text'] = '初始化待确认：' + '、'.join(pending)
        return Session.frame(self, raw, color_bgr, observed_ns, original, row)

    def open_capture(self):
        """只有已接受的 start/resume 控制意图才能调用。"""
        if self.pipe is not None:
            raise RuntimeError('采集来源已打开')
        self.observation_recovery = False
        try:
            Session.open_live(self)
        finally:
            self.observation_recovery = True
        import pyrealsense2 as rs
        profile = self.pipe.get_active_profile()
        sensor = profile.get_device().first_depth_sensor()
        if self.policy_mode:
            serial = profile.get_device().get_info(rs.camera_info.serial_number)
            depth_stream = profile.get_stream(rs.stream.depth)
            color_stream = profile.get_stream(rs.stream.color)
            depth_intr = sdk_intrinsics(depth_stream)
            color_intr = sdk_intrinsics(color_stream)
            extrinsics = depth_stream.get_extrinsics_to(color_stream)
            matrix = sdk_extrinsic_matrix(depth_stream, color_stream)
            from connected_bypass_candidate import intrinsics_fingerprint
            self.tracker_calibration = {
                'depth': depth_intr, 'color': color_intr,
                'depth_to_color': {'rotation': list(extrinsics.rotation),
                                   'translation': list(extrinsics.translation)},
                'depth_to_color_matrix': matrix,
                'depth_geometry': 'raw_depth_optical',
                'depth_scale_m': self.scale, 'device_serial': serial,
                'session_id': self.session,
                'depth_intrinsics_sha256': intrinsics_fingerprint(depth_intr),
                'color_intrinsics_sha256': intrinsics_fingerprint(color_intr)}
            self.record({'kind': 'sdk_profile', 'session': self.session,
                'sourceEpoch': self.epoch, 'profile': self.tracker_calibration,
                'bootId': self.capture_boot_id, 'boxNs': time.monotonic_ns()})
            self.pipe = ObservedPipe(self.pipe)
        return sensor, rs

    def attach_runtime(self, candidate):
        if self.pipe is None or self.recovery_runtime is not None:
            raise RuntimeError('采集与候选运行器状态不一致')
        self.recovery_runtime = RuntimeView(candidate)
        self.record({'kind': 'near_ground_profile', 'session': self.session,
                     'sourceEpoch': self.epoch, 'profile': self.near_ground_profile})

    def close_log(self):
        self.record({'kind': 'end', 'session': self.session, 'reason': self.state,
                     'boxNs': time.monotonic_ns()})
        self.log.close()


class LiveCandidateAdapter:
    """采集在线程、合同泵在事件循环；只接已验证的用户控制意图。"""

    def __init__(self, capture: ContractCaptureSession, coordinator: CandidateCoordinator,
                 *, pump_interval_s=.01):
        if capture.session != coordinator.source.session:
            raise ValueError('采集与输出会话不一致')
        self.capture, self.coordinator = capture, coordinator
        self.pump_interval_s = pump_interval_s
        self.pump_task = None
        self.capture_lock = asyncio.Lock()
        self.closed = False
        self.failed = False

    async def _pump_loop(self):
        while not self.closed:
            await self.coordinator.pump()
            await self.coordinator.tick()
            if self.capture.pipe is not None and not self.coordinator.control.output_connected:
                async with self.capture_lock:
                    await asyncio.to_thread(self.capture.close_source)
                self.capture.status('error', '唯一输出断连，已停止采集')
                self.failed = True
                break
            await asyncio.sleep(self.pump_interval_s)

    @staticmethod
    def _accepted(outputs, mode):
        return any(row.get('type') == 'control.result' and
                   row.get('data', {}).get('accepted') is True and
                   row['data'].get('actual_mode') == mode for row in outputs)

    async def start(self, intent):
        if self.pump_task is not None or self.closed or intent.get('type') != 'control.intent' or (
                intent.get('data') or {}).get('action') != 'start_guidance':
            raise ValueError('需要本轮已验证的开始意图')
        await self.coordinator.connect_output()
        await self.coordinator.pump()
        if (not self.coordinator.control.output_connected or
                not self.coordinator.control.output_guidance_refresh):
            raise RuntimeError('唯一输出握手未完成或缺少续期能力')
        outputs = await self.coordinator.handle(intent)
        if not (self._accepted(outputs, 'active_local') and
                self.coordinator.control.local_observing and
                self.coordinator.control.output_connected):
            return outputs
        self.capture.startup_forward_confirmed = True
        try:
            sensor, rs = await asyncio.to_thread(self.capture.open_capture)
            from producer import make_candidate_runtime
            if getattr(self.capture, 'policy_mode', False):
                from classroom_guidance_runtime import ClassroomGuidanceRuntime
                runtime = ClassroomGuidanceRuntime(self.capture, self.coordinator.source,
                    config=self.capture.guidance_config,
                    loop=asyncio.get_running_loop())
            elif self.capture.wearable_mode:
                from wearable_stop_runtime import make_wearable_runtime
                runtime = make_wearable_runtime(source=self.coordinator.source,
                    scale=self.capture.scale, session=self.capture.session,
                    epoch=self.capture.epoch)
            else:
                runtime = make_candidate_runtime(sensor=sensor, rs=rs,
                    intrinsics=self.capture.depth_intrinsics, scale=self.capture.scale,
                    session=self.capture.session, epoch=self.capture.epoch,
                    record=self.capture.record, ground_profile=self.capture.near_ground_profile,
                    source=self.coordinator.source)
            self.capture.attach_runtime(runtime)
            self.coordinator.runtime = runtime
            self.capture.status('calibrating', '唯一输出已连接，正在建立当前观察')
            self.pump_task = asyncio.create_task(self._pump_loop())
            return outputs
        except BaseException:
            await asyncio.to_thread(self.capture.close_source)
            self.coordinator.source.close()
            raise

    async def step(self):
        if (self.closed or self.capture.pipe is None or
                self.coordinator.control.mode != 'active_local'):
            return False
        # 原 next_live 负责 SDK 最新组、长停顿丢组、原图保存和逐帧元数据。
        async with self.capture_lock:
            if self.capture.pipe is None or self.coordinator.control.mode != 'active_local':
                return False
            await asyncio.to_thread(self.capture.next_live)
        return True

    async def pause(self, intent):
        if intent.get('type') != 'control.intent' or (intent.get('data') or {}).get('action') != 'pause_guidance':
            raise ValueError('需要本轮已验证的暂停意图')
        outputs = await self.coordinator.handle(intent)
        if self._accepted(outputs, 'paused'):
            async with self.capture_lock:
                await asyncio.to_thread(self.capture.close_source)
            self.capture.status('paused', '旧来源关闭，待新轮观察')
            await self.coordinator.pump()
        return outputs

    async def resume(self, intent):
        if (self.capture.state != 'paused' or self.capture.pipe is not None or
                self.coordinator.control.mode != 'paused' or
                intent.get('type') != 'control.intent' or
                (intent.get('data') or {}).get('action') != 'resume_guidance'):
            raise ValueError('继续前必须完成暂停及可信控制意图')
        outputs = await self.coordinator.handle(intent)
        if not (self._accepted(outputs, 'active_local') and
                self.coordinator.control.local_observing):
            return outputs
        prior_runtime = self.coordinator.runtime
        resume_reference = (prior_runtime.export_resume_reference()
            if getattr(self.capture, 'policy_mode', False) and
               hasattr(prior_runtime, 'export_resume_reference') else None)
        prior_epoch = self.capture.epoch
        self.capture.epoch += 1
        self.capture.monitor = (WearableMonitor() if self.capture.wearable_mode else
                                BoxMonitor(self.capture.session, self.capture.epoch))
        try:
            if getattr(self.capture, 'policy_mode', False):
                from classroom_guidance_runtime import ClassroomGuidanceRuntime
            elif self.capture.wearable_mode:
                from wearable_stop_runtime import make_wearable_runtime
            async with self.capture_lock:
                sensor, rs = await asyncio.to_thread(self.capture.open_capture)
            if getattr(self.capture, 'policy_mode', False):
                serial = self.capture.tracker_calibration['device_serial']
                self.capture.wearing_continuity = {
                    'status': 'same_worn_session',
                    'source': 'retained_live_capture',
                    'boot_id': self.capture.capture_boot_id,
                    'session_id': self.capture.session,
                    'source_capture': f'd435i:{serial}',
                    'device_serial': serial,
                    'from_source_epoch': prior_epoch,
                    'to_source_epoch': self.capture.epoch,
                    'wearing_change_observed': False}
                self.capture.tracker_calibration['wearing_continuity'] = (
                    self.capture.wearing_continuity)
            runtime = self.coordinator.bind_resumed_source(
                epoch=self.capture.epoch, sensor=sensor, rs=rs,
                intrinsics=self.capture.depth_intrinsics, scale=self.capture.scale,
                record=self.capture.record, ground_profile=self.capture.near_ground_profile,
                runtime_factory=(
                    (lambda *, source, epoch: ClassroomGuidanceRuntime(
                        self.capture, source, config=self.capture.guidance_config,
                        loop=asyncio.get_running_loop(),
                        resume_reference=resume_reference))
                    if getattr(self.capture, 'policy_mode', False) else
                    (lambda *, source, epoch: make_wearable_runtime(
                        source=source, scale=self.capture.scale,
                        session=self.capture.session, epoch=epoch))
                    if self.capture.wearable_mode else None))
            self.capture.attach_runtime(runtime)
            self.capture.status('calibrating', '新来源轮正在重新观察')
            return outputs
        except BaseException:
            async with self.capture_lock:
                await asyncio.to_thread(self.capture.close_source)
            raise

    async def end(self, intent, *, max_ack_s=2.5):
        if intent.get('type') != 'control.intent' or (intent.get('data') or {}).get('action') != 'end_guidance':
            raise ValueError('需要本轮已验证的结束意图')
        outputs = await self.coordinator.handle(intent)
        if not self._accepted(outputs, 'idle'):
            return outputs, {'state': 'not_accepted', 'verified': False}
        async with self.capture_lock:
            await asyncio.to_thread(self.capture.close_source)
        event = next((row for row in outputs if row.get('type') == 'guidance.event' and
                      row.get('data', {}).get('text') == '已结束。'), None)
        if event is None:
            self.capture.status('ended', '来源已关闭，本轮结束')
            return outputs, {'state': 'not_emitted', 'verified': False}
        event_id = event['data']['event_id']
        until = time.monotonic() + max_ack_s
        while time.monotonic() < until:
            await self.coordinator.pump()
            state = self.coordinator.control.events.get(event_id, {})
            playback = self.coordinator.control.playback
            terminals = [row.get('state') for key,row in playback.items()
                         if key.startswith(event_id + ':') and row.get('state') in
                         ('completed','cancelled','failed','dropped_stale')]
            if terminals:
                verified = ('completed' in terminals and state.get('terminal_confirmed') is True)
                self.capture.status('ended', '来源已关闭，本轮结束')
                return outputs, {'state': 'completed' if verified else terminals[-1],
                                 'verified': verified, 'eventId': event_id}
            await asyncio.sleep(.01)
        self.capture.status('ended', '来源已关闭，结束句回执未确认')
        return outputs, {'state': 'expired_without_terminal', 'verified': False,
                         'eventId': event_id}

    async def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            async with self.capture_lock:
                await asyncio.to_thread(self.capture.close_source)
            if self.pump_task is not None:
                await self.pump_task
            await self.coordinator.pump()
            await self.coordinator.output.close()
        finally:
            if not self.capture.log.closed:
                self.capture.close_log()


def preflight(*, start=False):
    """无 --start 只核入口依赖，绝不创建 Session 或导入 SDK。"""
    if start:
        raise ValueError('实机启动须由已验证控制意图与唯一输出连接的调用方注入')
    return '就绪；未连接相机或输出。'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    options = parser.parse_args()
    print(preflight(start=options.start))

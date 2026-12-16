"""近地风险生产端的隔离合同接缝；不操作相机、音频或网络。"""

from __future__ import annotations

from collections import deque
import math
from queue import Empty, Full, Queue
from threading import RLock
import time


GROUND_TEXT = '前下方有凸起，请停下。'
STOP_TEXT = '停下。'
SHORT_TAIL_REASONS = {
    '风险保持，撤普通描述',
    '观察角度改变，撤旧描述',
    '当前无新确认风险，撤旧风险音',
    '观察状态改变',
}


def make_recovery_runtime(*, sensor, rs, intrinsics, scale, session, epoch,
                          record, ground_profile, source):
    """把冻结的真实近地判断接到无设备事件源，调用方独占该会话输出。"""
    if ground_profile is None or source.session != session:
        raise ValueError('近地配置或会话不一致')
    if type(epoch) is not int or (source.epoch is not None and source.epoch != epoch):
        raise ValueError('来源轮与生产端不一致')
    source.epoch = epoch
    from recovery_runtime import RecoveryRuntime
    return RecoveryRuntime(sensor=sensor, rs=rs, intrinsics=intrinsics,
                           scale=scale, session=session, epoch=epoch,
                           record=record, player=source,
                           ground_profile=ground_profile)


def make_candidate_runtime(*, sensor, rs, intrinsics, scale, session, epoch,
                           record, ground_profile, source):
    """正常候选入口：每帧真实判断完成后立即处理风险撤销。"""
    runtime = make_recovery_runtime(sensor=sensor, rs=rs, intrinsics=intrinsics,
        scale=scale, session=session, epoch=epoch, record=record,
        ground_profile=ground_profile, source=source)
    return CandidateObstacleRuntime(runtime, source, epoch)


class CandidateObstacleRuntime:
    def __init__(self, runtime, source, epoch):
        self.runtime, self.source, self.epoch = runtime, source, epoch
        self.completed_risk_ids = set()
        self.independent_clear_streak = 0
        self.last_clear_seq = -1
        self.last_clear_observed_ns = -1
        self.pending_audio_events = deque()

    def _current_gap_recovered(self, prior, seq, observed_ns):
        candidate = prior.get('candidate') or {}
        gap = prior.get('gap_evidence') or {}
        metrics = prior.get('metrics') or {}
        ref = f'{self.source.session}:epoch{self.epoch}:{seq}'
        now_ns = self.source.clock()
        baseline = gap.get('baselinePx')
        current = gap.get('currentPx')
        near = metrics.get('new_near_fraction')
        returns = metrics.get('reference_return_fraction')
        return (prior.get('state') == 'candidate'
                and candidate.get('kind') == 'image_gap_observation'
                and candidate.get('source_ref') == ref
                and candidate.get('frame') == seq
                and type(candidate.get('observed_ns')) is int
                and candidate['observed_ns'] == observed_ns
                and type(candidate.get('valid_until_ns')) is int
                and observed_ns < candidate['valid_until_ns'] <= observed_ns + 500_000_000
                and observed_ns <= now_ns
                and now_ns < candidate['valid_until_ns']
                and gap.get('sourceRef') == ref and gap.get('reason') == 'observing'
                and all(type(value) in (float, int) and math.isfinite(value)
                        for value in (baseline, current, near, returns))
                and baseline > 0 and .8 * baseline <= current <= 1.25 * baseline
                and 0 <= near < .04 and returns >= .75)

    def mark_started(self, risk_id, epoch, seq):
        with self.source.lock:
            if (risk_id != self.source._risk_id or epoch != self.epoch
                    or self.source.active_key is None
                    or self.source.active_key[0] not in ('blocked', 'narrow', 'front_surface')):
                return False
            self.source.started_independent_ids.add(risk_id)
        return True

    def mark_completed(self, risk_id, epoch, seq):
        with self.source.lock:
            if (risk_id != self.source._risk_id or epoch != self.epoch
                    or risk_id in self.completed_risk_ids):
                return False
            self.completed_risk_ids.add(risk_id)
            phrase = self.source.active_key[0] if self.source.active_key else None
            if phrase in ('blocked', 'narrow', 'front_surface'):
                self.source.completed_independent[phrase] = risk_id
            self.pending_audio_events.append({'phrase': phrase,
                'sourceEpoch': epoch, 'sourceSeq': seq, 'state': 'completed'})
        return True

    def observe(self, raw, color, row, *, seq, observed_ns, sdk_frame):
        prior = {'state': row.get('state'), 'candidate': row.get('candidate'),
                 'gap_evidence': row.get('gap_evidence'), 'metrics': row.get('metrics')}
        with self.source.lock:
            audio_events = list(self.pending_audio_events)
            self.pending_audio_events.clear()
        for event in audio_events:
            self.runtime.audio_event(event)
        self.source.bind_frame(row, self.epoch, seq, observed_ns)
        try:
            result = self.runtime.observe(raw, color, row, seq=seq,
                observed_ns=observed_ns, sdk_frame=sdk_frame)
        except BaseException:
            self.source.close()
            raise
        finally:
            self.source.clear_frame()
        ground_status = (result.get('nearGround') or {}).get('status')
        clear_now = (self._current_gap_recovered(prior, seq, observed_ns)
                     and not (result.get('viewStability') or {}).get('moving', False)
                     and not (result.get('viewStability') or {}).get('changed', False))
        if (clear_now and seq == self.last_clear_seq + 1
                and 0 < observed_ns - self.last_clear_observed_ns < 500_000_000):
            self.independent_clear_streak += 1
        elif clear_now:
            self.independent_clear_streak = 1
        else:
            self.independent_clear_streak = 0
        self.last_clear_seq = seq if clear_now else -1
        self.last_clear_observed_ns = observed_ns if clear_now else -1
        if self.independent_clear_streak >= 5:
            with self.source.lock:
                self.source.completed_independent.clear()
        notify_ground_cancel = None
        with self.source.lock:
            active = self.source.active_key
            risk_id = self.source._risk_id
            if active is not None and active[0] == 'ground_blocked' and ground_status != 'blocked':
                if self.source.cancel('本帧无新确认近地风险') and risk_id not in self.completed_risk_ids:
                    notify_ground_cancel = active[2]
        if notify_ground_cancel is not None:
            self.runtime.audio_event({'phrase': 'ground_blocked',
                'sourceEpoch': self.epoch, 'sourceSeq': notify_ground_cancel, 'state': 'cancelled'})
        elif active is not None and active[0] in ('blocked', 'narrow'):
            gap = row.get('gap_evidence') or {}
            reason = gap.get('reason')
            valid_current = (row.get('state') == 'blocked' and
                reason == ('occlusion' if active[0] == 'blocked' else 'narrow') and
                gap.get('sourceRef') == f'{self.source.session}:epoch{self.epoch}:{seq}')
            held = row.get('state') == 'blocked' and reason == 'held'
            if self.source.clock() >= active[3]:
                self.source.cancel('独立风险原期限到期')
            elif not valid_current and not held:
                tail_context = (row.get('state') == 'unknown' or
                                (result.get('viewStability') or {}).get('changed') is True or
                                (result.get('viewStability') or {}).get('moving') is True)
                self.source.cancel_independent_loss(allow_tail=tail_context)
        return result

    def close(self):
        try:
            with self.source.lock:
                audio_events = list(self.pending_audio_events)
                self.pending_audio_events.clear()
            for event in audio_events:
                self.runtime.audio_event(event)
            self.runtime.close()
        finally:
            self.source.close()


class ObstacleContractPlayer:
    """供 RecoveryRuntime 注入的无设备播放器接口，向主控队列投递真实风险。"""

    def __init__(self, *, session: str, producer_id: str, clock_id: str,
                 evidence_mode: str = 'live', max_pending: int = 128,
                 clock=time.monotonic_ns, sequence_offset: int = 0):
        if evidence_mode not in ('live', 'synthetic', 'replay'):
            raise ValueError('证据模式无效')
        if not session or not producer_id or not clock_id:
            raise ValueError('会话、生产者和时钟域不能为空')
        if type(sequence_offset) is not int or sequence_offset < 0:
            raise ValueError('全局来源序号偏移无效')
        self.session, self.producer_id, self.clock_id = session, producer_id, clock_id
        self.evidence_mode, self.clock = evidence_mode, clock
        self.sequence_offset = sequence_offset
        self.queue = Queue(maxsize=max_pending)
        self.withdrawals = deque()
        self.lock = RLock()
        self.active_key = self.pending = self.resolving = None
        self.attempted_keys = set()
        self._risk_id = None
        self._segment = 0
        self._segment_pending = False
        self._last_seq = -1
        self.epoch = None
        self._frame_context = None
        self.completed_independent = {}
        self.started_independent_ids = set()
        self.active_text = None
        self.tail_only = False
        self.closed = False
        self.dropped = 0

    def rearm(self, phrase, epoch):
        if phrase != 'ground_blocked' or type(epoch) is not int or epoch < 0:
            return False
        with self.lock:
            if self.closed or self.active_key is not None or (
                    self.epoch is not None and self.epoch != epoch):
                return False
            self.epoch = epoch
            self._segment += 1
            self._segment_pending = True
            self.attempted_keys.discard((phrase, epoch))
            self._risk_id = None
            self._last_seq = -1
            return True

    def bind_frame(self, row, epoch, seq, observed_ns):
        with self.lock:
            self._frame_context = (row, epoch, seq, observed_ns)

    def clear_frame(self):
        with self.lock:
            self._frame_context = None

    def request(self, phrase, epoch, seq, deadline_ns=None, *, observed_ns=None):
        # 只有近地生产端确认的风险进入此候选；普通提示由统一控制器处理。
        if (phrase not in ('ground_blocked', 'blocked', 'narrow', 'front_surface',
                           'unknown_frontier') or type(deadline_ns) is not int
                or type(epoch) is not int or type(seq) is not int or seq < 0):
            return False
        now_ns = self.clock()
        if observed_ns is None:
            observed_ns = deadline_ns - 500_000_000
        if (type(observed_ns) is not int or now_ns >= deadline_ns or
                not observed_ns <= now_ns < observed_ns + 500_000_000 or
                deadline_ns > observed_ns + 500_000_000):
            return False
        with self.lock:
            if self.closed or (self.epoch is not None and self.epoch != epoch) or seq <= self._last_seq:
                return False
            if phrase in ('blocked', 'narrow'):
                if phrase in self.completed_independent:
                    return False
                context = self._frame_context
                if context is None or context[1:] != (epoch, seq, observed_ns):
                    return False
                row = context[0]
                gap = row.get('gap_evidence') or {}
                expected = 'occlusion' if phrase == 'blocked' else 'narrow'
                if (row.get('state') != 'blocked' or gap.get('reason') != expected
                        or gap.get('sourceRef') != f'{self.session}:epoch{epoch}:{seq}'):
                    return False
            if phrase == 'front_surface':
                if phrase in self.completed_independent:
                    return False
                context = self._frame_context
                if context is None or context[1:] != (epoch, seq, observed_ns):
                    return False
                fact = context[0].get('front_surface') or {}
                if (fact.get('status') != 'blocked' or
                        fact.get('sourceRef') != f'{self.session}:epoch{epoch}:{seq}' or
                        fact.get('session') != self.session or
                        fact.get('sourceEpoch') != epoch or fact.get('seq') != seq or
                        fact.get('observedNs') != observed_ns or
                        fact.get('deadlineNs') != deadline_ns or
                        fact.get('movementPermission') is not False):
                    return False
            if phrase == 'unknown_frontier':
                if phrase in self.completed_independent:
                    return False
                context = self._frame_context
                if context is None or context[1:] != (epoch, seq, observed_ns):
                    return False
                fact = context[0].get('unknown_frontier') or {}
                if (fact.get('schema') != 'unknown-frontier-fast.v1' or
                        fact.get('status') != 'approaching_unknown' or
                        fact.get('risk_kind') != phrase or
                        fact.get('sourceRef') != f'{self.session}:epoch{epoch}:{seq}' or
                        fact.get('session') != self.session or
                        fact.get('sourceEpoch') != epoch or fact.get('seq') != seq or
                        fact.get('observedNs') != observed_ns or
                        fact.get('deadlineNs') != deadline_ns or
                        fact.get('movementPermission') is not False):
                    return False
            if self.active_key is not None and self.active_key[0] != phrase:
                self.cancel('另一当前风险抢占')
            if self._risk_id is None and not self._segment_pending:
                self._segment += 1
            self._segment_pending = False
            self.tail_only = False
            self.epoch = epoch
            kind = {'ground_blocked': 'ground', 'blocked': 'occlusion',
                    'narrow': 'narrow', 'front_surface': 'front_surface',
                    'unknown_frontier': 'unknown_frontier'}[phrase]
            risk_id = self._risk_id or f'{self.session}:epoch{epoch}:{kind}:{self._segment}:seq{seq}'
            message = {
                'schema_version': 'interaction.v0.1', 'type': 'scene.result',
                'status': 'ok', 'message_id': f'{risk_id}:frame{seq}',
                'request_id': None, 'reply_to': None, 'session_id': self.session,
                'producer': {'role': 'test_fixture' if self.evidence_mode == 'synthetic'
                             else 'main_control', 'instance_id': self.producer_id},
                'clock_id': self.clock_id, 'timestamp_mono_ms': now_ns // 1_000_000,
                'evidence_mode': self.evidence_mode,
                'data': {
                    'state_id': risk_id, 'sequence': self.sequence_offset + seq,
                    'risk_segment_id': risk_id, 'source_epoch': epoch,
                    'observed_mono_ms': observed_ns // 1_000_000,
                    'valid_until_mono_ms': deadline_ns // 1_000_000,
                    'coordinate_frame': 'camera_relative',
                    'navigation': {'decision': 'stop', 'movement_permission': False,
                                   'speech_fact': GROUND_TEXT if phrase == 'ground_blocked' else STOP_TEXT},
                },
            }
            try:
                self.queue.put_nowait(message)
            except Full:
                self.dropped += 1
                return False
            self._risk_id = risk_id
            self.active_text = GROUND_TEXT if phrase == 'ground_blocked' else STOP_TEXT
            self._last_seq = seq
            self.active_key = (phrase, epoch, seq, deadline_ns, self._segment)
            self.attempted_keys.add((phrase, epoch))
            return True

    def cancel(self, reason, *, reset_segment=False):
        with self.lock:
            context = self._frame_context
            contextual_loss = (context is not None and context[0].get('state') != 'clear' and
                ((context[0].get('state') == 'blocked' and
                  (context[0].get('gap_evidence') or {}).get('reason') == 'held') or
                 context[0].get('state') == 'unknown' or reason == '观察角度改变，撤旧描述'))
            if (reason in SHORT_TAIL_REASONS and self.active_key is not None
                    and self.active_key[0] in ('blocked', 'narrow', 'front_surface')
                    and self.active_text == STOP_TEXT
                    and self._risk_id in self.started_independent_ids
                    and contextual_loss
                    and self.clock() < self.active_key[3]):
                self.tail_only = True
                return False
            risk_id = self._risk_id
            if risk_id is None:
                return False
            row = {'type': 'spatial.risk.withdrawn', 'session_id': self.session,
                   'risk_id': risk_id, 'reason': reason,
                   'timestamp_mono_ms': self.clock() // 1_000_000}
            # 撤销独占高优先级通道，不能被普通观察填满的队列挤掉。
            self.withdrawals.append(row)
            self.active_key = None
            self._risk_id = None
            self.active_text = None
            self.tail_only = False
            self.started_independent_ids.discard(risk_id)
            self._last_seq = -1
            self._segment_pending = False
            return True

    def cancel_independent_loss(self, *, allow_tail):
        with self.lock:
            if (allow_tail and self.active_key is not None
                    and self.active_key[0] in ('blocked', 'narrow', 'front_surface')
                    and self.active_text == STOP_TEXT
                    and self._risk_id in self.started_independent_ids
                    and self.clock() < self.active_key[3]):
                self.tail_only = True
                return False
            return self.cancel('独立风险已解除或当前证据不可信')

    def close(self):
        self.cancel('会话结束')
        with self.lock:
            self.closed = True


class CandidateCoordinator:
    """在主控事件循环中把生产队列交给控制器，再交给唯一输出连接。"""

    def __init__(self, source: ObstacleContractPlayer, control, output,
                 clock=time.monotonic_ns, runtime=None):
        self.source, self.control, self.output = source, control, output
        self.runtime = runtime
        self.clock = clock
        self.withdrawals = deque(maxlen=64)
        self.outputs = deque(maxlen=256)
        self.delivery_errors = deque(maxlen=64)
        self.receipts = deque()
        self.withdrawn_ids = set()
        self.event_sources = {}
        self._receipt_burst = 0
        self.fast_risk_id = None
        self.fast_observed_ms = -1
        self.fast_release_ms = -1
        self.fast_event_ids = set()

    def _fast_cancel_resolved(self):
        if not self.fast_event_ids:
            return True
        for event_id in self.fast_event_ids:
            event = self.control.events.get(event_id, {})
            requests = [item for item in self.control.cancel_requests.values()
                        if item.get('target_event_id') == event_id]
            if requests:
                if any(item.get('ack') not in ('stopped', 'never_dispatched')
                       for item in requests):
                    return False
            elif not (event.get('terminal_confirmed') or event.get('never_dispatched')):
                return False
        return True

    def _policy_blocked_by_fast_risk(self, message):
        fact = (message.get('data') or {}).get('fact') or {}
        return (self.fast_risk_id is not None or
                type(fact.get('observed_mono_ms')) is not int or
                fact['observed_mono_ms'] <= self.fast_release_ms or
                not self._fast_cancel_resolved())

    async def handle(self, message):
        if (message.get('type') == 'guidance.policy_evidence' and
                self._policy_blocked_by_fast_risk(message)):
            return []
        if message.get('type') == 'guidance.delivery.status':
            data = message.get('data') or {}
            check = getattr(self.output, 'was_never_dispatched', None)
            if (check is None or not check(data.get('event_id'), data.get('message_id'))):
                raise ValueError('未通过本地未发送账本核对')
            outputs = self.control.note_never_dispatched(message)
        else:
            outputs = self.control.handle(message)
        self.outputs.extend(outputs)
        if message.get('type') == 'scene.result':
            data = message.get('data', {})
            observed = data.get('observed_mono_ms')
            deadline = data.get('valid_until_mono_ms')
            if (type(observed) is int and type(deadline) is int
                    and observed <= self.clock() // 1_000_000 < deadline
                    and message.get('session_id') == self.source.session
                    and data.get('source_epoch') == self.source.epoch
                    and (data.get('navigation') or {}).get('decision') == 'stop'):
                risk_id = data.get('risk_segment_id')
                self.fast_risk_id = risk_id
                self.fast_observed_ms = max(self.fast_observed_ms, observed)
            for item in outputs:
                if (item.get('type') == 'guidance.event' and not item.get('data', {}).get('refresh')
                        and item.get('data', {}).get('priority') == 'emergency'
                        and item.get('data', {}).get('state_id') == data.get('risk_segment_id')):
                    self.event_sources[item['data']['event_id']] = (
                        data.get('risk_segment_id'), data.get('source_epoch'), data.get('sequence'))
                    self.fast_event_ids.add(item['data']['event_id'])
        elif message.get('type') == 'playback.status' and self.runtime is not None:
            event_id = (message.get('data') or {}).get('source_event_id')
            event = self.control.events.get(event_id, {})
            if event_id in self.event_sources:
                state = (message.get('data') or {}).get('state')
                data = message.get('data') or {}
                playback_key = (f"{event_id}:{data.get('utterance_id')}:"
                                f"{data.get('segment_index')}")
                accepted_playback = self.control.playback.get(playback_key, {})
                if (state == 'started' and accepted_playback.get('state') == 'started'
                        and accepted_playback.get('occurred_mono_ms') == data.get('occurred_mono_ms')
                        and not event.get('cancelled')
                        and event.get('epoch') == self.control.epoch):
                    self.runtime.mark_started(*self.event_sources[event_id])
                elif event.get('terminal_confirmed'):
                    self.runtime.mark_completed(*self.event_sources[event_id])
        if (message.get('type') == 'guidance.output_connection' and
                message.get('data', {}).get('connected') is False):
            self.source.close()
        if any(x.get('type') == 'control.result' and x.get('data', {}).get('accepted') is True
               and x.get('data', {}).get('actual_mode') in ('paused', 'idle')
               for x in outputs):
            # 继续必须按新 epoch 重建生产端，旧帧与旧风险 ID 不能跨暂停复用。
            self.source.close()
        # 断线时控制器仍记录取消意图，但连接已不可写，停声状态只能保留未知。
        if not (message.get('type') == 'guidance.output_connection' and
                message.get('data', {}).get('connected') is False):
            try:
                await self.output.publish(outputs)
            except (ConnectionError, ValueError) as error:
                self.delivery_errors.append(str(error))
                self.source.close()
                self.outputs.extend(self.control.handle({
                    'type': 'guidance.output_connection',
                    'timestamp_mono_ms': self.clock() // 1_000_000,
                    'clock_id': self.source.clock_id,
                    'producer': {'role': 'test_fixture' if self.source.evidence_mode == 'synthetic'
                                 else 'main_control',
                                 'instance_id': self.source.producer_id},
                    'data': {'connected': False},
                }))
        return outputs

    async def connect_output(self):
        """仅由主控显式启动；连接成功后回调能力握手进入同一控制器。"""
        if self.source.evidence_mode == 'replay':
            raise ValueError('回放源不可连接输出')
        capability = {
            'schema_version': 'interaction.v0.1', 'type': 'capabilities.result',
            'status': 'ok', 'evidence_mode': self.source.evidence_mode,
            'timestamp_mono_ms': self.clock() // 1_000_000,
            'clock_id': self.source.clock_id,
            'producer': {'role': 'test_fixture' if self.source.evidence_mode == 'synthetic'
                         else 'main_control', 'instance_id': self.source.producer_id},
            'data': {'scene_state': True, 'guidance_refresh': True},
        }
        self.outputs.extend(self.control.handle(capability))
        self.output.on_receipt = self.on_receipt
        if hasattr(self.output, 'on_local_status'):
            self.output.on_local_status = self.on_local_status
        await self.output.connect()

    async def resume_local_observation(self, intent, *, epoch, sensor, rs,
                                       intrinsics, scale, record, ground_profile):
        """原会话继续：先备好新轮来源，再由真实控制意图决定是否切换。"""
        if (self.control.mode != 'paused' or self.control.task_kind != 'local'
                or not self.source.closed or intent.get('type') != 'control.intent'
                or intent.get('data', {}).get('action') != 'resume_guidance'
                or type(epoch) is not int or self.source.epoch is None
                or epoch <= self.source.epoch):
            raise ValueError('局部观察继续条件不满足')
        new_source = ObstacleContractPlayer(session=self.source.session,
            producer_id=self.source.producer_id, clock_id=self.source.clock_id,
            evidence_mode=self.source.evidence_mode, clock=self.source.clock,
            sequence_offset=max(0, self.control.evidence_sequence))
        new_runtime = make_candidate_runtime(sensor=sensor, rs=rs,
            intrinsics=intrinsics, scale=scale, session=new_source.session,
            epoch=epoch, record=record, ground_profile=ground_profile,
            source=new_source)
        prior_errors = len(self.delivery_errors)
        try:
            outputs = await self.handle(intent)
        except BaseException:
            new_runtime.close()
            raise
        accepted = any(x.get('type') == 'control.result' and
                       x.get('data', {}).get('accepted') is True and
                       x.get('data', {}).get('actual_mode') == 'active_local' and
                       x.get('data', {}).get('observation_only') is True
                       for x in outputs)
        if accepted and (not self.control.output_connected or self.control.output_revoked
                         or len(self.delivery_errors) != prior_errors):
            new_runtime.close()
            raise RuntimeError('继续时唯一输出连接已失效')
        if accepted:
            self.source, self.runtime = new_source, new_runtime
            self.fast_risk_id = None
            self.fast_event_ids.clear()
            self.fast_observed_ms = self.fast_release_ms = -1
        else:
            new_runtime.close()
        return outputs

    def bind_resumed_source(self, *, epoch, sensor, rs, intrinsics, scale,
                            record, ground_profile, runtime_factory=None):
        """继续意图已被控制器接受后，安装新 epoch 的采集来源。"""
        if (self.control.mode != 'active_local' or not self.control.local_observing
                or not self.control.output_connected or self.control.output_revoked
                or not self.source.closed or type(epoch) is not int
                or self.source.epoch is None or epoch <= self.source.epoch):
            raise ValueError('新轮来源绑定条件不满足')
        new_source = ObstacleContractPlayer(session=self.source.session,
            producer_id=self.source.producer_id, clock_id=self.source.clock_id,
            evidence_mode=self.source.evidence_mode, clock=self.source.clock,
            sequence_offset=max(0, self.control.evidence_sequence))
        new_runtime = (make_candidate_runtime(sensor=sensor, rs=rs,
            intrinsics=intrinsics, scale=scale, session=new_source.session,
            epoch=epoch, record=record, ground_profile=ground_profile,
            source=new_source) if runtime_factory is None else
            runtime_factory(source=new_source, epoch=epoch))
        self.source, self.runtime = new_source, new_runtime
        self.fast_risk_id = None
        self.fast_event_ids.clear()
        self.fast_observed_ms = self.fast_release_ms = -1
        return new_runtime

    async def pump(self, limit=128):
        processed = 0
        receipt_quota = min(8, max(0, limit - 1))
        while processed < limit:
            with self.source.lock:
                withdrawal_pending = bool(self.source.withdrawals)
            if self.receipts and (not withdrawal_pending or
                    (self._receipt_burst < receipt_quota and processed < limit - 1)):
                processed += 1
                self._receipt_burst = min(8, self._receipt_burst + 1)
                await self.handle(self.receipts.popleft())
                continue
            with self.source.lock:
                withdrawal = self.source.withdrawals.popleft() if self.source.withdrawals else None
            if withdrawal is not None:
                processed += 1
                self._receipt_burst = 0
                await self._withdraw(withdrawal)
                continue
            try:
                message = self.source.queue.get_nowait()
            except Empty:
                break
            processed += 1
            if message.get('type') == 'guidance.policy_revoke':
                current_id = self.control.current_event_id
                event = self.control.events.get(current_id, {}) if current_id else {}
                if (not self.source.closed and self.control.mode.startswith('active')
                        and message.get('session_id') == self.source.session
                        and message.get('source_epoch') == self.source.epoch
                        and event.get('policy_key')):
                    outputs = self.control._cancel_events(self.clock() // 1_000_000,
                        message.get('reason', 'policy_source_changed'), target=current_id)
                    self.outputs.extend(outputs)
                    await self.output.publish(outputs)
                continue
            if message.get('type') == 'guidance.policy_evidence':
                fact = (message.get('data') or {}).get('fact') or {}
                # 快险仍在，或其撤销没有可信送达时，旧慢结果不得撤停/播绕行。
                if self._policy_blocked_by_fast_risk(message):
                    continue
                if (not self.source.closed and self.control.mode.startswith('active')
                        and type(fact.get('valid_until_mono_ms')) is int
                        and fact['valid_until_mono_ms'] > self.clock() // 1_000_000):
                    await self.handle(message)
                continue
            if (self.source.closed or not self.control.mode.startswith('active') or
                    message['data']['state_id'] in self.withdrawn_ids):
                continue
            if message['data']['valid_until_mono_ms'] <= self.clock() // 1_000_000:
                continue
            await self.handle(message)
        return processed

    async def _withdraw(self, message):
        self.withdrawals.append(message)
        risk_id = message['risk_id']
        self.withdrawn_ids.add(risk_id)
        outputs = self.control.withdraw_observed_risk(risk_id, self.clock() // 1_000_000)
        if risk_id == self.fast_risk_id:
            self.fast_risk_id = None
            self.fast_release_ms = max(self.fast_release_ms,
                self.fast_observed_ms, message.get('timestamp_mono_ms', -1))
        self.outputs.extend(outputs)
        try:
            await self.output.publish(outputs)
        except (ConnectionError, ValueError) as error:
            self.delivery_errors.append(str(error))
            self.source.close()
            self.outputs.extend(self.control.handle({
                'type': 'guidance.output_connection',
                'timestamp_mono_ms': self.clock() // 1_000_000,
                'clock_id': self.source.clock_id,
                'producer': {'role': 'test_fixture' if self.source.evidence_mode == 'synthetic'
                             else 'main_control', 'instance_id': self.source.producer_id},
                'data': {'connected': False},
            }))
        return outputs

    async def tick(self):
        return await self.handle({'type': 'guidance.tick',
                                  'timestamp_mono_ms': self.clock() // 1_000_000})

    async def on_receipt(self, message):
        # Nuo 的接收任务只入队，绝不在其回调中等待 publish 或 close。
        if 'timestamp_mono_ms' not in message:
            message = {**message, 'timestamp_mono_ms': self.clock() // 1_000_000}
        self.receipts.append(message)

    async def on_local_status(self, message):
        # 只由本机 NuoClient 在 _send 前明确跳过时回调；消费时还要核运输账本。
        self.receipts.append(message)

